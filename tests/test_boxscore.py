from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import func, update
from sqlalchemy.orm import Session

from volleyanalytics.actions import EventRules
from volleyanalytics.boxscore import (
    detection_spans,
    grade_errors,
    import_box_score,
    infer_endings,
    match_rallies,
    match_touches,
    summary,
)
from volleyanalytics.models import Rally, Touch
from volleyanalytics.stats import match_report

FPS = 30.0


def _reading():
    """Set 1: home, guest, (guest taken back), home; reset; set 2: guest."""
    points = [
        {"frame": 3000, "set": 1, "winner": "home", "score": [1, 0]},
        {"frame": 3600, "set": 1, "winner": "guest", "score": [1, 1]},
        {"frame": 4200, "set": 1, "winner": "guest", "score": [1, 2]},
        {"frame": 4800, "set": 1, "winner": "home", "score": [2, 1]},
        {"frame": 12000, "set": 2, "winner": "guest", "score": [0, 1]},
    ]
    other = [
        {"frame": 4300, "set": 1, "kind": "correction", "score": [1, 1], "from": [1, 2]},
        {"frame": 6000, "set": 1, "kind": "reset", "score": [0, 0]},
    ]
    return {"points": points, "other_changes": other}


def test_one_rally_per_point_after_corrections():
    rallies = match_rallies(_reading(), FPS, max_rally_sec=45)
    assert [
        (r["set"], r["number"], r["start_frame"], r["end_frame"], r["server"], r["winner"])
        for r in rallies
    ] == [
        (1, 1, 1650, 3000, None, "home"),  # the match's first rally: 45 s at most
        (1, 2, 3000, 3600, "home", "guest"),
        (1, 3, 3600, 4800, "guest", "home"),  # the taken-back point is no rally
        (2, 1, 10650, 12000, None, "guest"),  # the set break is longer than 45 s
    ]


def test_detection_spans_join_rallies_and_split_at_calibrations():
    rallies = match_rallies(_reading(), FPS)
    one, two = Path("one.json"), Path("two.json")
    spans = detection_spans(rallies, [(one, 0, 130), (two, 140, 1000)], FPS)
    # 1650-4800 is one stretch, cut where the first calibration ends (frame 3900).
    assert [(s["start_frame"], s["end_frame"]) for s in spans] == [
        (1650, 3900),
        (4200, 4800),
        (10650, 12000),
    ]


def _det(frame, cls, score=0.9):
    return {"frame_index": frame, "class": cls, "score": score, "bbox": [0, 0, 10, 10]}


def _records(winner_of_set_two="guest"):
    rallies = match_rallies(_reading(), FPS)
    rallies[3]["winner"] = winner_of_set_two
    detections = [
        _det(2500, "block"),  # rally 1: home wins, the near block does not
        _det(3200, "defense"),  # rally 2: home serves, guest receives, sets, kills
        _det(3260, "set"),
        _det(3300, "spike"),
        _det(3700, "serve"),  # rally 3: guest serves; its attack does not win
        _det(3900, "spike"),
        _det(11540, "spike"),  # set 2: home plays near after the change of ends
    ]
    clip = {"start_frame": 0, "end_frame": 13000, "fps": FPS, "detections": detections}
    touches, near = match_touches(rallies, {"near": [clip]}, EventRules())
    return rallies, touches, near


def _graded(touches):
    return [(t["rally"], t["team"], t["skill"], t["grade"]) for t in touches]


def test_far_touches_belong_to_the_other_team_and_can_end_the_rally():
    rallies = match_rallies(_reading(), FPS)
    near = [_det(3200, "defense"), _det(3260, "set"), _det(3300, "spike")]
    far = [
        _det(3050, "serve"),  # home serves rally 2 from the far half
        _det(3350, "defense"),  # home digs guest's attack: no kill for guest
        _det(3700, "defense"),  # rally 3: guest serves, home (far) receives
        _det(3760, "set"),
        _det(3790, "spike"),  # home's attack ends rally 3, which home wins
    ]
    clips = {
        side: [{"start_frame": 0, "end_frame": 13000, "fps": FPS, "detections": found}]
        for side, found in (("near", near), ("far", far))
    }
    touches, found = match_touches(rallies, clips, EventRules())
    # Only far serves are seen here: home serves from the far half, so guest is near.
    assert found["by_set"] == {1: "guest", 2: "home"}
    assert [(t["rally"], t["court_side"], t["team"], t["skill"], t["grade"]) for t in touches] == [
        (1, "far", "home", "serve", "in_play"),
        (1, "near", "guest", "reception", "ok"),
        (1, "near", "guest", "set", "good"),
        (1, "near", "guest", "attack", "in_play"),  # dug, so not a kill
        (1, "far", "home", "dig", "good"),
        (2, "near", "guest", "serve", "in_play"),  # unseen; taken from the scoreboard
        (2, "far", "home", "reception", "ok"),
        (2, "far", "home", "set", "good"),
        (2, "far", "home", "attack", "kill"),
    ]
    # The scoreboard knows who served rally 2 (home, far) and rally 3 (guest, near).
    assert found["checks"] == {
        "near": {
            "own_serve_rallies": 1,
            "serve_seen": 0,
            "other_serve_rallies": 1,
            "false_serve": 0,
            "reception_seen": 1,
        },
        "far": {
            "own_serve_rallies": 1,
            "serve_seen": 1,
            "other_serve_rallies": 1,
            "false_serve": 0,
            "reception_seen": 1,
        },
    }
    # The far half may keep shorter events: a one-frame far serve counts only there.
    strict = EventRules(min_frames=2)
    clips["far"][0]["detections"] = [_det(3050, "serve")]
    _, found = match_touches(rallies, clips, {"near": strict, "far": EventRules()})
    assert found["checks"]["far"]["serve_seen"] == 1
    with pytest.raises(ValueError, match="known server"):  # no serve left on either half
        match_touches(rallies, clips, strict)


def test_touches_are_graded_by_the_rally_outcome():
    rallies, touches, near = _records()
    assert near["by_set"] == {1: "guest", 2: "home"}
    assert _graded(touches) == [
        (0, "guest", "block", "touch"),
        (0, "home", "attack", "kill"),  # unseen: home won past guest's block
        (1, "home", "serve", "in_play"),  # the scoreboard says home served rally 2
        (1, "guest", "reception", "ok"),
        (1, "guest", "set", "good"),
        (1, "guest", "attack", "kill"),
        (2, "guest", "serve", "in_play"),
        (2, "guest", "attack", "in_play"),
        (3, "home", "attack", "in_play"),
    ]
    _, touches, _ = _records(winner_of_set_two="home")
    assert _graded(touches)[-1] == (3, "home", "attack", "kill")


@pytest.mark.integration
def test_import_stores_rallies_and_touches_for_the_box_score(database):
    rallies, touches, near = _records()
    records = {
        "video_sha256": "0" * 64,
        "fps": FPS,
        "team": "guest",
        "rallies": rallies,
        "touches": touches,
        "near": near,
    }
    assert summary(records)["sets"] == {
        "1": {"home": 2, "guest": 1, "rallies": 3},
        "2": {"home": 0, "guest": 1, "rallies": 1},
    }
    with Session(database) as session:
        stored = import_box_score(
            session, records, home_team="Home Club", away_team="Away Club", competition="U20"
        )
        session.commit()
        report = match_report(session, stored["match_id"])
    assert stored["rallies"] == 4 and stored["touches"] == 9
    assert report["match"]["followed_side"] == "away"  # the guest panel's team
    assert [(s["home_points"], s["away_points"]) for s in report["sets"]] == [(2, 1), (0, 1)]
    assert report["team_totals"]["away"]["attack"]["kills"] == 1
    assert report["records"]["unreviewed_touches"] == 9
    assert report["team_totals"]["home"]["serve"]["total"] == 1  # from the scoreboard

    # A rerun replaces the match's machine records (and its teams, here swapped), never
    # ones a person reviewed.
    with Session(database) as session:
        again = import_box_score(
            session,
            records,
            home_team="Away Club",
            away_team="Home Club",
            competition=None,
            replace_match=UUID(stored["match_id"]),
        )
        session.commit()
        assert again["replaced"] == {"touches": 9, "rallies": 4}
        report = match_report(session, stored["match_id"])
        assert report["records"]["touches"] == 9
        assert (report["match"]["home_team"], report["match"]["away_team"]) == (
            "Away Club",
            "Home Club",
        )
        assert report["match"]["competition"] == "U20"
        session.execute(update(Rally).values(review_status="confirmed"))
        session.commit()
        with pytest.raises(ValueError, match="reviewed or hand-entered rallies"):
            import_box_score(
                session,
                records,
                home_team="Away Club",
                away_team="Home Club",
                competition=None,
                replace_match=UUID(stored["match_id"]),
            )
        session.rollback()
        # A skill a person corrected counts as their work too (so does a jersey number).
        session.execute(update(Rally).values(review_status="unreviewed"))
        session.execute(update(Touch).where(Touch.skill == "attack").values(model_skill="block"))
        session.commit()
        with pytest.raises(ValueError, match="reviewed or hand-entered touches"):
            import_box_score(
                session,
                records,
                home_team="Away Club",
                away_team="Home Club",
                competition=None,
                replace_match=UUID(stored["match_id"]),
            )
        session.rollback()
        # So does a touch a person checked and left as it was.
        session.execute(update(Touch).values(model_skill=None))
        session.execute(update(Touch).where(Touch.skill == "attack").values(checked_at=func.now()))
        session.commit()
        with pytest.raises(ValueError, match="reviewed or hand-entered touches"):
            import_box_score(
                session,
                records,
                home_team="Away Club",
                away_team="Home Club",
                competition=None,
                replace_match=UUID(stored["match_id"]),
            )


def test_scoreboard_serves_fill_gaps_but_never_win_a_point():
    reading = {
        "points": [
            {"frame": 3000, "set": 1, "winner": "home", "score": [1, 0]},
            {"frame": 3600, "set": 1, "winner": "home", "score": [2, 0]},
            {"frame": 4200, "set": 1, "winner": "guest", "score": [2, 1]},
        ],
        "other_changes": [],
    }
    rallies = match_rallies(reading, FPS)
    near = [_det(3800, "defense"), _det(3850, "set"), _det(3900, "spike")]
    clip = {"start_frame": 0, "end_frame": 5000, "fps": FPS, "detections": near}
    # No serve is seen at all, so the near team cannot be found from serves ...
    with pytest.raises(ValueError, match="known server"):
        match_touches(rallies, {"near": [clip]}, EventRules())
    clip["detections"].append(_det(3760, "serve"))  # ... a near "serve" in a home rally
    touches, found = match_touches(rallies, {"near": [clip]}, EventRules())
    assert found["by_set"] == {1: "home"}
    # Home served rally 2 and won it with no touch seen: a serve, but no ace.
    assert [(t["rally"], t["skill"], t["grade"], t["source"]) for t in touches] == [
        (1, "serve", "in_play", "scoreboard"),
        (2, "serve", "in_play", "model"),
        (2, "dig", "good", "model"),  # home served rally 3, so this is no reception
        (2, "set", "good", "model"),
        (2, "attack", "in_play", "model"),
    ]


def test_a_lost_serve_or_attack_is_an_error_when_the_ball_never_comes_back():
    rallies = [
        {"set": 1, "start_frame": 0, "end_frame": 600, "server": "guest", "winner": "home"},
        {"set": 1, "start_frame": 600, "end_frame": 1200, "server": "home", "winner": "home"},
        {"set": 1, "start_frame": 1200, "end_frame": 1800, "server": "home", "winner": "home"},
        {"set": 1, "start_frame": 1800, "end_frame": 2400, "server": "home", "winner": "home"},
    ]

    def touch(rally, skill, frame, side="near", team="guest"):
        return {
            "rally": rally,
            "team": team,
            "court_side": side,
            "skill": skill,
            "grade": "in_play",
            "frame": frame,
            "inferred": False,
        }

    touches = [
        touch(0, "serve", 100),  # never comes back: served out
        touch(1, "attack", 700),  # comes back at once: blocked
        touch(2, "attack", 1300),  # comes back 2.5 s later: home played it, no error
        touch(3, "attack", 1900),  # home's dig seen afterwards: not ours to grade
        touch(3, "dig", 1950, side="far", team="home"),
    ]
    inside = {700 + 20: True, 1300 + 75: True}
    grade_errors(rallies, touches, inside, FPS)
    assert [t["grade"] for t in touches] == ["error", "blocked", "in_play", "in_play", "in_play"]
    grade_errors(rallies, touches, {}, FPS)  # no ball seen at all: nothing changes


def test_a_missed_ending_is_inferred_from_the_last_touch_seen():
    # Guest plays near in set 1. Each rally: (server, winner, touches seen in order).
    plays = [
        ("home", "guest", [("guest", "reception"), ("guest", "set")]),  # its attack won
        ("home", "home", [("guest", "reception"), ("guest", "set")]),  # its attack lost
        ("guest", "guest", [("home", "attack"), ("home", "block")]),  # beat home's block
        ("guest", "home", [("guest", "serve"), ("home", "reception")]),  # served out
        ("home", "home", [("guest", "attack"), ("home", "dig")]),  # attacked out
        ("home", "home", [("guest", "set"), ("home", "dig")]),  # unseen attack out
        ("guest", "home", [("guest", "serve")]),  # nothing after the serve: out
        ("guest", "home", []),  # nothing seen at all: the scoreboard's serve was out
        ("guest", "guest", []),  # the server won unseen: no ace is made up
        ("home", "home", [("home", "serve"), ("guest", "reception")]),  # home's play
        ("home", "guest", [("guest", "set"), ("guest", "attack")]),  # already decided
    ]
    rallies, touches = [], []
    for index, (server, winner, seen) in enumerate(plays):
        rallies.append({"set": 1, "server": server, "winner": winner})
        if not seen or seen[0] != (server, "serve"):
            touches.append(
                {
                    "rally": index,
                    "team": server,
                    "skill": "serve",
                    "grade": "in_play",
                    "frame": None,
                    "inferred": True,
                }
            )
        for k, (team, skill) in enumerate(seen):
            touches.append(
                {
                    "rally": index,
                    "team": team,
                    "skill": skill,
                    "grade": "in_play",
                    "frame": 100 * index + k,
                    "inferred": False,
                }
            )
    touches[-1]["grade"] = "kill"
    infer_endings(rallies, touches, {1: "guest"})

    def ending(index):
        mine = [t for t in touches if t["rally"] == index]
        decided = [t for t in mine if t["grade"] in ("kill", "error", "ace")]
        return [(t["team"], t["skill"], t["grade"], t["frame"] is None) for t in decided]

    assert [ending(i) for i in range(len(plays))] == [
        [("guest", "attack", "kill", True)],
        [("guest", "attack", "error", True)],
        [("guest", "attack", "kill", True)],
        [("guest", "serve", "error", False)],
        [("guest", "attack", "error", False)],
        [("guest", "attack", "error", True)],
        [("guest", "serve", "error", False)],
        [("guest", "serve", "error", True)],
        [],
        [],
        [("guest", "attack", "kill", False)],
    ]
    added = [t for t in touches if t["skill"] == "attack" and t["frame"] is None]
    assert {t["court_side"] for t in added if t["team"] == "guest"} == {"near"}


def test_a_jump_serve_seen_as_a_spike_at_the_end_line_is_the_serve(court_file, box_at):
    court, path = court_file
    reading = {
        "points": [
            {"frame": 3000, "set": 1, "winner": "home", "score": [1, 0]},
            {"frame": 3600, "set": 1, "winner": "guest", "score": [1, 1]},
            {"frame": 4500, "set": 1, "winner": "guest", "score": [1, 2]},
        ],
        "other_changes": [],
    }
    rallies = match_rallies(reading, FPS)
    detections = [  # guest serves rally 3: waiting with the ball, then a jump serve
        {"frame_index": f, "class": "serve", "score": 0.8, "bbox": box_at(court, 4.5, -1.5)}
        for f in (3760, 3761, 3762)
    ] + [
        {"frame_index": 4000, "class": "spike", "score": 0.85, "bbox": box_at(court, 4.5, 1.0)},
        {"frame_index": 4200, "class": "spike", "score": 0.9, "bbox": box_at(court, 4.5, 8.0)},
    ]
    clip = {"start_frame": 0, "end_frame": 5000, "fps": FPS, "detections": detections}

    def seen(touches):
        return [(t["skill"], t["frame"], t["confidence"]) for t in touches if t["rally"] == 2]

    touches, _ = match_touches(rallies, {"near": [clip]}, EventRules())
    assert seen(touches) == [("serve", 3760, 0.8), ("attack", 4000, 0.85), ("attack", 4200, 0.9)]
    clip["calibration"] = path  # placed on the court, the first spike is the serve
    touches, _ = match_touches(rallies, {"near": [clip]}, EventRules())
    assert seen(touches) == [("serve", 4000, 0.85), ("attack", 4200, 0.9)]
