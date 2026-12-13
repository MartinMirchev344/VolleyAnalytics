"""Touch checks and jersey numbers: suggestions, roster entries made from numbers,
corrections that keep the reviewed call, and the local page."""

import json
import threading
import urllib.error
import urllib.request

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from volleyanalytics.jerseys import (
    JerseyServer,
    add_touch,
    assign,
    check_set,
    checks,
    clip,
    correct,
    player_boxes,
    remove_touch,
    serving_turns,
    suggest,
    touches,
    update_player,
)
from volleyanalytics.models import Match, MatchRoster, Player, Rally, Team, Touch, Video
from volleyanalytics.review import decide, rallies
from volleyanalytics.stats import match_report

SHA = "ab" * 32


def test_clip_plays_around_the_touch_or_where_an_untimed_touch_happens():
    rally = {"start_sec": 100.0, "end_sec": 130.0}
    assert clip({"video_sec": 110.0, "skill": "attack"}, rally) == {
        "start": 108.5,
        "end": 111.0,
        "at": 110.0,
    }
    assert clip({"video_sec": 0.5, "skill": "serve"}, rally)["start"] == 0.0
    # A serve known only from the board comes some seconds after the score last changed.
    assert clip({"video_sec": None, "skill": "serve"}, rally) == {
        "start": 105.0,
        "end": 120.0,
        "at": None,
    }
    short = {"start_sec": 100.0, "end_sec": 112.0}
    assert clip({"video_sec": None, "skill": "serve"}, short)["end"] == 112.0
    # A touch added in point review decided the point: the end of the rally.
    assert clip({"video_sec": None, "skill": "attack"}, rally) == {
        "start": 124.0,
        "end": 130.5,
        "at": None,
    }


def _rally(rally_id, set_number, serving, winning):
    return {"id": rally_id, "set": set_number, "serving_side": serving, "winning_side": winning}


def test_serving_turns_follow_who_served():
    listed = [
        _rally("a", 1, "away", "away"),
        _rally("b", 1, "away", "home"),
        _rally("c", 1, "home", "away"),
        _rally("d", 1, None, "away"),  # the winner of the rally before serves
        _rally("e", 1, "away", "home"),
        _rally("f", 2, None, "home"),  # the followed team's serve touch says who served
        _rally("g", 2, None, "away"),
    ]
    assert serving_turns(listed, "away", {"f"}) == {
        "a": (1, 1),
        "b": (1, 1),
        "d": (1, 2),
        "e": (1, 2),
        "f": (2, 1),
    }


def _touch(touch_id, rally_id, skill, jersey, set_number=1):
    return {
        "id": touch_id,
        "rally_id": rally_id,
        "set": set_number,
        "skill": skill,
        "jersey": jersey,
    }


def test_suggestions_come_from_the_serving_turn_and_the_usual_setter():
    turns = {f"r{n}": (1, n) for n in range(1, 10)} | {"r1b": (1, 1), "s2": (2, 1)}
    found = [
        _touch("serve-1", "r1", "serve", 7),
        _touch("serve-1b", "r1b", "serve", None),
        _touch("serve-2", "r2", "serve", None),
        _touch("serve-3", "r3", "serve", None),
        _touch("serve-7", "r7", "serve", None),
        _touch("serve-9", "r9", "serve", 4),
        _touch("serve-set-2", "s2", "serve", None, set_number=2),
        _touch("set-a", "r1", "set", 3),
        _touch("set-b", "r2", "set", 3),
        _touch("set-c", "r3", "set", 5),
        _touch("set-d", "r4", "set", None),
        _touch("set-other-set", "s2", "set", None, set_number=2),
        _touch("attack", "r4", "attack", None),
    ]
    suggest(found, turns)
    got = {t["id"]: (t["suggestion"], t["why"]) for t in found}
    assert got["serve-1b"] == (7, "same serving turn")
    assert got["serve-7"] == (7, "same server as 6 serving turns earlier")
    assert got["serve-3"] == (4, "same server as 6 serving turns later")
    assert got["serve-2"] == (None, None)  # turns 8 and 14 have no number yet
    assert got["serve-set-2"] == (None, None)  # another set: the lineup may differ
    assert got["set-d"] == (3, "usual setter in this set")
    assert got["set-a"] == (None, None)  # its own number does not count
    assert got["set-other-set"] == (None, None)
    assert got["attack"] == (None, None)


def _match(session: Session, followed="away", name="Club") -> Match:
    home, away = Team(name=f"Home {name}"), Team(name=f"Away {name}")
    session.add_all([home, away])
    session.flush()
    match = Match(home_team_id=home.id, away_team_id=away.id, followed_side=followed)
    session.add(match)
    session.flush()
    return match


def _rally_with(session, match, number, winning, touches_wanted) -> Rally:
    rally = Rally(
        match_id=match.id,
        set_number=1,
        rally_number=number,
        serving_side="away",
        winning_side=winning,
        start_sec=20.0 * number,
        end_sec=20.0 * number + 15,
        source="scoreboard",
    )
    session.add(rally)
    session.flush()
    for sequence, (side, skill, grade, second, confidence) in enumerate(touches_wanted, 1):
        session.add(
            Touch(
                match_id=match.id,
                rally_id=rally.id,
                sequence=sequence,
                side=side,
                skill=skill,
                grade=grade,
                video_sec=second,
                confidence=confidence,
                source="model",
            )
        )
    session.flush()
    return rally


def _ours(session, rally):
    return session.scalars(
        select(Touch)
        .where(Touch.rally_id == rally.id, Touch.side == "away")
        .order_by(Touch.sequence)
    ).all()


def _roster(session, match):
    rows = session.execute(
        select(MatchRoster.jersey_number, Player.display_name, MatchRoster.is_libero)
        .join(Player, Player.id == MatchRoster.player_id)
        .where(MatchRoster.match_id == match.id)
        .order_by(MatchRoster.jersey_number)
    ).all()
    return [tuple(row) for row in rows]


@pytest.mark.integration
def test_numbers_make_roster_entries_and_per_player_stats(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        rally = _rally_with(
            session,
            match,
            1,
            "away",
            [
                ("away", "serve", "in_play", 21.0, 0.8),
                ("home", "reception", "ok", 22.0, 0.7),
                ("away", "attack", "kill", 25.0, 0.9),
            ],
        )
        serve, attack = _ours(session, rally)
        home_touch = session.scalar(select(Touch).where(Touch.side == "home"))

        assign(session, match.id, serve.id, 7)
        assign(session, match.id, attack.id, 7)
        assert _roster(session, match) == [(7, "#7", False)]
        assert serve.roster_id == attack.roster_id is not None
        report = match_report(session, match.id)
        assert [(p["jersey_number"], p["attack"]["kills"]) for p in report["players"]] == [(7, 1)]

        # A mistyped number leaves nothing behind once it is corrected.
        assign(session, match.id, attack.id, 12)
        assign(session, match.id, attack.id, 13)
        assert _roster(session, match) == [(7, "#7", False), (13, "#13", False)]
        assert session.scalar(select(func.count()).select_from(Player)) == 2

        # A named player stays on the roster without touches; clearing the name drops it.
        update_player(session, match.id, 13, name="  Ivan   Petrov ")
        assign(session, match.id, attack.id, 14)
        assert (13, "Ivan Petrov", False) in _roster(session, match)
        listed = touches(session, match.id)
        assert [(p["jersey_number"], p["name"], p["touches"]) for p in listed["roster"]] == [
            (7, None, 1),
            (13, "Ivan Petrov", 0),
            (14, None, 1),
        ]
        update_player(session, match.id, 13, name="")
        assert [row[0] for row in _roster(session, match)] == [7, 14]

        # So does a libero mark; None takes a touch's number away.
        update_player(session, match.id, 14, libero=True)
        assign(session, match.id, attack.id, None)
        assert attack.roster_id is None
        assert _roster(session, match) == [(7, "#7", False), (14, "#14", True)]

        for wrong in (100, -1, True, "7", 7.0):
            with pytest.raises(ValueError, match="0 to 99"):
                assign(session, match.id, serve.id, wrong)
        with pytest.raises(ValueError, match="followed team"):
            assign(session, match.id, home_touch.id, 7)
        with pytest.raises(ValueError, match="No #21"):
            update_player(session, match.id, 21, name="Nobody")
        with pytest.raises(ValueError, match="200"):
            update_player(session, match.id, 7, name="x" * 201)
        other = _match(session, name="Other Club")
        with pytest.raises(ValueError, match="followed team"):
            assign(session, other.id, serve.id, 7)


@pytest.mark.integration
def test_listing_suggests_the_server_who_kept_serving(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        first = _rally_with(session, match, 1, "away", [("away", "serve", "ace", 21.0, 0.8)])
        second = _rally_with(session, match, 2, "home", [("away", "serve", "error", 41.0, 0.8)])
        assign(session, match.id, _ours(session, first)[0].id, 9)
        second_serve = str(_ours(session, second)[0].id)
        listed = touches(session, match.id)
    assert [t["rally"] for t in listed["touches"]] == [1, 2]
    last = listed["touches"][1]
    assert last["id"] == second_serve
    assert (last["jersey"], last["suggestion"], last["why"]) == (None, 9, "same serving turn")
    assert last["clip"] == {"start": 39.5, "end": 42.0, "at": 41.0}
    assert listed["named"] == 1


def _video(session, match, sha=SHA) -> Video:
    video = Video(
        match_id=match.id,
        original_filename="match.mp4",
        storage_key=f"videos/{sha}.mp4",
        sha256=sha,
        size_bytes=1024,
        width=1280,
        height=720,
        fps=30.0,
        frame_count=3000,
        duration_sec=100.0,
        duration_source="stream",
    )
    session.add(video)
    session.flush()
    return video


@pytest.mark.integration
def test_player_boxes_come_from_detections_of_the_same_video(database, tmp_path):
    with Session(database) as session, session.begin():
        match = _match(session)
        _video(session, match)
        rally = _rally_with(
            session,
            match,
            1,
            "away",
            [("away", "attack", "kill", 1.0, 0.8812), ("away", "set", "good", 2.0, None)],
        )
        attack = _ours(session, rally)[0]
        box = [100.0, 100.0, 140.0, 200.0]
        saved = {
            "video_sha256": SHA,
            "side": "near",
            "clips": [
                {
                    "detections": [
                        {"frame_index": 30, "class": "spike", "score": 0.8812, "bbox": box}
                    ]
                }
            ],
        }
        path = tmp_path / "near.json"
        path.write_text(json.dumps(saved), encoding="utf-8")
        found = player_boxes(session, match.id, [path])
        assert set(found) == {str(attack.id)}
        assert found[str(attack.id)]["half"] == "near"
        assert found[str(attack.id)]["boxes"]["30"] == box
        assert player_boxes(session, match.id, []) == {}

        path.write_text(json.dumps(saved | {"video_sha256": "cd" * 32}), encoding="utf-8")
        with pytest.raises(ValueError, match="different video"):
            player_boxes(session, match.id, [path])


@pytest.mark.integration
def test_jersey_page_serves_touches_boxes_and_numbers(database, tmp_path):
    with Session(database) as session, session.begin():
        match = _match(session)
        rally = _rally_with(session, match, 1, "away", [("away", "attack", "kill", 25.0, 0.9)])
        match_id, touch_id, rally_id = match.id, _ours(session, rally)[0].id, rally.id
    video = tmp_path / "match.mp4"
    video.write_bytes(bytes(range(256)) * 4)
    boxes = {str(touch_id): {"half": "near", "boxes": {"750": [1.0, 2.0, 3.0, 4.0]}}}
    server = JerseyServer(("127.0.0.1", 0), sessionmaker(database), match_id, video, boxes)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body, kind="application/json"):
        request = urllib.request.Request(
            base + path, data=json.dumps(body).encode(), headers={"Content-Type": kind}
        )
        with urllib.request.urlopen(request) as response:
            return json.load(response)

    try:
        with urllib.request.urlopen(base + "/") as response:
            assert b"jersey numbers" in response.read()
        with urllib.request.urlopen(base + "/api/touches") as response:
            assert json.load(response)["touches"][0]["id"] == str(touch_id)
        with urllib.request.urlopen(base + "/api/boxes") as response:
            assert json.load(response) == boxes
        part = urllib.request.Request(base + "/video", headers={"Range": "bytes=0-3"})
        with urllib.request.urlopen(part) as response:
            assert response.status == 206 and response.read() == bytes(range(4))
        listed = post("/api/check", {"set": 1, "checked": True})
        assert listed["sets"] == [{"set": 1, "checked": True}]
        assert listed["touches"][0]["checked_by_person"]

        body = {"touch_id": str(touch_id), "jersey_number": 10}
        with pytest.raises(urllib.error.HTTPError) as refused:
            post("/api/jersey", body, kind="text/plain")
        assert refused.value.code == 404
        listed = post("/api/jersey", body)
        assert listed["touches"][0]["jersey"] == 10 and listed["named"] == 1
        listed = post("/api/player", {"jersey_number": 10, "name": "Setter", "libero": False})
        assert listed["roster"] == [
            {"jersey_number": 10, "name": "Setter", "libero": False, "touches": 1}
        ]
        listed = post("/api/add", {"rally_id": str(rally_id), "skill": "dig", "video_sec": 24})
        dig = listed["touches"][0]
        assert (dig["skill"], dig["source"], dig["video_sec"]) == ("dig", "human", 24.0)
        listed = post("/api/remove", {"touch_id": dig["id"]})
        assert [t["id"] for t in listed["touches"]] == [str(touch_id)]
        listed = post("/api/touch", {"touch_id": str(touch_id), "rejected": True})
        assert listed["touches"][0]["rejected"] and listed["checked"] == 0
        for wrong in ({**body, "jersey_number": 100}, {"touch_id": 5, "jersey_number": 1}, []):
            with pytest.raises(urllib.error.HTTPError) as rejected:
                post("/api/jersey", wrong)
            assert rejected.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def _state(session, rally):
    session.expire_all()
    return [
        (t.skill, t.grade, t.model_skill, t.model_grade, t.source, t.review_status)
        for t in _ours(session, rally)
    ]


@pytest.mark.integration
def test_corrections_reject_touches_and_fix_skills_keeping_the_reviewed_call(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        rally = _rally_with(
            session,
            match,
            1,
            "away",
            [
                ("away", "serve", "in_play", 21.0, 0.8),
                ("away", "attack", "in_play", 24.0, 0.85),
                ("away", "block", "touch", 25.0, 0.86),
                ("away", "attack", "kill", 26.0, 0.9),
            ],
        )
        serve, early, block, kill = _ours(session, rally)
        decide(session, match.id, rally.id, "kill")

        # The kill was listed twice: the reviewed kill moves to the attack left.
        correct(session, match.id, kill.id, rejected=True)
        assert _state(session, rally) == [
            ("serve", "in_play", None, None, "model", "unreviewed"),
            ("attack", "kill", None, "in_play", "model", "corrected"),
            ("block", "touch", None, None, "model", "unreviewed"),
            ("attack", "kill", None, None, "model", "rejected"),
        ]
        listed = rallies(session, match.id)["rallies"][0]
        assert (listed["model_call"], listed["call"]) == ("kill", "kill")
        report = match_report(session, match.id)
        assert report["team_totals"]["away"]["attack"]["total"] == 1

        correct(session, match.id, kill.id, rejected=False)  # back again
        assert _state(session, rally)[1:4:2] == [
            ("attack", "in_play", None, None, "model", "unreviewed"),
            ("attack", "kill", None, None, "model", "confirmed"),
        ]

        # A block that was a dig: the model's skill and grade are kept, and stay kept
        # through another decision, until the skill goes back.
        correct(session, match.id, block.id, skill="dig")
        assert _state(session, rally)[2] == ("dig", "good", "block", "touch", "model", "unreviewed")
        decide(session, match.id, rally.id, "their_error")
        decide(session, match.id, rally.id, "kill")
        assert _state(session, rally)[2] == ("dig", "good", "block", "touch", "model", "unreviewed")
        correct(session, match.id, block.id, skill="block")
        assert _state(session, rally)[2] == ("block", "touch", None, None, "model", "unreviewed")

        # A corrected touch can decide a point, and the model's grade survives it.
        lost = _rally_with(session, match, 2, "home", [("away", "attack", "in_play", 41.0, 0.8)])
        lost.serving_side = "home"
        decide(session, match.id, lost.id, "their_play")
        (wrong,) = _ours(session, lost)
        correct(session, match.id, wrong.id, skill="reception")
        decide(session, match.id, lost.id, "reception_error")
        assert _state(session, lost) == [
            ("reception", "error", "attack", "in_play", "model", "corrected")
        ]
        listed = rallies(session, match.id)["rallies"][1]
        assert (listed["model_call"], listed["call"]) == ("their_play", "reception_error")
        correct(session, match.id, wrong.id, rejected=True)  # the decision gets a new touch
        assert [t[0:2] + t[4:] for t in _state(session, lost)] == [
            ("reception", "ok", "model", "rejected"),
            ("reception", "error", "human", "confirmed"),
        ]

        human = _ours(session, lost)[1]
        for touch, change, message in (
            (serve, {"skill": "attack"}, "serve"),
            (early, {"skill": "serve"}, "serve"),
            (early, {"skill": "spike"}, "one of"),
            (early, {}, "one of rejected"),
            (early, {"rejected": True, "skill": "dig"}, "one of rejected"),
            (early, {"rejected": "yes"}, "true or false"),
            (human, {"rejected": True}, "point review"),
            (wrong, {"skill": "dig"}, "back"),
        ):
            with pytest.raises(ValueError, match=message):
                correct(session, match.id, touch.id, **change)


@pytest.mark.integration
def test_missed_touches_are_added_in_time_order_and_keep_the_reviewed_call(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        rally = _rally_with(
            session,
            match,
            1,
            "away",
            [("away", "set", "good", 24.0, 0.8), ("away", "attack", "in_play", 25.0, 0.9)],
        )
        decide(session, match.id, rally.id, "block")  # nobody saw the block: a touch is added
        (block,) = [t for t in _ours(session, rally) if t.source == "human"]
        assign(session, match.id, block.id, 5)

        reception = add_touch(session, match.id, rally.id, "reception", 22.0)
        dig = add_touch(session, match.id, rally.id, "dig", 24.5)
        session.expire_all()
        got = [
            (t.sequence, t.skill, t.grade, t.source, t.video_sec, t.roster_id is not None)
            for t in _ours(session, rally)
        ]
        assert got == [
            (1, "reception", "ok", "human", 22.0, False),
            (2, "set", "good", "model", 24.0, False),
            (3, "dig", "good", "human", 24.5, False),
            (4, "attack", "in_play", "model", 25.0, False),
            (5, "block", "point", "human", None, True),  # the same touch, still #5
        ]
        assert _ours(session, rally)[4].id == block.id
        assert rallies(session, match.id)["rallies"][0]["call"] == "block"

        remove_touch(session, match.id, dig)
        assert [t.skill for t in _ours(session, rally)] == ["reception", "set", "attack", "block"]
        assert any(t.id == reception for t in _ours(session, rally))

        # A decision keeps a touch added on the page, like one the model saw.
        decide(session, match.id, rally.id, "their_error")
        assert [t.skill for t in _ours(session, rally)] == ["reception", "set", "attack"]

        set_touch = _ours(session, rally)[1]
        for args, message in (
            (("serve", 23.0), "scoreboard"),
            (("dig", 5.0), "inside"),
            (("dig", "23"), "number"),
        ):
            with pytest.raises(ValueError, match=message):
                add_touch(session, match.id, rally.id, *args)
        with pytest.raises(ValueError, match="added on this page"):
            remove_touch(session, match.id, set_touch.id)


@pytest.mark.integration
def test_grades_given_on_the_page_are_where_decisions_start(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        rally = _rally_with(
            session,
            match,
            1,
            "home",
            [("away", "reception", "ok", 21.0, 0.8), ("away", "dig", "good", 25.0, 0.7)],
        )
        rally.serving_side = "home"
        reception, dig = _ours(session, rally)
        decide(session, match.id, rally.id, "their_play")

        # A dig that did not keep the ball up: the other team's point, and a poor dig.
        correct(session, match.id, dig.id, grade="poor")
        assert (dig.grade, dig.checked_grade, dig.model_grade) == ("poor", "poor", "good")
        assert rallies(session, match.id)["rallies"][0]["call"] == "their_play"

        correct(session, match.id, reception.id, grade="perfect")
        decide(session, match.id, rally.id, "reception_error")  # the decision wins
        assert (reception.grade, reception.checked_grade) == ("error", "perfect")
        with pytest.raises(ValueError, match="decided the point"):
            correct(session, match.id, reception.id, grade="poor")
        decide(session, match.id, rally.id, "their_play")  # and starts from the person's grade
        assert [(t.grade, t.model_grade) for t in _ours(session, rally)] == [
            ("perfect", "ok"),
            ("poor", "good"),
        ]
        assert rallies(session, match.id)["rallies"][0]["model_call"] == "their_play"

        correct(session, match.id, reception.id, grade="ok")  # the model's grade again
        assert (reception.grade, reception.checked_grade, reception.model_grade) == (
            "ok",
            None,
            None,
        )
        correct(session, match.id, dig.id, skill="freeball")  # the grade was a dig's
        assert (dig.skill, dig.grade, dig.checked_grade) == ("freeball", "good", None)
        correct(session, match.id, dig.id, grade="poor")
        correct(session, match.id, dig.id, rejected=True)
        assert dig.checked_grade is None

        added = session.get(Touch, add_touch(session, match.id, rally.id, "set", 23.0))
        correct(session, match.id, added.id, grade="poor")
        assert (added.grade, added.checked_grade, added.model_grade) == ("poor", "poor", None)
        for kwargs, message in (
            ({"grade": "perfect"}, "graded one of"),
            ({"grade": "poor", "skill": "dig"}, "one of rejected"),
            ({"skill": "dig"}, "model saw"),
        ):
            with pytest.raises(ValueError, match=message):
                correct(session, match.id, added.id, **kwargs)
        listed = {t["id"]: t for t in touches(session, match.id)["touches"]}
        assert listed[str(added.id)]["checked_grade"] == "poor"


@pytest.mark.integration
def test_touches_checked_on_the_page_count_as_reviewed(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        first = _rally_with(
            session,
            match,
            1,
            "away",
            [("away", "reception", "ok", 22.0, 0.9), ("away", "attack", "kill", 25.0, 0.9)],
        )
        second = _rally_with(session, match, 2, "home", [("away", "dig", "good", 45.0, 0.9)])
        second.set_number = 2
        session.flush()

        def unreviewed():
            return match_report(session, match.id)["records"]["unreviewed_touches"]

        def sets():
            return [(s["set"], s["checked"]) for s in touches(session, match.id)["sets"]]

        assert unreviewed() == 3 and sets() == [(1, False), (2, False)]
        check_set(session, match.id, 1, True)
        assert unreviewed() == 1 and sets() == [(1, True), (2, False)]
        assert [t["checked_by_person"] for t in touches(session, match.id)["touches"]] == [
            True,
            True,
            False,
        ]
        # A change on the page is a check too.
        assign(session, match.id, _ours(session, second)[0].id, 5)
        assert unreviewed() == 0 and sets() == [(1, True), (2, True)]

        # Only reviewed rallies count with reviewed_only; checked touches in them do.
        first.review_status = "confirmed"
        session.flush()
        reviewed = match_report(session, match.id, reviewed_only=True)
        assert reviewed["team_totals"]["away"]["attack"]["total"] == 1
        check_set(session, match.id, 1, False)
        reviewed = match_report(session, match.id, reviewed_only=True)
        assert reviewed["team_totals"]["away"]["attack"]["total"] == 0
        assert unreviewed() == 2 and sets() == [(1, False), (2, True)]

        for wrong in ((3, True), ("1", True), (1, "yes")):
            with pytest.raises(ValueError):
                check_set(session, match.id, *wrong)


@pytest.mark.integration
def test_checks_say_how_the_model_touches_fared(database):
    with Session(database) as session, session.begin():
        match = _match(session)
        # Set 1: the model saw the serve, a reception that was a set, and the kill.
        r1 = _rally_with(
            session,
            match,
            1,
            "away",
            [
                ("away", "serve", "in_play", 20.0, 0.9),
                ("away", "reception", "ok", 22.0, 0.9),
                ("away", "attack", "kill", 25.0, 0.9),
            ],
        )
        # Set 2: the serve came from the scoreboard, the block was no touch, the attack
        # error was missed (point review adds it) and a dig was added on the page.
        r2 = _rally_with(
            session,
            match,
            2,
            "home",
            [("away", "serve", "in_play", 41.0, None), ("away", "block", "touch", 45.0, 0.9)],
        )
        # Set 2: the model saw the attack but called it in play; it was an error.
        r3 = _rally_with(session, match, 3, "home", [("away", "attack", "in_play", 65.0, 0.9)])
        # Set 1: the importer inferred the reception (placed before a set, no detection)
        # and the kill (no time); the model saw neither.
        _rally_with(
            session,
            match,
            4,
            "away",
            [("away", "reception", "ok", 82.0, None), ("away", "attack", "kill", None, None)],
        )
        r2.set_number = r3.set_number = 2
        serve, block = _ours(session, r2)
        serve.source, serve.video_sec, serve.confidence = "scoreboard", None, None
        session.flush()
        decide(session, match.id, r1.id, "kill")
        decide(session, match.id, r2.id, "attack_error")
        decide(session, match.id, r3.id, "attack_error")
        correct(session, match.id, _ours(session, r1)[1].id, skill="set")
        correct(session, match.id, block.id, rejected=True)
        add_touch(session, match.id, r2.id, "dig", 47.0)

        found = checks(session, match.id)

    model = found["model_touches"]
    assert list(model) == ["serve", "reception", "attack", "block", "all"]
    assert model["reception"] == {
        "touches": 1,
        "rejected": 0,
        "other_skill": 1,
        "real_touch": 1.0,
        "right_skill": 0.0,
    }
    assert (model["block"]["rejected"], model["block"]["real_touch"]) == (1, 0.0)
    assert model["all"] == {
        "touches": 5,
        "rejected": 1,
        "other_skill": 1,
        "real_touch": 0.8,
        "right_skill": 0.6,
    }
    by_set = found["model_touches_by_set"]
    assert (by_set["1"]["touches"], by_set["2"]["touches"], by_set["2"]["rejected"]) == (3, 2, 1)
    assert found["inferred_touches"] == {
        "reception": {
            "touches": 1,
            "rejected": 0,
            "other_skill": 0,
            "real_touch": 1.0,
            "right_skill": 1.0,
        }
    }
    assert found["corrected_to"] == {"reception": {"set": 1}}
    assert found["serves"] == {
        "1": {"by_model": 1, "of": 1},
        "2": {"by_model": 0, "of": 1},
        "all": {"by_model": 1, "of": 2},
    }
    assert found["deciding_touches"]["attack"] == {"total": 4, "seen": 2, "graded_right": 1}
    assert found["added"] == {"on_page": {"dig": 1}, "in_point_review": {"attack": 1}}
