"""Point review: decisions stored on the followed team's touches, and the local page."""

import json
import threading
import urllib.error
import urllib.request

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from volleyanalytics.models import Match, Rally, Team, Touch
from volleyanalytics.review import (
    ReviewServer,
    check_calls,
    decide,
    options,
    point_call,
    rallies,
)
from volleyanalytics.stats import match_report


def test_options_fit_who_served():
    serving_us = Rally(serving_side="away", winning_side="away")
    serving_them = Rally(serving_side="home", winning_side="home")
    unknown = Rally(serving_side=None, winning_side="home")
    assert options(serving_us, "away") == ["ace", "kill", "block", "their_error"]
    assert options(serving_them, "away") == [
        "reception_error",
        "attack_error",
        "blocked",
        "other_error",
        "their_play",
    ]
    assert "serve_error" in options(unknown, "away") and "reception_error" in options(
        unknown, "away"
    )


def test_point_call_reads_the_followed_teams_last_deciding_touch():
    us = "away"
    assert point_call([(us, "serve", "in_play"), (us, "attack", "kill")], us, us) == "kill"
    assert point_call([(us, "serve", "in_play")], us, us) == "their_error"
    assert point_call([(us, "attack", "blocked")], "home", us) == "blocked"
    assert point_call([(us, "set", "error")], "home", us) == "other_error"
    assert point_call([(us, "attack", "in_play")], "home", us) == "their_play"
    # The other team's touches never decide the followed team's call.
    assert point_call([("home", "attack", "kill")], us, us) == "their_error"


def _followed_match(session: Session) -> Match:
    home, away = Team(name="Home Club"), Team(name="Away Club")
    session.add_all([home, away])
    session.flush()
    match = Match(home_team_id=home.id, away_team_id=away.id, followed_side="away")
    session.add(match)
    session.flush()
    return match


def _model_rally(session, match, number, serving, winning, touches) -> Rally:
    rally = Rally(
        match_id=match.id,
        set_number=1,
        rally_number=number,
        serving_side=serving,
        winning_side=winning,
        start_sec=20.0 * number,
        end_sec=20.0 * number + 15,
        source="scoreboard",
    )
    session.add(rally)
    session.flush()
    for sequence, (skill, grade, second) in enumerate(touches, start=1):
        session.add(
            Touch(
                match_id=match.id,
                rally_id=rally.id,
                sequence=sequence,
                side="away",
                skill=skill,
                grade=grade,
                video_sec=second,
                source="scoreboard" if second is None else "model",
            )
        )
    session.flush()
    return rally


def _grades(session, rally):
    rows = session.scalars(
        select(Touch).where(Touch.rally_id == rally.id).order_by(Touch.sequence)
    ).all()
    return [(t.skill, t.grade, t.model_grade, t.source, t.review_status) for t in rows]


@pytest.mark.integration
def test_decisions_regrade_touches_and_can_be_undone(database):
    with Session(database) as session, session.begin():
        match = _followed_match(session)
        # r1: we served, the model said kill; the reviewer saw the far team hit out.
        r1 = _model_rally(
            session, match, 1, "away", "away", [("serve", "in_play", None), ("attack", "kill", 25)]
        )
        # r2: they served, the model saw nothing deciding; we lost on a reception error.
        r2 = _model_rally(session, match, 2, "home", "home", [("reception", "ok", 43)])
        # r3: we lost; the model said attack error and is right.
        r3 = _model_rally(session, match, 3, "home", "home", [("attack", "error", 65)])
        # r4: we lost; the model said attack error, but the ball was blocked.
        r4 = _model_rally(session, match, 4, "home", "home", [("attack", "error", 85)])
        # r5: we lost; the model saw nothing, but we touched the net.
        r5 = _model_rally(session, match, 5, "home", "home", [("dig", "good", 104)])

        decide(session, match.id, r1.id, "their_error")
        decide(session, match.id, r2.id, "reception_error")
        decide(session, match.id, r3.id, "attack_error")
        decide(session, match.id, r4.id, "blocked")
        decide(session, match.id, r5.id, "other_error")

        assert _grades(session, r1)[1] == ("attack", "in_play", "kill", "model", "corrected")
        assert _grades(session, r2) == [("reception", "error", "ok", "model", "corrected")]
        assert _grades(session, r3) == [("attack", "error", None, "model", "confirmed")]
        assert _grades(session, r4) == [("attack", "blocked", "error", "model", "corrected")]
        assert _grades(session, r5)[-1] == ("fault", "error", None, "human", "confirmed")

        listed = rallies(session, match.id)
        assert [r["model_call"] for r in listed["rallies"]] == [
            "kill",
            "their_play",
            "attack_error",
            "attack_error",
            "their_play",
        ]
        assert [r["call"] for r in listed["rallies"]] == [
            "their_error",
            "reception_error",
            "attack_error",
            "blocked",
            "other_error",
        ]
        assert listed["agreement"]["reviewed"] == 5 and listed["agreement"]["agreed"] == 1
        assert listed["agreement"]["model_call_to_reviewed_call"]["their_play"] == {
            "reception_error": 1,
            "other_error": 1,
        }
        assert listed["rallies"][0]["clip_start_sec"] == 23.0  # 2 s before the last touch

        reviewed = match_report(session, match.id, reviewed_only=True)
        won = {e["side"]: e for e in reviewed["points_won"]}
        assert won["away"]["opponent_error"] == 1  # r1, by the followed-team rule
        # r2 is their ace, r3 and r5 our errors, r4 their block.
        home = won["home"]
        assert (home["serve"], home["opponent_error"], home["block"]) == (1, 2, 1)

        # Deciding again starts from the model's grades; no decision undoes the review.
        decide(session, match.id, r5.id, "attack_error")
        assert _grades(session, r5)[-1] == ("attack", "error", None, "human", "confirmed")
        decide(session, match.id, r1.id, None)
        assert _grades(session, r1)[1] == ("attack", "kill", None, "model", "unreviewed")
        assert session.get(Rally, r1.id).review_status == "unreviewed"

        with pytest.raises(ValueError, match="one of"):
            decide(session, match.id, r2.id, "kill")  # they won r2


@pytest.mark.integration
def test_fresh_records_are_checked_against_the_reviewed_calls(database):
    with Session(database) as session, session.begin():
        match = _followed_match(session)
        won = _model_rally(session, match, 1, "away", "away", [("attack", "kill", 25)])
        lost = _model_rally(session, match, 2, "home", "home", [("attack", "in_play", 45)])
        _model_rally(session, match, 3, "home", "home", [])  # not reviewed
        decide(session, match.id, won.id, "kill")
        decide(session, match.id, lost.id, "attack_error")

        def touch(rally, grade):
            return {"rally": rally, "team": "guest", "skill": "attack", "grade": grade}

        records = {
            "fps": 30.0,
            "team": "guest",
            "rallies": [
                {"set": 1, "end_frame": 35 * 30, "winner": "guest"},
                {"set": 1, "end_frame": 56.5 * 30, "winner": "home"},  # read 1.5 s later
                {"set": 1, "end_frame": 75 * 30, "winner": "home"},
                {"set": 2, "end_frame": 35 * 30, "winner": "home"},  # no such rally stored
            ],
            "touches": [touch(0, "kill"), touch(1, "in_play")],
        }
        assert check_calls(session, match.id, records) == {
            "reviewed": 2,
            "compared": 2,
            "agreed": 1,
            "by_set": {"1": {"compared": 2, "agreed": 1}},
            "model_call_to_reviewed_call": {"their_play": {"attack_error": 1}},
        }
        far = [{**records["rallies"][0], "end_frame": 38 * 30}, *records["rallies"][1:]]
        assert check_calls(session, match.id, records | {"rallies": far})["compared"] == 1
        with pytest.raises(ValueError, match="--team"):
            check_calls(session, match.id, records | {"team": "home"})


@pytest.mark.integration
def test_review_page_serves_rallies_video_ranges_and_decisions(database, tmp_path):
    with Session(database) as session, session.begin():
        match = _followed_match(session)
        rally = _model_rally(session, match, 1, "away", "away", [("attack", "kill", 25)])
        match_id, rally_id = match.id, rally.id
    video = tmp_path / "match.mp4"
    video.write_bytes(bytes(range(256)) * 4)
    server = ReviewServer(("127.0.0.1", 0), sessionmaker(database), match_id, video)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as response:
            assert b"Point review" in response.read()
        with urllib.request.urlopen(base + "/api/rallies") as response:
            assert json.load(response)["rallies"][0]["model_call"] == "kill"

        part = urllib.request.Request(base + "/video", headers={"Range": "bytes=10-19"})
        with urllib.request.urlopen(part) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == "bytes 10-19/1024"
            assert response.read() == bytes(range(10, 20))

        body = json.dumps({"rally_id": str(rally_id), "decision": "block"}).encode()
        plain = urllib.request.Request(base + "/api/decide", data=body)  # not JSON
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(plain)
        assert refused.value.code == 404
        sent = urllib.request.Request(
            base + "/api/decide", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(sent) as response:
            assert json.load(response)["rallies"][0]["call"] == "block"
        wrong = json.dumps({"rally_id": str(rally_id), "decision": "their_play"}).encode()
        bad = urllib.request.Request(
            base + "/api/decide", data=wrong, headers={"Content-Type": "application/json"}
        )
        with pytest.raises(urllib.error.HTTPError) as rejected:
            urllib.request.urlopen(bad)
        assert rejected.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
