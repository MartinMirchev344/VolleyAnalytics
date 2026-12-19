"""The web app's API: what it answers, and that one organization never sees another's."""

import hashlib
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from volleyanalytics.api.app import create_app
from volleyanalytics.api.deps import current_organization
from volleyanalytics.models import (
    Match,
    MatchRoster,
    Organization,
    Player,
    Rally,
    Team,
    Touch,
    Video,
)
from volleyanalytics.stats import match_report
from volleyanalytics.storage import LocalStorage

VIDEO_BYTES = bytes(range(256)) * 4


def _client(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def _seed(session: Session, prefix: str, organization=None, video_key=None) -> Match:
    """A match that follows the away team: two rallies in set 1, one in set 2."""
    owner = {"organization_id": organization} if organization else {}
    home, away = Team(name=f"{prefix} Home", **owner), Team(name=f"{prefix} Away", **owner)
    session.add_all([home, away])
    session.flush()
    match = Match(
        home_team_id=home.id,
        away_team_id=away.id,
        followed_side="away",
        competition="U20",
        starts_at=datetime(2026, 11, 1, 17, tzinfo=UTC),
        venue="Hall",
        first_referee="A. Referee",
        **owner,
    )
    session.add(match)
    session.flush()
    player = Player(display_name=f"{prefix} Hitter", **owner)
    session.add(player)
    session.flush()
    entry = MatchRoster(match_id=match.id, player_id=player.id, side="away", jersey_number=7)
    session.add(entry)
    session.flush()
    for set_number, number, winner, grade in (
        (1, 1, "away", "kill"),
        (1, 2, "home", "error"),
        (2, 1, "away", "kill"),
    ):
        rally = Rally(
            match_id=match.id,
            set_number=set_number,
            rally_number=number,
            serving_side="away",
            winning_side=winner,
            start_sec=20.0 * number,
            end_sec=20.0 * number + 10,
            source="scoreboard",
        )
        session.add(rally)
        session.flush()
        session.add(
            Touch(
                match_id=match.id,
                rally_id=rally.id,
                sequence=1,
                side="away",
                roster_id=entry.id,
                skill="attack",
                grade=grade,
                video_sec=20.0 * number + 8,
                source="model",
            )
        )
    if video_key:
        session.add(
            Video(
                match_id=match.id,
                original_filename=video_key,
                storage_key=video_key,
                sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                size_bytes=len(VIDEO_BYTES),
                width=1280,
                height=720,
                fps=30.0,
                frame_count=300,
                duration_sec=10.0,
                duration_source="container",
                **owner,
            )
        )
    session.flush()
    return match


@pytest.mark.integration
def test_the_api_lists_a_match_with_its_box_score_rallies_and_video(database, tmp_path):
    (tmp_path / "match.mp4").write_bytes(VIDEO_BYTES)
    with Session(database) as session, session.begin():
        match_id = _seed(session, "Local", video_key="match.mp4").id
    client = _client(create_app(engine=database, storage=LocalStorage(tmp_path)))

    health = client.get("/api/health")
    assert health.json() == {"status": "ok", "database": True}
    assert health.headers["cache-control"] == "no-store"

    (listed,) = client.get("/api/matches").json()
    assert listed["id"] == str(match_id) and listed["away_team"] == "Local Away"
    assert listed["sets"] == [
        {"set_number": 1, "home": 1, "away": 1},
        {"set_number": 2, "home": 0, "away": 1},
    ]
    assert listed["has_video"] is True

    detail = client.get(f"/api/matches/{match_id}").json()
    assert detail["referees"] == ["A. Referee"]
    assert detail["video"] == {
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "frame_count": 300,
        "duration_sec": 10.0,
    }

    box = client.get(f"/api/matches/{match_id}/boxscore").json()
    with Session(database) as session:
        expected = match_report(session, match_id)
    assert box["records"] == expected["records"]
    (hitter,) = box["players"]
    assert (hitter["jersey_number"], hitter["attack"]["kills"], hitter["attack"]["errors"]) == (
        7,
        2,
        1,
    )
    reviewed = client.get(f"/api/matches/{match_id}/boxscore", params={"reviewed_only": True})
    assert (
        reviewed.json()["reviewed_only"] is True
        and reviewed.json()["players"][0]["attack"]["total"] == 0
    )

    listing = client.get(f"/api/matches/{match_id}/rallies").json()
    assert [r["model_call"] for r in listing["rallies"]] == ["kill", "attack_error", "kill"]
    assert listing["agreement"]["total"] == 3 and listing["agreement"]["reviewed"] == 0

    whole = client.get(f"/api/matches/{match_id}/video")
    assert whole.status_code == 200 and whole.content == VIDEO_BYTES
    assert whole.headers["content-type"] == "video/mp4"
    part = client.get(f"/api/matches/{match_id}/video", headers={"Range": "bytes=2-5"})
    assert part.status_code == 206
    assert part.headers["content-range"] == f"bytes 2-5/{len(VIDEO_BYTES)}"
    assert part.content == VIDEO_BYTES[2:6]


@pytest.mark.integration
def test_an_organization_never_sees_another_organizations_match(database, tmp_path):
    (tmp_path / "theirs.mp4").write_bytes(VIDEO_BYTES)
    with Session(database) as session, session.begin():
        ours = _seed(session, "Local").id
        other = Organization(name="Other club")
        session.add(other)
        session.flush()
        other_id = other.id
        theirs = _seed(session, "Other", organization=other_id, video_key="theirs.mp4").id
    app = create_app(engine=database, storage=LocalStorage(tmp_path))
    client = _client(app)

    assert [m["id"] for m in client.get("/api/matches").json()] == [str(ours)]
    for path in ("", "/boxscore", "/rallies", "/video"):
        found = client.get(f"/api/matches/{theirs}{path}")
        assert found.status_code == 404, path
        assert found.json() == {"detail": "No such match."}

    app.dependency_overrides[current_organization] = lambda: other_id
    assert [m["id"] for m in client.get("/api/matches").json()] == [str(theirs)]
    assert client.get(f"/api/matches/{theirs}/video").status_code == 200
    assert client.get(f"/api/matches/{ours}").status_code == 404


@pytest.mark.integration
def test_review_needs_a_match_that_follows_one_team(database):
    with Session(database) as session, session.begin():
        match = _seed(session, "Local")
        match.followed_side = None
        match_id = match.id
    client = _client(create_app(engine=database))
    answer = client.get(f"/api/matches/{match_id}/rallies")
    assert answer.status_code == 400
    assert "follows no single team" in answer.json()["detail"]
    assert client.get(f"/api/matches/{match_id}/video").status_code == 404


def _offline_app(**options):
    # The engine never connects: these routes need no database.
    engine = create_engine("postgresql+psycopg://nobody:none@127.0.0.1:1/none")
    return create_app(engine=engine, **options)


def test_other_host_names_are_refused():
    client = TestClient(_offline_app(), base_url="http://volley.example.com")
    assert client.get("/api/matches").status_code == 400


def test_the_built_interface_is_served_for_every_page_path(tmp_path):
    ui = tmp_path / "dist"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<p>app</p>", encoding="utf-8")
    (ui / "assets" / "app-1a2b.js").write_text("run()", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("private", encoding="utf-8")
    client = _client(_offline_app(ui_dir=ui))

    for path in ("/", "/matches/123/review", "/../secret.txt", "/%2e%2e/secret.txt"):
        page = client.get(path)
        assert page.status_code == 200 and page.text == "<p>app</p>", path
        assert page.headers["cache-control"] == "no-cache"
    asset = client.get("/assets/app-1a2b.js")
    assert asset.text == "run()" and "immutable" in asset.headers["cache-control"]
    missing = client.get("/api/nothing")
    assert missing.status_code == 404 and missing.json() == {"detail": "Not found."}

    unbuilt = _client(_offline_app(ui_dir=tmp_path / "missing")).get("/")
    assert unbuilt.status_code == 503 and "npm run build" in unbuilt.text
