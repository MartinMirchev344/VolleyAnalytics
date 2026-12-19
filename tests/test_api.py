"""The web app's API: what it answers, and that one organization never sees another's."""

import json

import pytest
from fastapi.testclient import TestClient
from seed import seed_match
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from volleyanalytics.api.app import create_app
from volleyanalytics.api.deps import current_organization
from volleyanalytics.models import Organization, Rally, Video
from volleyanalytics.stats import match_report
from volleyanalytics.storage import LocalStorage

VIDEO_BYTES = bytes(range(256)) * 4


def _client(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.mark.integration
def test_the_api_lists_a_match_with_its_box_score_rallies_and_video(database, tmp_path):
    (tmp_path / "match.mp4").write_bytes(VIDEO_BYTES)
    with Session(database) as session, session.begin():
        match_id = seed_match(
            session, "Local", video={"storage_key": "match.mp4", "size_bytes": len(VIDEO_BYTES)}
        ).id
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
        ours = seed_match(session, "Local").id
        other = Organization(name="Other club")
        session.add(other)
        session.flush()
        other_id = other.id
        theirs = seed_match(
            session,
            "Other",
            organization=other_id,
            video={"storage_key": "theirs.mp4", "size_bytes": len(VIDEO_BYTES)},
        ).id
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
        match = seed_match(session, "Local")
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


@pytest.mark.integration
def test_point_review_decisions_are_stored_and_can_be_undone(database):
    with Session(database) as session, session.begin():
        match_id = seed_match(session, "Local").id
        other = Organization(name="Other club")
        session.add(other)
        session.flush()
        theirs = seed_match(session, "Other", organization=other.id)
        their_match, their_rally = (
            theirs.id,
            session.scalar(select(Rally.id).where(Rally.match_id == theirs.id)),
        )
    client = _client(create_app(engine=database))
    first = client.get(f"/api/matches/{match_id}/rallies").json()["rallies"][0]
    url = f"/api/matches/{match_id}/rallies/{first['id']}/decision"

    listing = client.put(url, json={"decision": "their_error"}).json()
    decided = listing["rallies"][0]
    assert (decided["call"], decided["reviewed"]) == ("their_error", True)
    assert listing["agreement"]["reviewed"] == 1 and listing["agreement"]["agreed"] == 0
    box = client.get(f"/api/matches/{match_id}/boxscore", params={"reviewed_only": True})
    assert box.json()["records"]["rallies"] == 1

    wrong = client.put(url, json={"decision": "reception_error"})  # they won this rally
    assert wrong.status_code == 400 and "Decision must be one of" in wrong.json()["detail"]
    undone = client.put(url, json={"decision": None}).json()["rallies"][0]
    assert (undone["call"], undone["reviewed"]) == (None, False)
    # A form post (what another site's page could send) is not accepted.
    form = client.put(url, content="decision=ace", headers={"Content-Type": "text/plain"})
    assert form.status_code == 422

    # Another organization's rally is not found, through either match.
    elsewhere = client.put(
        f"/api/matches/{their_match}/rallies/{their_rally}/decision", json={"decision": "kill"}
    )
    assert elsewhere.status_code == 404
    mixed = client.put(
        f"/api/matches/{match_id}/rallies/{their_rally}/decision", json={"decision": "kill"}
    )
    assert mixed.status_code == 400
    with Session(database) as session:
        assert session.get(Rally, their_rally).review_status == "unreviewed"


@pytest.mark.integration
def test_touch_checking_changes_players_skills_and_touches(database, tmp_path):
    with Session(database) as session, session.begin():
        match = seed_match(
            session, "Local", video={"storage_key": "match.mp4", "size_bytes": len(VIDEO_BYTES)}
        )
        match_id, sha = match.id, session.scalar(select(Video.sha256))
    ours = tmp_path / "near.json"
    ours.write_text(
        json.dumps(
            {
                "video_sha256": sha,
                "side": "near",
                "clips": [
                    {
                        "detections": [
                            {
                                "frame_index": 840,
                                "class": "spike",
                                "score": 0.9,
                                "bbox": [1, 2, 3, 4],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    other_video = tmp_path / "other.json"
    other_video.write_text(json.dumps({"video_sha256": "f" * 64, "clips": []}), encoding="utf-8")
    client = _client(create_app(engine=database, detections=[ours, other_video]))
    base = f"/api/matches/{match_id}"

    listing = client.get(f"{base}/touches").json()
    assert [t["jersey"] for t in listing["touches"]] == [7, 7, 7]
    first, rally_id = listing["touches"][0]["id"], listing["touches"][0]["rally_id"]

    boxes = client.get(f"{base}/touches/boxes").json()
    assert list(boxes) == [first] and boxes[first]["half"] == "near"
    assert boxes[first]["boxes"]["840"] == [1, 2, 3, 4]

    listing = client.put(f"{base}/touches/{first}/jersey", json={"jersey_number": 9}).json()
    assert listing["touches"][0]["jersey"] == 9
    assert [p["jersey_number"] for p in listing["roster"]] == [7, 9]

    rejected = client.patch(f"{base}/touches/{first}", json={"rejected": True}).json()
    assert rejected["touches"][0]["rejected"] is True
    both = client.patch(f"{base}/touches/{first}", json={"rejected": False, "skill": "dig"})
    assert both.status_code == 400 and "Send one of" in both.json()["detail"]

    added = client.post(
        f"{base}/touches", json={"rally_id": rally_id, "skill": "dig", "video_sec": 25.0}
    )
    assert added.status_code == 201
    new = [t for t in added.json()["touches"] if t["source"] == "human"]
    assert [(t["skill"], t["video_sec"]) for t in new] == [("dig", 25.0)]
    outside = client.post(
        f"{base}/touches", json={"rally_id": rally_id, "skill": "dig", "video_sec": 99.0}
    )
    assert outside.status_code == 400
    assert len(client.delete(f"{base}/touches/{new[0]['id']}").json()["touches"]) == 3

    checked = client.put(f"{base}/sets/1/checked", json={"checked": True}).json()
    assert checked["sets"] == [{"set": 1, "checked": True}, {"set": 2, "checked": False}]
    named = client.patch(f"{base}/roster/7", json={"name": "  Ivan   Petrov "}).json()
    assert {p["jersey_number"]: p["name"] for p in named["roster"]}[7] == "Ivan Petrov"
    assert client.patch(f"{base}/roster/99", json={"libero": True}).status_code == 400


@pytest.mark.integration
def test_match_details_team_names_and_jersey_numbers_are_corrected(database):
    with Session(database) as session, session.begin():
        match_id = seed_match(session, "Local").id
        other = Organization(name="Other club")
        session.add(other)
        session.flush()
        their_match = seed_match(session, "Other", organization=other.id).id
        seed_match(session, "Taken")  # a second local match, whose teams' names are taken
    client = _client(create_app(engine=database))
    url = f"/api/matches/{match_id}"

    changed = client.patch(
        url,
        json={
            "venue": "  Sports   Hall ",
            "city": "Razlog",
            "spectators": 250,
            "second_referee": "B. Referee",
            "starts_at": "2026-11-02T18:30:00+02:00",
            "competition": "",
        },
    ).json()
    assert (changed["venue"], changed["city"], changed["spectators"]) == (
        "Sports Hall",
        "Razlog",
        250,
    )
    assert changed["referees"] == ["A. Referee", "B. Referee"]
    assert changed["starts_at"] == "2026-11-02T16:30:00Z"
    assert changed["competition"] is None  # blank clears it
    # A missing field stays; null clears one.
    assert client.patch(url, json={"city": None}).json()["venue"] == "Sports Hall"
    assert client.get(url).json()["city"] is None
    assert client.patch(url, json={"spectators": -1}).status_code == 422
    assert client.patch(url, json={"home_team": "x"}).status_code == 422
    assert client.patch(url, json={"starts_at": "2026-11-02T18:30:00"}).status_code == 400

    renamed = client.patch(f"{url}/teams/away", json={"name": " New  Away "}).json()
    assert renamed["away_team"] == "New Away"
    taken = client.patch(f"{url}/teams/home", json={"name": "Taken Home"})
    assert taken.status_code == 400 and "already called" in taken.json()["detail"]
    # Another organization may use the name; a blank name or a third side is refused.
    assert client.patch(f"{url}/teams/home", json={"name": "Other Home"}).status_code == 200
    assert client.patch(f"{url}/teams/home", json={"name": "  "}).status_code == 400
    assert client.patch(f"{url}/teams/both", json={"name": "Both"}).status_code == 422

    roster = f"{url}/roster/7"
    moved = client.patch(roster, json={"number": 9}).json()
    assert [(p["jersey_number"], p["name"]) for p in moved["roster"]] == [(9, "Local Hitter")]
    assert [t["jersey"] for t in moved["touches"]] == [9, 9, 9]
    both = client.patch(f"{url}/roster/9", json={"number": 7, "libero": True}).json()
    assert [(p["jersey_number"], p["libero"]) for p in both["roster"]] == [(7, True)]
    assert client.patch(f"{url}/roster/8", json={"number": 9}).status_code == 400
    assert client.patch(roster, json={"number": 100}).status_code == 422

    # Another organization's match cannot be changed.
    for path, body in (("", {"venue": "x"}), ("/teams/home", {"name": "x"})):
        assert client.patch(f"/api/matches/{their_match}{path}", json=body).status_code == 404


def test_the_interfaces_copy_of_the_api_description_is_current():
    from pathlib import Path

    from volleyanalytics.api.app import openapi_schema

    committed = Path(__file__).resolve().parents[1] / "web" / "src" / "api" / "openapi.json"
    assert json.loads(committed.read_text(encoding="utf-8")) == openapi_schema(), (
        "Run `volleyanalytics api-schema`, then `npm run api-types` in web/."
    )
