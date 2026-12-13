import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from volleyanalytics.db import database_url


@pytest.fixture
def database(monkeypatch):
    """A migrated, disposable schema in the dedicated test database."""
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("Set TEST_DATABASE_URL to a dedicated disposable PostgreSQL database")
    url = database_url("TEST_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", url)
    schema = "vv_test_" + uuid4().hex
    admin = create_engine(url, connect_args={"connect_timeout": 5})
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(
        url, connect_args={"connect_timeout": 5, "options": f"-csearch_path={schema}"}
    )
    try:
        config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture
def court_file(tmp_path):
    """A calibration whose court fills the middle of a 1280x720 frame, and its file."""
    from volleyanalytics.calibration import CourtCalibration

    court = CourtCalibration(
        [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        None,
        1280,
        720,
        0,
        "a" * 64,
        "test",
        "2026-12-12T00:00:00+00:00",
        mode="strict_court",
    )
    path = tmp_path / "court.json"
    court.save(path)
    return court, str(path)


@pytest.fixture
def box_at():
    """A player box (1280x720 pixels) whose feet stand at a court position in metres."""
    import numpy as np

    def place(court, across_m, depth_m):
        to_image = np.linalg.inv(court.court_transform(1280, 720))
        x, y, w = to_image @ np.array([across_m, depth_m, 1.0])
        x, y = x / w, y / w
        return [float(x - 20), float(y - 150), float(x + 20), float(y)]

    return place


@pytest.fixture
def permitted_video(tmp_path):
    """A 40-frame, 10 fps video whose frame brightness encodes its index, and its permission."""
    import json

    import cv2
    import numpy as np

    from volleyanalytics.video import file_sha256

    video = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for index in range(40):
        writer.write(np.full((240, 320, 3), index * 6, dtype=np.uint8))
    writer.release()
    permission = tmp_path / "permission.json"
    permission.write_text(
        json.dumps(
            {
                "recording_id": "match",
                "sha256": file_sha256(video),
                "owner": "test",
                "permission_evidence": "fixture",
                "allowed_uses": "tests",
                "split": "development",
                "processing_permitted": True,
            }
        )
    )
    return video, permission
