"""Serve the web app on a fresh test schema with a small seeded match, for the interface's
end-to-end tests (web/playwright.config.ts starts it). Needs TEST_DATABASE_URL and a built
interface (web/dist). The schema is replaced on every start."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from alembic import command
from alembic.config import Config
from seed import seed_match
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from volleyanalytics.api.app import create_app
from volleyanalytics.db import database_url
from volleyanalytics.storage import LocalStorage

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "vv_e2e"
FPS, SECONDS, WIDTH, HEIGHT = 10, 140, 320, 180
# The player box of the first touch (an attack at 28 s, confidence 0.9; see seed.py).
PLAYER_BOX = [100, 40, 160, 150]


def write_video(path: Path) -> None:
    """A WebM (VP8, which browsers play) that shows its own time on every frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write WebM (VP8) video here.")
    for index in range(FPS * SECONDS):
        image = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
        label = f"{index / FPS:6.1f} s"
        cv2.putText(image, label, (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        writer.write(image)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8123)
    args = parser.parse_args()

    url = database_url("TEST_DATABASE_URL")
    admin = create_engine(url, connect_args={"connect_timeout": 5})
    with admin.begin() as connection:
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{SCHEMA}" CASCADE'))
        connection.execute(text(f'CREATE SCHEMA "{SCHEMA}"'))
    admin.dispose()
    engine = create_engine(
        url, connect_args={"connect_timeout": 5, "options": f"-csearch_path={SCHEMA}"}
    )
    config = Config(str(ROOT / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage = Path(tempfile.mkdtemp(prefix="volleyanalytics-e2e-"))
    video = storage / "match.webm"
    write_video(video)
    with Session(engine) as session, session.begin():
        seed_match(
            session,
            "E2E",
            video={
                "storage_key": video.name,
                "size_bytes": video.stat().st_size,
                "width": WIDTH,
                "height": HEIGHT,
                "fps": float(FPS),
                "frame_count": FPS * SECONDS,
                "duration_sec": float(SECONDS),
            },
        )
    detections = storage / "near.json"
    detections.write_text(
        json.dumps(
            {
                "video_sha256": hashlib.sha256(b"E2E").hexdigest(),  # as seed_match sets it
                "side": "near",
                "clips": [
                    {
                        "detections": [
                            {
                                "frame_index": 28 * FPS,
                                "class": "spike",
                                "score": 0.9,
                                "bbox": PLAYER_BOX,
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    app = create_app(
        engine=engine,
        storage=LocalStorage(storage),
        ui_dir=ROOT / "web" / "dist",
        detections=[detections],
    )
    print(f"End-to-end server: http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
