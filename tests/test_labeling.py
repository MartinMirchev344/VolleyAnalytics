import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from volleyanalytics.labeling import (
    ACTION_LABELS,
    BALL_LABEL_CONFIG,
    LABEL_CONFIG,
    LABELS,
    action_label_config,
    export_action_clips,
    export_ball_frames,
    export_batch,
    label_studio_env,
    parse_clock,
    parse_span,
    rectangle_result,
    start_label_studio,
    stratified_indices,
)
from volleyanalytics.video import file_sha256


def _video_with_permission(tmp_path, frames=40, fps=10):
    video = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for index in range(frames):  # Each frame's brightness encodes its index.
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


def test_clock_and_span_parsing():
    assert parse_clock("75") == 75 and parse_clock("14:05") == 845
    assert parse_clock("1:02:30.5") == 3750.5
    assert parse_span("14:00-17:00") == (840, 1020)
    for bad in ("14-05:x", "1:2:3:4", ""):
        with pytest.raises(ValueError):
            parse_clock(bad)
    with pytest.raises(ValueError, match="end after"):
        parse_span("17:00-14:00")


def test_action_config_lists_the_touch_skills():
    root = ET.fromstring(action_label_config(29.97))
    assert [label.get("value") for label in root.iter("Label")] == list(ACTION_LABELS)
    assert root.find("Video").get("frameRate") == "29.97"


def test_action_clips_hold_exact_frames(tmp_path):
    video, permission = _video_with_permission(tmp_path)
    output = tmp_path / "actions-01"
    summary = export_action_clips(
        video=video, permission=permission, output=output, spans=[(2.5, 3.0), (0.5, 1.2)]
    )
    assert summary["clips"] == [
        {"start_frame": 5, "end_frame": 12},
        {"start_frame": 25, "end_frame": 30},
    ]
    tasks = json.loads((output / "tasks.json").read_text(encoding="utf-8"))
    for task, (first, last) in zip(tasks, ((5, 12), (25, 30)), strict=True):
        data = task["data"]
        assert data["start_frame"] == first and data["fps"] == 10
        name = data["video"].split("/")[-1]
        assert data["video"] == f"/data/local-files/?d=actions-01/clips/{name}"
        clip = cv2.VideoCapture(str(output / "clips" / name))
        brightness = []
        while True:
            ok, frame = clip.read()
            if not ok:
                break
            brightness.append(float(frame.mean()))
        clip.release()
        # Every clip frame is the match frame it claims to be (VP8 adds small noise).
        assert len(brightness) == last - first
        assert all(abs(b - (first + i) * 6) < 4 for i, b in enumerate(brightness))
    with pytest.raises(ValueError, match="overlap"):
        export_action_clips(
            video=video, permission=permission, output=tmp_path / "x", spans=[(0, 2), (1, 3)]
        )
    with pytest.raises(ValueError, match="new batch"):
        export_action_clips(video=video, permission=permission, output=output, spans=[(0, 1)])


def test_ball_frames_are_every_step_th_frame_of_each_span(tmp_path):
    video, permission = _video_with_permission(tmp_path)
    output = tmp_path / "ball-01"
    summary = export_ball_frames(
        video=video, permission=permission, output=output, spans=[(2.5, 3.0), (0.5, 1.2)], step=2
    )
    assert summary["frames"] == 7 and summary["step"] == 2
    tasks = json.loads((output / "tasks.json").read_text(encoding="utf-8"))
    assert [t["data"]["frame_index"] for t in tasks] == [5, 7, 9, 11, 25, 27, 29]
    for task in tasks:
        data = task["data"]
        assert data["fps"] == 10 and data["split"] == "test" and "predictions" not in task
        image = cv2.imread(str(output / "images" / data["image"].split("/")[-1]))
        assert abs(float(image.mean()) - data["frame_index"] * 6) < 3
    root = ET.fromstring((output / "label-config.xml").read_text(encoding="utf-8"))
    assert root.find("KeyPointLabels").find("Label").get("value") == "ball"
    assert (output / "label-config.xml").read_text(encoding="utf-8") == BALL_LABEL_CONFIG
    with pytest.raises(ValueError, match="step"):
        export_ball_frames(
            video=video, permission=permission, output=tmp_path / "x", spans=[(0, 1)], step=0
        )


def test_sampling_is_spread_reproducible_and_in_range():
    picks = stratified_indices(1000, 10, seed=3)
    assert picks == stratified_indices(1000, 10, seed=3)
    assert picks != stratified_indices(1000, 10, seed=4)
    # One pick from each tenth of the video, so the sample covers the whole match.
    assert [p // 100 for p in picks] == list(range(10))
    assert len(set(stratified_indices(50, 50, seed=1))) == 50
    with pytest.raises(ValueError):
        stratified_indices(10, 11, seed=1)


def test_rectangle_is_in_percent_and_clipped():
    result = rectangle_result([-10, 90, 140, 200], width=200, height=100, label="player", score=0.5)
    value = result["value"]
    assert (value["x"], value["y"], value["width"], value["height"]) == (0, 90, 70, 10)
    assert value["rectanglelabels"] == ["player"]
    with pytest.raises(ValueError, match="no area"):
        rectangle_result([210, 0, 220, 10], width=200, height=100, label="player", score=0.5)


def test_label_studio_runs_without_telemetry_and_serves_local_frames(tmp_path):
    env = label_studio_env({"PATH": "x", "LABEL_STUDIO_SENTRY_DSN": "https://example"}, tmp_path)
    assert env["PATH"] == "x"
    assert env["LABEL_STUDIO_SENTRY_DSN"] == "" and env["LABEL_STUDIO_FRONTEND_SENTRY_DSN"] == ""
    assert env["LABEL_STUDIO_COLLECT_ANALYTICS"] == "false"
    assert env["LABEL_STUDIO_LATEST_VERSION_CHECK"] == "false"
    assert env["LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"] == str((tmp_path / "labeling").resolve())
    assert env["LABEL_STUDIO_BASE_DATA_DIR"] == str((tmp_path / "label-studio").resolve())


def test_missing_label_studio_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not installed"):
        start_label_studio(executable=tmp_path / "missing.exe")


def test_label_config_lists_the_labels():
    root = ET.fromstring(LABEL_CONFIG)
    assert [label.get("value") for label in root.iter("Label")] == list(LABELS)


def test_export_writes_exact_frames_split_by_time(tmp_path):
    ultralytics = pytest.importorskip("ultralytics")
    video = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for index in range(40):  # Each frame's brightness encodes its index.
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
    model = ultralytics.YOLO("yolo26n.yaml")  # random weights; nothing is downloaded
    model.save(str(tmp_path / "random.pt"))
    manifest = tmp_path / "model.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "random",
                "task": "players",
                "source_url": "fixture",
                "code_license_url": "fixture",
                "weights_license_url": "fixture",
                "reviewed_by": "test",
                "checkpoint": "random.pt",
                "sha256": file_sha256(tmp_path / "random.pt"),
                "usage_decision": "permitted",
                "inference_permitted": True,
                "class_map": {model.names[0]: "player"},
            }
        )
    )
    output = tmp_path / "batch-01"
    summary = export_batch(
        video=video,
        permission=permission,
        model_manifest=manifest,
        output=output,
        count=8,
        test_from_sec=3.0,
        image_size=320,
        seed=2,
    )
    tasks = json.loads((output / "tasks.json").read_text(encoding="utf-8"))
    assert summary["frames"] == len(tasks) == 8
    assert summary["train_frames"] == 6 and summary["test_frames"] == 2  # 3.0 s = frame 30
    for task in tasks:
        data = task["data"]
        assert data["split"] == ("test" if data["frame_index"] >= 30 else "train")
        name = data["image"].split("/")[-1]
        assert data["image"] == f"/data/local-files/?d=batch-01/images/{name}"
        image = cv2.imread(str(output / "images" / name))
        # The saved image is the frame its index claims (MJPG adds small noise).
        assert abs(float(image.mean()) - data["frame_index"] * 6) < 3
    test_only = export_batch(
        video=video,
        permission=permission,
        model_manifest=manifest,
        output=tmp_path / "test-01",
        count=8,
        test_from_sec=3.0,
        image_size=320,
        seed=2,
        only_split="test",
    )
    test_tasks = json.loads((tmp_path / "test-01" / "tasks.json").read_text(encoding="utf-8"))
    assert test_only["frames"] == test_only["test_frames"] == 2 and test_only["train_frames"] == 0
    assert {t["data"]["frame_index"] for t in test_tasks} == {
        t["data"]["frame_index"] for t in tasks if t["data"]["split"] == "test"
    }
    assert len(list((tmp_path / "test-01" / "images").iterdir())) == 2
    with pytest.raises(ValueError, match="court calibration"):
        export_batch(
            video=video,
            permission=permission,
            model_manifest=manifest,
            output=tmp_path / "near-01",
            count=8,
            test_from_sec=3.0,
            side="near",
        )
    with pytest.raises(ValueError, match="new batch"):
        export_batch(
            video=video,
            permission=permission,
            model_manifest=manifest,
            output=output,
            count=8,
            test_from_sec=3.0,
        )
