import json
import xml.etree.ElementTree as ET

import cv2
import pytest

from volleyanalytics.touchlabels import (
    frame_boxes,
    frames_label_config,
    held_out_spans,
    moments_label_config,
    plan_batch,
    write_batch,
)
from volleyanalytics.training import ACTIONS

A, B, C = [10.0, 10.0, 50.0, 90.0], [100.0, 20.0, 140.0, 100.0], [200.0, 30.0, 230.0, 90.0]


def _touch(touch_id, skill, video_sec, **extra):
    return {
        "id": touch_id,
        "set": 1,
        "rally": 1,
        "skill": skill,
        "grade": "in_play",
        "model_skill": None,
        "source": "model",
        "confidence": 0.8,
        "video_sec": video_sec,
        "rejected": False,
        "clip": None,
        "rally_start_sec": 0.0,
        "rally_end_sec": 15.0,
        **extra,
    }


def test_frame_boxes_keep_one_box_per_player_and_give_checked_touches_their_class():
    candidates = [
        {"class": "set", "score": 0.8, "bbox": A},
        {"class": "spike", "score": 0.5, "bbox": [11.0, 10.0, 50.0, 90.0]},  # same player
        {"class": "defense", "score": 0.3, "bbox": B},
        {"class": "serve", "score": 0.1, "bbox": C},  # too unsure to pre-fill
    ]
    boxes = frame_boxes(candidates, [(A, "defense")], min_score=0.25)
    assert [(b["bbox"], b["label"], b["score"]) for b in boxes] == [
        (A, "defense", 1.0),
        (B, "defense", 0.3),
    ]
    # A checked touch whose box the model did not pre-fill is added.
    assert frame_boxes([], [(C, "spike")], 0.25) == [{"bbox": C, "label": "spike", "score": 1.0}]


def test_plan_puts_timed_touches_on_frames_and_others_in_clips():
    touches = [
        # The model saw a set; it was the reception.
        _touch("t1", "reception", 2.0, model_skill="set"),
        _touch("t2", "block", 3.0, rejected=True),
        _touch("t3", "dig", 4.0, source="human", confidence=None),  # added on the page
        _touch(
            "t4",
            "attack",
            None,
            source="human",
            confidence=None,
            grade="kill",
            clip={"start": 8.0, "end": 14.5},
        ),  # added in point review
        _touch(
            "t5",
            "serve",
            None,
            source="scoreboard",
            confidence=None,
            clip={"start": 5.0, "end": 15.0},
        ),
        _touch("t6", "reception", 6.0, confidence=None),  # inferred, its time a guess
        _touch("t7", "fault", None, source="human", confidence=None),
        _touch("t8", "set", 2.0, rally=9, rally_start_sec=99.0, rally_end_sec=110.0),
        _touch("t9", "reception", 7.0, confidence=None, rejected=True),
    ]
    listing = {"teams": {"away": "Club"}, "followed_side": "away", "touches": touches}
    boxes = {"t1": {"half": "near", "boxes": {"20": A}}, "t2": {"half": "near", "boxes": {"30": B}}}
    seen = {
        20: [{"class": "set", "score": 0.8, "bbox": A}],
        30: [{"class": "block", "score": 0.6, "bbox": B}],
    }
    frames, moments, left_out = plan_batch(listing, boxes, seen, 10.0, [(990, 1100)])

    assert [f["frame"] for f in frames] == [20, 30, 40]
    assert frames[0]["boxes"] == [{"bbox": A, "label": "defense", "score": 1.0}]
    assert "checked" in frames[0]["note"]
    # A rejected touch's box stays for the person to judge, flagged in the note.
    assert frames[1]["boxes"] == [{"bbox": B, "label": "block", "score": 0.6}]
    assert "rejected" in frames[1]["note"]
    assert frames[2]["boxes"] == [] and "draw it" in frames[2]["note"]

    spans = {m["touch_id"]: (m["start_frame"], m["end_frame"], m["label"]) for m in moments}
    assert spans == {
        "t4": (60, 145, "spike"),  # 2 s more before the rally's end clip
        "t5": (50, 150, "serve"),
        "t6": (35, 75, "defense"),  # around the guess
    }
    assert "point review" in moments[0]["note"] and "label it spike" in moments[0]["note"]
    assert left_out == {"held_out": 1, "not_a_contact": 1}


def test_held_out_spans_come_from_batches_of_the_same_recording(tmp_path):
    batch = tmp_path / "batch.json"
    batch.write_text(
        json.dumps({"recording_id": "match", "clips": [{"start_frame": 5, "end_frame": 9}]})
    )
    assert held_out_spans([batch], "match") == [(5, 9)]
    with pytest.raises(ValueError, match="another recording"):
        held_out_spans([batch], "other")


def test_configs_offer_the_detector_classes():
    for config in (frames_label_config(), moments_label_config(29.97)):
        root = ET.fromstring(config)
        assert [label.get("value") for label in root.iter("Label")] == list(ACTIONS)
    assert ET.fromstring(moments_label_config(29.97)).find("Video").get("frameRate") == "29.97"


def _frames(path):
    clip, brightness = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = clip.read()
        if not ok:
            break
        brightness.append(float(frame.mean()))
    clip.release()
    return brightness


def test_batch_writes_exact_frames_and_overlapping_clips(tmp_path, permitted_video):
    video, permission = permitted_video
    output = tmp_path / "touches-01"
    frames = [
        {
            "frame": 5,
            "set": 1,
            "rally": 1,
            "touch_ids": ["t1"],
            "note": "Set 1, rally 1.",
            "boxes": [{"bbox": [10.0, 10.0, 50.0, 90.0], "label": "set", "score": 1.0}],
        }
    ]
    moments = [
        {
            "touch_id": "t2",
            "set": 1,
            "rally": 1,
            "skill": "attack",
            "label": "spike",
            "start_frame": 10,
            "end_frame": 20,
            "note": "a",
        },
        {
            "touch_id": "t3",
            "set": 1,
            "rally": 2,
            "skill": "serve",
            "label": "serve",
            "start_frame": 15,
            "end_frame": 25,
            "note": "b",
        },
    ]
    summary = write_batch(
        video=video,
        permission=permission,
        output=output,
        frames=frames,
        moments=moments,
        model_version="test",
    )
    assert (summary["frames"], summary["moments"], summary["prefilled_boxes"]) == (1, 2, 1)

    [task] = json.loads((output / "frames" / "tasks.json").read_text(encoding="utf-8"))
    name = task["data"]["image"].split("/")[-1]
    assert task["data"]["image"] == f"/data/local-files/?d=touches-01/frames/images/{name}"
    assert task["data"]["frame_index"] == 5 and task["data"]["timestamp_sec"] == 0.5
    assert abs(float(cv2.imread(str(output / "frames" / "images" / name)).mean()) - 30) < 4
    [box] = task["predictions"][0]["result"]
    assert box["value"]["rectanglelabels"] == ["set"] and box["value"]["x"] == 100 * 10 / 320

    tasks = json.loads((output / "moments" / "tasks.json").read_text(encoding="utf-8"))
    for task, first in zip(tasks, (10, 15), strict=True):
        assert task["data"]["start_frame"] == first
        clip = output / "moments" / "clips" / task["data"]["video"].split("/")[-1]
        brightness = _frames(clip)
        # Every clip frame is the match frame it claims to be (VP8 adds small noise).
        assert len(brightness) == 10
        assert all(abs(b - (first + i) * 6) < 4 for i, b in enumerate(brightness))
    for folder in ("frames", "moments"):
        assert (output / folder / "label-config.xml").is_file()

    with pytest.raises(ValueError, match="new batch"):
        write_batch(
            video=video,
            permission=permission,
            output=output,
            frames=frames,
            moments=[],
            model_version="test",
        )
    with pytest.raises(ValueError, match="Nothing"):
        write_batch(
            video=video,
            permission=permission,
            output=tmp_path / "x",
            frames=[],
            moments=[],
            model_version="test",
        )
    late = [{**frames[0], "frame": 40}]
    with pytest.raises(ValueError, match="outside"):
        write_batch(
            video=video,
            permission=permission,
            output=tmp_path / "y",
            frames=late,
            moments=[],
            model_version="test",
        )
