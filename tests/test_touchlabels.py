import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from volleyanalytics.touchlabels import (
    build_dataset,
    frame_boxes,
    frames_label_config,
    held_out_spans,
    in_valid,
    moment_window,
    moments_label_config,
    plan_batch,
    write_batch,
    yolo_line,
)
from volleyanalytics.training import ACTIONS
from volleyanalytics.video import file_sha256

A, B, C = [10.0, 10.0, 50.0, 90.0], [100.0, 20.0, 140.0, 100.0], [200.0, 30.0, 230.0, 90.0]


def _touch(touch_id, skill, video_sec, **extra):
    return {
        "id": touch_id,
        "rally_id": "r1",
        "sequence": 1,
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
        _touch("t8", "set", 2.0, rally_id="r9", rally=9, rally_start_sec=99.0, rally_end_sec=110.0),
        _touch("t9", "reception", 7.0, confidence=None, rejected=True),
    ]
    for number, touch in enumerate(touches, start=1):
        touch["sequence"] = number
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
    # Clips start after the timed dig before them (t2 was rejected, t6's time is a guess).
    assert spans == {
        "t4": (43, 120, "spike"),  # and end 3 s before the scoreboard changed
        "t5": (60, 110, "serve"),
        "t6": (60, 120, "defense"),
    }
    assert "point review" in moments[0]["note"] and "label it spike" in moments[0]["note"]
    assert left_out == {"held_out": 1, "not_a_contact": 1}


def _untimed(skill, start, end, grade="in_play"):
    return _touch("u", skill, None, grade=grade, rally_start_sec=start, rally_end_sec=end)


def test_a_deciding_touch_is_looked_for_before_the_scoreboard_changed():
    kill = _untimed("attack", 100.0, 140.0, grade="kill")
    assert moment_window(kill, None, None) == (128.0, 137.0)
    # After the team's timed set, which came first.
    assert moment_window(kill, (128.0, "set"), None) == (128.3, 136.0)
    # A neighbour that leaves no room is not believed; the rally decides.
    assert moment_window(kill, (110.0, "dig"), None) == (128.0, 137.0)


def test_a_serve_is_looked_for_before_the_teams_next_touch_or_the_rallys_end():
    serve = _untimed("serve", 200.0, 240.0)
    # The other team plays first, so the next touch can be long after.
    assert moment_window(serve, None, (222.0, "dig")) == (206.0, 221.7)
    # A long rally with nothing timed: the last 25 s before the end's margin.
    assert moment_window(_untimed("serve", 300.0, 345.0), None, None) == (316.0, 341.0)


def test_a_reception_is_looked_for_just_before_the_set_or_early_in_the_rally():
    reception = _untimed("reception", 400.0, 430.0)
    assert moment_window(reception, None, (412.0, "set")) == (409.0, 411.7)
    assert moment_window(_untimed("reception", 500.0, 540.0), None, None) == (506.0, 531.0)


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


def test_yolo_lines_come_from_percent_boxes_clipped_to_the_image():
    assert yolo_line("spike", 10, 20, 30, 40) == "4 0.250000 0.400000 0.300000 0.400000"
    assert yolo_line("block", -5, 0, 10, 10) == "0 0.025000 0.050000 0.050000 0.100000"
    with pytest.raises(ValueError, match="Unknown action"):
        yolo_line("dig", 1, 1, 1, 1)
    with pytest.raises(ValueError, match="no area"):
        yolo_line("set", 100, 1, 5, 5)


def _labelled_batch(tmp_path, video):
    batch = tmp_path / "touches-01"
    (batch / "frames" / "images").mkdir(parents=True)
    (batch / "moments").mkdir()
    (batch / "batch.json").write_text(json.dumps({"video_sha256": file_sha256(video)}))
    capture = cv2.VideoCapture(str(video))
    for index in range(8):
        ok, image = capture.read()
        if index in (5, 7):
            cv2.imwrite(str(batch / "frames" / "images" / f"match_f{index:07d}.jpg"), image)
    capture.release()

    def task(data, result=None, cancelled=False):
        annotations = [] if result is None else [{"was_cancelled": cancelled, "result": result}]
        return {"id": 1, "data": data, "annotations": annotations}

    box = {"x": 10, "y": 20, "width": 30, "height": 40}
    frames = [
        task(
            {
                "image": "/data/local-files/?d=touches-01/frames/images/match_f0000005.jpg",
                "frame_index": 5,
                "set": 1,
                "rally": 1,
            },
            [{"type": "rectanglelabels", "value": {**box, "rectanglelabels": ["set"]}}],
        ),
        task({"image": "x/match_f0000007.jpg", "frame_index": 7, "set": 1, "rally": 2}, []),
        task({"image": "x/match_f0000009.jpg", "frame_index": 9, "set": 1, "rally": 3}),
    ]
    sequence = [{"frame": 3, "enabled": True, **box, "time": 0.2}]
    moments = [
        task(
            {"start_frame": 10, "set": 1, "rally": 3},
            [
                {
                    "id": "a",
                    "type": "videorectangle",
                    "value": {"sequence": sequence, "labels": ["spike"]},
                },
                {"id": "b", "type": "videorectangle", "value": {"sequence": sequence}},
                {"id": "b", "type": "labels", "value": {"labels": ["block"]}},
            ],
        ),
        task({"start_frame": 20, "set": 1, "rally": 4}, []),  # the touch was not found
    ]
    (batch / "frames" / "export.json").write_text(json.dumps(frames))
    (batch / "moments" / "export.json").write_text(json.dumps(moments))
    return batch


def _base(tmp_path):
    base = tmp_path / "public"
    for folder in ("images", "labels"):
        (base / "train" / folder).mkdir(parents=True)
    cv2.imwrite(str(base / "train" / "images" / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    (base / "train" / "labels" / "a.txt").write_text("4 0.5 0.5 0.1 0.2\n")
    (base / "data.yaml").write_text(
        "names: [block, defense, serve, set, spike]\nroboflow:\n  license: CC BY 4.0\n"
    )
    return base


def test_dataset_from_a_labelled_batch_splits_by_rally_and_adds_public_images(
    tmp_path, permitted_video
):
    video, permission = permitted_video
    batch = _labelled_batch(tmp_path, video)
    output = tmp_path / "dataset"
    share = 0.5
    summary = build_dataset(
        batch=batch,
        video=video,
        permission=permission,
        output=output,
        base=_base(tmp_path),
        repeat=2,
        valid_share=share,
    )
    assert summary["from_frames_project"] == 2 and summary["from_moments_project"] == 1
    assert summary["unlabelled_tasks"] == {"frames": 1, "moments": 1}
    assert summary["boxes"] == {"block": 1, "defense": 0, "serve": 0, "set": 1, "spike": 1}
    assert (
        summary["license"]
        == "private match footage (development and evaluation only), and CC BY 4.0"
    )

    def stems(split):
        return sorted(p.stem for p in (output / split / "labels").iterdir())

    expected = {"train": [], "valid": []}
    for frame, rally in ((5, 1), (7, 2), (12, 3)):
        valid = in_valid(1, rally, share)
        copies = 1 if valid else 2
        expected["valid" if valid else "train"] += [
            f"match_f{frame:07d}_{n}" for n in range(copies)
        ]
    assert stems("valid") == sorted(expected["valid"])
    assert stems("train") == sorted([*expected["train"], "public_a"])

    split = "valid" if in_valid(1, 3, share) else "train"
    lines = (output / split / "labels" / "match_f0000012_0.txt").read_text().split()
    assert lines[0] == "4" and lines[5] == "0"  # the attack and the block on that frame
    moment = cv2.imread(str(output / split / "images" / "match_f0000012_0.jpg"))
    assert abs(float(moment.mean()) - 12 * 6) < 4  # match frame start_frame + 3 - 1
    split = "valid" if in_valid(1, 2, share) else "train"
    assert (output / split / "labels" / "match_f0000007_0.txt").read_text() == ""
    with pytest.raises(ValueError, match="new dataset"):
        build_dataset(batch=batch, video=video, permission=permission, output=output)


def test_rallies_split_the_same_way_every_time():
    picked = [in_valid(1, rally, 0.2) for rally in range(1, 201)]
    assert picked == [in_valid(1, rally, 0.2) for rally in range(1, 201)]
    assert 20 < sum(picked) < 60
