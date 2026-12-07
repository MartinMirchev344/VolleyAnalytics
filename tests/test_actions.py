import json
from pathlib import Path

import pytest

from volleyanalytics.actions import (
    EventRules,
    _calibration_for,
    evaluate_actions,
    fixed_spots,
    group_events,
    load_action_marks,
    moving_balls,
    score_actions,
)


def _mark(skill, start, end):
    return {
        "type": "timelinelabels",
        "value": {"ranges": [{"start": start, "end": end}], "timelinelabels": [skill]},
    }


def _task(start_frame, result=None):
    task = {
        "data": {
            "recording_id": "match",
            "start_frame": start_frame,
            "end_frame": start_frame + 300,
            "fps": 30.0,
        },
        "annotations": [],
    }
    if result is not None:
        task["annotations"].append({"id": 1, "result": result, "was_cancelled": False})
    return task


def _det(frame, cls, score=0.6):
    return {"frame_index": frame, "class": cls, "score": score}


def test_marks_become_match_frames(tmp_path):
    export = tmp_path / "export.json"
    export.write_text(
        json.dumps(
            [
                _task(1000, [_mark("set", 40, 45), _mark("serve", 1, 5)]),
                _task(5000),  # not labelled yet: left out, not "a clip with no touches"
            ]
        )
    )
    (clip,) = load_action_marks(export)
    assert clip["start_frame"] == 1000 and clip["fps"] == 30.0
    # Label Studio frame 1 is the clip's first frame, match frame 1000.
    assert clip["marks"] == [
        {"skill": "serve", "start_frame": 1000, "end_frame": 1004},
        {"skill": "set", "start_frame": 1039, "end_frame": 1044},
    ]
    export.write_text(json.dumps([_task(0, [_mark("pass", 1, 2)])]))
    with pytest.raises(ValueError, match="Unknown skill"):
        load_action_marks(export)
    export.write_text(json.dumps([_task(0, [_mark("set", 299, 305)])]))
    with pytest.raises(ValueError, match="outside its clip"):
        load_action_marks(export)


def test_detections_group_into_events():
    detections = [
        _det(10, "set", 0.5),
        _det(10, "set", 0.9),  # two boxes, one frame: counts once
        _det(11, "set"),
        _det(14, "set"),  # gap of 2 frames stays inside
        _det(40, "set"),  # one-frame flicker
        _det(41, "spike", 0.1),  # below confidence
    ]
    events = group_events(detections, EventRules(max_gap=2), fps=30)
    assert [(e["class"], e["start_frame"], e["end_frame"], e["frames"]) for e in events] == [
        ("set", 10, 14, 3),
        ("set", 40, 40, 1),
    ]
    assert events[0]["peak_frame"] == 10 and events[0]["peak_score"] == 0.9
    events = group_events(detections, EventRules(max_gap=1, min_frames=2), fps=30)
    assert [(e["start_frame"], e["end_frame"]) for e in events] == [(10, 11)]
    # A block is brief: it may count from fewer frames than other actions.
    blocks = [_det(70, "block"), _det(71, "block"), _det(90, "block")]
    rules = EventRules(max_gap=2, min_frames=3, block_min_frames=2)
    assert [e["start_frame"] for e in group_events(detections + blocks, rules, fps=30)] == [10, 70]
    with pytest.raises(ValueError, match="block_min_frames"):
        EventRules(block_min_frames=0)


def test_spike_right_after_a_serve_is_part_of_the_serve():
    detections = [_det(97, "spike"), _det(100, "serve"), _det(115, "spike"), _det(200, "spike")]
    events = group_events(detections, EventRules(serve_absorbs_sec=1.0), fps=30)
    assert [(e["class"], e["start_frame"]) for e in events] == [("serve", 100), ("spike", 200)]
    assert len(group_events(detections, EventRules(), fps=30)) == 4


def test_scoring_counts_matches_misses_and_false_events():
    clip = {
        "fps": 30.0,
        "marks": [
            {"skill": "reception", "start_frame": 100, "end_frame": 104},
            {"skill": "set", "start_frame": 150, "end_frame": 155},
            {"skill": "attack", "start_frame": 190, "end_frame": 196},
            {"skill": "dig", "start_frame": 400, "end_frame": 405},
        ],
        "detections": [
            *[_det(f, "defense") for f in (108, 109, 110)],  # 4 frames late, within 0.5 s
            *[_det(f, "spike") for f in (150, 151)],  # a set seen as a spike
            *[_det(f, "spike") for f in (189, 190, 191)],
            *[_det(f, "serve") for f in (600, 601)],  # nothing marked here
        ],
    }
    report = score_actions([clip], EventRules(), tolerance_sec=0.5)
    assert report["overall"] == {
        "marks": 4,
        "events": 4,
        "matched": 2,
        "precision": 0.5,
        "recall": 0.5,
    }
    assert report["by_class"]["defense"]["recall"] == 0.5  # reception found, dig missed
    assert report["recall_by_skill"]["reception"]["found"] == 1
    assert report["recall_by_skill"]["dig"]["found"] == 0
    assert report["confusions"] == {"set seen as spike": 1}
    assert [m["skill"] for m in report["misses"]] == ["set", "dig"]
    assert report["misses"][1]["time"] == "0:13.3"
    assert {e["start_frame"] for e in report["false_events"]} == {150, 600}
    # With no tolerance the late reception no longer matches.
    strict = score_actions([clip], EventRules(), tolerance_sec=0.0)
    assert strict["recall_by_skill"]["reception"]["found"] == 0


def test_touch_order_scores_by_skill():
    # The opponent (home) serves this rally, so the near team's first defensive touch
    # is a reception and the next a dig; each must match a mark of its own skill.
    clip = {
        "fps": 30.0,
        "marks": [
            {"skill": "reception", "start_frame": 100, "end_frame": 104},
            {"skill": "dig", "start_frame": 400, "end_frame": 405},
        ],
        "detections": [
            *[_det(f, "defense") for f in (100, 101)],
            *[_det(f, "defense") for f in (402, 403)],
        ],
    }
    rallies = [{"start_frame": 0, "end_frame": 900, "set": 1, "server": "home", "winner": "home"}]
    report = score_actions([clip], EventRules(), 0.5, rallies=rallies, near={1: "guest"})
    assert report["recall_by_skill"]["reception"]["found"] == 1
    assert report["recall_by_skill"]["dig"]["found"] == 1
    # Named the other way round (the near team served), neither matches.
    served = [{**rallies[0], "server": "guest"}]
    report = score_actions([clip], EventRules(), 0.5, rallies=served, near={1: "guest"})
    assert report["overall"]["matched"] == 1  # only the dig
    assert report["confusions"] == {"reception seen as dig": 1}


def test_saved_detections_can_be_scored_again(tmp_path):
    saved = tmp_path / "v5-detections.json"
    saved.write_text(
        json.dumps(
            {
                "model_id": "m",
                "checkpoint_sha256": "x",
                "side": "near",
                "clips": [
                    {
                        "start_frame": 0,
                        "end_frame": 300,
                        "fps": 30.0,
                        "calibration": "court.json",
                        "marks": [{"skill": "serve", "start_frame": 10, "end_frame": 12}],
                        "detections": [_det(11, "serve", 0.4)],
                    }
                ],
            }
        )
    )
    loose = evaluate_actions(output=tmp_path / "a.json", rules=EventRules(), detections=saved)
    strict = evaluate_actions(
        output=tmp_path / "b.json", rules=EventRules(min_confidence=0.5), detections=saved
    )
    assert loose["overall"]["recall"] == 1.0 and strict["overall"]["recall"] == 0.0
    assert json.loads((tmp_path / "b.json").read_text())["rules"]["min_confidence"] == 0.5
    with pytest.raises(ValueError, match="new report"):
        evaluate_actions(output=tmp_path / "a.json", rules=EventRules(), detections=saved)
    with pytest.raises(ValueError, match="either"):
        evaluate_actions(output=tmp_path / "c.json", rules=EventRules())


def test_each_clip_needs_exactly_one_calibration():
    clip = {"start_frame": 30 * 60, "end_frame": 30 * 120}  # 1:00-2:00
    one, two = Path("one.json"), Path("two.json")
    assert _calibration_for(clip, [(one, 0, 90), (two, 50, 200)], fps=30) == two
    with pytest.raises(ValueError, match="No court calibration"):
        _calibration_for(clip, [(one, 0, 90)], fps=30)
    with pytest.raises(ValueError, match="Several"):
        _calibration_for(clip, [(one, 0, 200), (two, 60, 120)], fps=30)
    with pytest.raises(ValueError):
        EventRules(min_confidence=0)


def _ball(frame, x, y, score=0.8):
    return {"frame_index": frame, "centre": [x, y], "score": score}


def test_only_a_moving_ball_counts():
    flight = [_ball(f, 100 + 20 * f, 300) for f in range(30)]  # crosses the frame
    spare = [_ball(f, 900, 700) for f in range(30)]  # lies still by the bench
    lone = [_ball(12, 50, 50)]  # one stray hit
    faint = [_ball(5, 500, 100, score=0.1)]
    moving = moving_balls(flight + spare + lone + faint, min_confidence=0.3, fps=30)
    assert all(points == [(100 + 20 * f, 300)] for f, points in moving.items())
    assert sorted(moving) == list(range(30))


def test_a_fixed_spot_drops_a_crest_that_slips_past_the_stillness_check():
    # A crest the detector fires on in two short bursts over a long recording.
    crest = [_ball(f, 540 + (f % 3), 203) for f in [*range(0, 1500), *range(3000, 3500)]]
    crest += [_ball(f, 540, 204) for f in (4002, 4003)]  # too short to look still
    flight = [_ball(f, 100 + 20 * (f - 4000), 300) for f in range(4000, 4030)]
    held = [_ball(f, 900, 700) for f in range(5000, 5100)]  # a minute is far longer
    balls = crest + flight + held
    assert fixed_spots(balls, min_confidence=0.3, fps=30) == [(541.0, 203.0)]
    leaks = moving_balls(balls, min_confidence=0.3, fps=30)
    assert (540, 204) in leaks[4002]
    moving = moving_balls(balls, 0.3, 30, fixed_spots(balls, 0.3, 30))
    assert sorted(moving) == list(range(4000, 4030))
    assert all(len(points) == 1 for points in moving.values())


def test_ball_gate_keeps_actions_the_ball_reaches():
    detections = [
        *[{**_det(f, "set"), "bbox": [400, 200, 460, 360]} for f in (50, 51, 52)],
        *[{**_det(f, "set"), "bbox": [1000, 200, 1060, 360]} for f in (90, 91, 92)],
    ]
    # The ball flies to the first player's hands at frame 52, then away from the second.
    balls = [_ball(f, 430 + 10 * (f - 52), 190 - 5 * abs(f - 52)) for f in range(40, 100)]
    gated = EventRules(ball_margin=0.25, ball_window_sec=0.1)
    events = group_events(detections, gated, fps=30, balls=balls)
    assert [e["start_frame"] for e in events] == [50]
    assert len(group_events(detections, EventRules(), fps=30)) == 2
    with pytest.raises(ValueError, match="ball detections"):
        group_events(detections, gated, fps=30)
