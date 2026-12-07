"""The rally render: the ball track, the touches' boxes, the stored context, the video."""

import csv
import json

import pytest
from sqlalchemy.orm import Session

from volleyanalytics.review import decide
from volleyanalytics.showcase import (
    BallPoint,
    labelled_near,
    rally_context,
    touch_boxes,
    track_ball,
)


def test_ball_track_fills_short_gaps_and_skips_far_candidates():
    moving = {f: [(100.0 + 10 * f, 200.0)] for f in (0, 1, 2, 3, 6, 8)}
    moving[2].append((600.0, 50.0))  # something else ball-like in the same frame
    moving[7] = [(900.0, 600.0)]  # and alone, far from where the ball is
    moving[30] = [(500.0, 300.0)]  # after a long gap: a new track
    path = track_ball(moving)
    assert path[2] == BallPoint(120.0, 200.0, True, 0)
    for frame, x in ((4, 140.0), (5, 150.0), (7, 170.0)):  # filled in, not seen
        assert path[frame][:2] == pytest.approx((x, 200.0)) and path[frame][2:] == (False, 0)
    assert path[8] == BallPoint(180.0, 200.0, True, 0)
    assert 9 not in path and 29 not in path
    assert path[30] == BallPoint(500.0, 300.0, True, 1)


def test_touch_boxes_follow_the_detection_each_touch_came_from():
    near, other = [100.0, 100.0, 140.0, 200.0], [600.0, 100.0, 640.0, 200.0]
    saved = {
        "side": "near",
        "clips": [
            {
                "detections": [
                    {"frame_index": 30, "class": "spike", "score": 0.7, "bbox": other},
                    {"frame_index": 30, "class": "spike", "score": 0.8812, "bbox": near},
                    {"frame_index": 31, "class": "spike", "score": 0.6, "bbox": other},
                    {
                        "frame_index": 31,
                        "class": "spike",
                        "score": 0.5,
                        "bbox": [104, 98, 144, 198],
                    },
                ]
            }
        ],
    }
    touches = [
        {"sequence": 1, "skill": "attack", "video_sec": 1.0, "confidence": 0.8812},
        {"sequence": 2, "skill": "set", "video_sec": 1.0, "confidence": 0.8812},  # no set box
        {"sequence": 3, "skill": "attack", "video_sec": None, "confidence": None},  # inferred
    ]
    found = touch_boxes(touches, [saved], fps=30.0)
    assert set(found) == {1} and found[1]["half"] == "near"
    boxes = found[1]["boxes"]
    assert boxes[30] == near
    assert boxes[31] == [104, 98, 144, 198]  # the same player, not the box at the other end
    assert boxes[33] == boxes[31]  # not detected: the box holds
    assert min(boxes) == 30 - 9 and max(boxes) == 30 + 21


def test_labelled_near_says_how_close_the_window_comes_to_labelled_moments(tmp_path):
    clips = tmp_path / "clips.json"
    clips.write_text(
        json.dumps(
            [
                {"data": {"recording_id": "match", "start_frame": 0, "end_frame": 150, "fps": 30}},
                {"data": {"recording_id": "other", "timestamp_sec": 12.0}},  # another video
            ]
        )
    )
    frames = tmp_path / "frames.json"
    frames.write_text(
        json.dumps([{"data": {"timestamp_sec": 26.0}}, {"data": {"timestamp_sec": 15}}])
    )
    near = labelled_near((10.0, 20.0), [clips, frames], "match")
    assert near == [
        {"export": str(clips), "moments": 1, "inside_window": 0, "nearest_sec": 5.0},
        {"export": str(frames), "moments": 2, "inside_window": 1, "nearest_sec": 0.0},
    ]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps([{"data": {"image": "a frame with no time"}}]))
    with pytest.raises(ValueError, match="neither a clip nor a frame time"):
        labelled_near((10.0, 20.0), [broken], "match")


@pytest.mark.integration
def test_rally_context_has_the_score_before_and_the_earlier_reviewed_points(database):
    from test_review import _followed_match, _model_rally

    with Session(database) as session, session.begin():
        match = _followed_match(session)
        r1 = _model_rally(session, match, 1, "home", "away", [("attack", "kill", 25)])
        _model_rally(session, match, 2, "away", "home", [("serve", "error", 41)])
        _model_rally(session, match, 3, "home", "away", [("block", "point", 65)])
        _model_rally(session, match, 4, "away", "away", [("serve", "in_play", None)])
        decide(session, match.id, r1.id, "kill")
        context = rally_context(session, match.id, 1, 4)
        assert context["teams"] == {"home": "Home Club", "away": "Away Club"}
        assert context["rally"]["score"] == {"home": 1, "away": 3}
        assert context["score_before"] == {"home": 1, "away": 2}
        assert context["won_before"] == {"ace": 0, "kill": 1, "block": 0, "their_error": 0}
        assert context["unreviewed_won_before"] == 1  # rally 3 has no review yet
        assert [(t["skill"], t["video_sec"], t["source"]) for t in context["touches"]] == [
            ("serve", None, "scoreboard")
        ]
        with pytest.raises(ValueError, match="no rally 9"):
            rally_context(session, match.id, 1, 9)


def test_render_draws_the_rally_and_records_what_went_in(tmp_path):
    pytest.importorskip("ultralytics")
    pytest.importorskip("torch")
    from test_baseline import _write_inputs

    from volleyanalytics.showcase import render_rally
    from volleyanalytics.video import file_sha256

    video, permission, manifest, court, config = _write_inputs(tmp_path)
    sha = file_sha256(video)
    balls = tmp_path / "balls.json"
    moving = [{"frame_index": f, "centre": [100 + 12 * f, 80], "score": 0.9} for f in range(5)]
    balls.write_text(json.dumps({"video_sha256": sha, "clips": [{"balls": moving}]}))
    actions = tmp_path / "actions.json"
    seen = {"frame_index": 2, "class": "spike", "score": 0.9, "bbox": [70, 100, 100, 200]}
    actions.write_text(
        json.dumps({"video_sha256": sha, "side": "near", "clips": [{"detections": [seen]}]})
    )
    rally = {
        "id": "rally",
        "set": 1,
        "number": 1,
        "score": {"home": 0, "away": 1},
        "serving_side": "away",
        "winning_side": "away",
        "start_sec": 0.0,
        "end_sec": 0.3,
        "model_call": "kill",
        "call": "kill",
        "reviewed": True,
    }
    touch = {
        "sequence": 1,
        "side": "away",
        "skill": "attack",
        "grade": "kill",
        "video_sec": 0.2,
        "source": "model",
        "confidence": 0.9,
        "reviewed": True,
    }
    context = {
        "match_id": "match",
        "teams": {"home": "Home Club", "away": "Away Club"},
        "followed_side": "away",
        "rally": rally,
        "score_before": {"home": 0, "away": 0},
        "won_before": {"ace": 0, "kill": 0, "block": 0, "their_error": 0},
        "unreviewed_won_before": 0,
        "touches": [touch],
    }
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([{"data": {"recording_id": "synthetic", "timestamp_sec": 2.5}}]))
    output = tmp_path / "render"
    result = render_rally(
        video=video,
        permission=permission,
        context=context,
        player_manifest=manifest,
        config_path=config,
        calibration_path=court,
        balls_path=balls,
        detections_paths=[actions],
        output=output,
        start_sec=0.0,
        end_sec=0.5,
        tuned_on=[labels],
    )
    assert result["status"] == "complete" and result["frames_processed"] == 5
    assert {p.name for p in output.iterdir()} == {
        "annotated.mp4",
        "ball.csv",
        "players.csv",
        "run.json",
    }
    saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert saved["touch_boxes"] == {"1": "near"}
    assert saved["ball"]["frames_seen"] == 5 and saved["ball"]["fixed_spots"] == []
    assert saved["split"] == "development" and saved["peak_cuda_memory_bytes"] is None
    assert saved["tuned_on"] == [
        {"export": str(labels), "moments": 1, "inside_window": 0, "nearest_sec": 2.0}
    ]
    with (output / "ball.csv").open(encoding="utf-8") as stream:
        assert [row["frame_index"] for row in csv.DictReader(stream)] == list("01234")
    with pytest.raises(ValueError, match="new output"):
        render_rally(
            video=video,
            permission=permission,
            context=context,
            player_manifest=manifest,
            config_path=config,
            calibration_path=court,
            balls_path=balls,
            detections_paths=[actions],
            output=output,
            start_sec=0.0,
            end_sec=0.5,
        )
