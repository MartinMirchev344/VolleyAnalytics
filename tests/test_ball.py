"""Following the ball in play: settings, still and fixed balls, and the track."""

from dataclasses import asdict
from pathlib import Path

import pytest

from volleyanalytics.ball import (
    BallPoint,
    BallSettings,
    fixed_spots,
    moving_balls,
    track_ball,
)


def _ball(frame, x, y, score=0.8):
    return {"frame_index": frame, "centre": [x, y], "score": score}


def test_the_ball_config_holds_the_defaults_the_action_rules_were_tuned_with():
    assert BallSettings.load(Path("configs/ball.yaml")) == BallSettings()


def test_ball_settings_load_a_partial_config_and_refuse_bad_ones(tmp_path):
    config = tmp_path / "ball.yaml"
    config.write_text("step_px: 90\nfill_frames: 4\n", encoding="utf-8")
    loaded = BallSettings.load(config)
    assert asdict(loaded) == {**asdict(BallSettings()), "step_px": 90, "fill_frames": 4}
    for text, message in [
        ("- 1\n", "mapping"),
        ("stepp_px: 90\n", "Unknown ball settings: stepp_px"),
        ("fill_frames: 2.5\n", "whole number"),
        ("still_px: -1\n", "positive"),
        ("min_confidence: 1.0\n", "below 1"),
        ("near_px: yes\n", "a number"),
    ]:
        config.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            BallSettings.load(config)


def test_only_a_moving_ball_counts():
    flight = [_ball(f, 100 + 20 * f, 300) for f in range(30)]  # crosses the frame
    spare = [_ball(f, 900, 700) for f in range(30)]  # lies still by the bench
    lone = [_ball(12, 50, 50)]  # one stray hit
    faint = [_ball(5, 500, 100, score=0.1)]
    moving = moving_balls(flight + spare + lone + faint, 30, BallSettings(min_confidence=0.3))
    assert all(points == [(100 + 20 * f, 300)] for f, points in moving.items())
    assert sorted(moving) == list(range(30))
    # Checked for stillness 2 s apart, a ball that lies still for only 1 s passes.
    brief = BallSettings(min_confidence=0.3, still_sec=2.0)
    assert 900 in {x for points in moving_balls(spare, 30, brief).values() for x, _ in points}


def test_a_fixed_spot_drops_a_crest_that_slips_past_the_stillness_check():
    # A crest the detector fires on in two short bursts over a long recording.
    crest = [_ball(f, 540 + (f % 3), 203) for f in [*range(0, 1500), *range(3000, 3500)]]
    crest += [_ball(f, 540, 204) for f in (4002, 4003)]  # too short to look still
    flight = [_ball(f, 100 + 20 * (f - 4000), 300) for f in range(4000, 4030)]
    held = [_ball(f, 900, 700) for f in range(5000, 5100)]  # a minute is far longer
    balls = crest + flight + held
    settings = BallSettings(min_confidence=0.3)
    assert fixed_spots(balls, 30, settings) == [(541.0, 203.0)]
    assert fixed_spots(balls, 30, BallSettings(min_confidence=0.3, fixed_sec=70)) == []
    leaks = moving_balls(balls, 30, settings)
    assert (540, 204) in leaks[4002]
    moving = moving_balls(balls, 30, settings, fixed_spots(balls, 30, settings))
    assert sorted(moving) == list(range(4000, 4030))
    assert all(len(points) == 1 for points in moving.values())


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
    # A track that lives only 2 frames without a sighting starts again after the gap.
    short = track_ball(moving, BallSettings(fill_frames=2))
    assert 4 not in short and short[6].track == 1
