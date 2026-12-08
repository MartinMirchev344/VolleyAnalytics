"""Follow the ball in play through saved ball detections.

The ball model also finds spare balls, balls lying on the floor and things that look like
a ball, such as a crest on the wall. `moving_balls` keeps the detections that move like
the ball in play, and `track_ball` links them into one path with short gaps filled in.
The thresholds live in `BallSettings`; configs/ball.yaml holds the values in use.
"""

from dataclasses import dataclass, fields
from math import hypot, isfinite
from pathlib import Path
from typing import NamedTuple

import yaml

# Ball detections are read this far around a window, so its first and last frames can
# pass the stillness check and link to the ball before and after.
BALL_MARGIN_SEC = 1.0


@dataclass(frozen=True)
class BallSettings:
    """How the ball in play is told apart from everything else the ball model finds.

    min_confidence: detections scoring below it are ignored.
    still_px, still_sec: a ball seen again within still_px of the same spot still_sec
        later is lying still (a spare ball, a mark on the floor).
    near_frames, near_px: the ball in play is seen again within near_px in the
        near_frames frames before or after; a lone hit is noise.
    fixed_sec: a spot where a ball is detected for over fixed_sec across the whole
        recording is part of the picture (a crest or logo), not a ball.
    step_px: while a track lives the ball moves at most step_px per frame, so a
        candidate further from the last sighting is another object.
    fill_frames: a track lives this many frames without a sighting; its gaps are
        filled in a straight line.

    The defaults are the values the action rules were tuned with.
    """

    min_confidence: float = 0.5
    still_px: float = 6.0
    still_sec: float = 0.5
    near_frames: int = 3
    near_px: float = 150.0
    fixed_sec: float = 60.0
    step_px: float = 120.0
    fill_frames: int = 8

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"Ball setting {field.name} must be a whole number.")
            if field.type is float and (
                isinstance(value, bool) or not isinstance(value, int | float)
            ):
                raise ValueError(f"Ball setting {field.name} must be a number.")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Ball setting {field.name} must be positive.")
        if self.min_confidence >= 1:
            raise ValueError("Ball setting min_confidence must be below 1.")

    @classmethod
    def load(cls, path: Path) -> "BallSettings":
        """Settings from a YAML mapping; a setting left out keeps its default."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Ball settings must be a YAML mapping.")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown ball settings: {', '.join(sorted(unknown))}.")
        return cls(**data)


class BallPoint(NamedTuple):
    x: float
    y: float
    seen: bool  # False where a gap in the track was filled in
    track: int


def fixed_spots(
    balls: list[dict], fps: float, settings: BallSettings = BallSettings()
) -> list[tuple[float, float]]:
    """Centres of the spots where a ball is detected for over fixed_sec across `balls`.

    Pass every saved detection of a recording. A crest the detector fires on only now
    and then can slip past the stillness check in `moving_balls`, but not past this.
    """
    cell_px = 2 * settings.still_px
    cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for ball in balls:
        if ball["score"] >= settings.min_confidence:
            x, y = ball["centre"]
            cells.setdefault((int(x // cell_px), int(y // cell_px)), []).append((x, y))
    return sorted(
        (
            round(sum(x for x, _ in points) / len(points), 1),
            round(sum(y for _, y in points) / len(points), 1),
        )
        for points in cells.values()
        if len(points) > settings.fixed_sec * fps
    )


def moving_balls(
    balls: list[dict],
    fps: float,
    settings: BallSettings = BallSettings(),
    fixed: list[tuple[float, float]] | tuple = (),
) -> dict[int, list]:
    """Ball centres per frame, keeping only balls that move like the ball in play.

    Balls within still_px of a `fixed` spot (see `fixed_spots`) are dropped first.
    """
    still = settings.still_px
    by_frame: dict[int, list[tuple[float, float]]] = {}
    for ball in balls:
        x, y = ball["centre"]
        if ball["score"] >= settings.min_confidence and not any(
            (x - fx) ** 2 + (y - fy) ** 2 <= still**2 for fx, fy in fixed
        ):
            by_frame.setdefault(ball["frame_index"], []).append((x, y))

    def seen_near(frames, point, radius) -> bool:
        return any(
            (x - point[0]) ** 2 + (y - point[1]) ** 2 <= radius**2
            for frame in frames
            for x, y in by_frame.get(frame, ())
        )

    later = max(1, round(settings.still_sec * fps))
    gaps = range(later - 2, later + 3)
    span = settings.near_frames
    moving: dict[int, list] = {}
    for frame, points in by_frame.items():
        for point in points:
            if seen_near([frame + g for g in gaps] + [frame - g for g in gaps], point, still):
                continue
            nearby = [frame + g for g in range(-span, span + 1) if g]
            if seen_near(nearby, point, settings.near_px):
                moving.setdefault(frame, []).append(point)
    return moving


def track_ball(
    moving: dict[int, list[tuple[float, float]]], settings: BallSettings = BallSettings()
) -> dict[int, BallPoint]:
    """One ball position per frame, from the candidates `moving_balls` keeps.

    Of several candidates the track takes the one nearest where it expects the ball (its
    last velocity carried on). While the track lives, candidates further than step_px
    per frame from its last sighting are skipped; after fill_frames frames without a
    sighting the next candidate starts a new track.
    """
    step, fill = settings.step_px, settings.fill_frames
    path: dict[int, BallPoint] = {}
    track, last, velocity = -1, None, (0.0, 0.0)
    for frame in sorted(moving):
        candidates = moving[frame]
        if not candidates:
            continue
        gap = frame - last[0] if last else 0
        if last and gap <= fill:
            expected = (last[1] + velocity[0] * gap, last[2] + velocity[1] * gap)
            near = [p for p in candidates if hypot(p[0] - last[1], p[1] - last[2]) <= step * gap]
            if not near:
                continue
            x, y = min(near, key=lambda p: hypot(p[0] - expected[0], p[1] - expected[1]))
            for between in range(1, gap):
                share = between / gap
                path[last[0] + between] = BallPoint(
                    last[1] + (x - last[1]) * share, last[2] + (y - last[2]) * share, False, track
                )
            velocity = ((x - last[1]) / gap, (y - last[2]) / gap)
        else:
            track += 1
            origin = last[1:] if last else candidates[0]
            x, y = min(candidates, key=lambda p: hypot(p[0] - origin[0], p[1] - origin[1]))
            velocity = (0.0, 0.0)
        path[frame] = BallPoint(float(x), float(y), True, track)
        last = (frame, x, y)
    return path
