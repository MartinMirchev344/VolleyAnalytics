"""One rally on video with what the system knows about it, to show the work end to end.

Players are tracked afresh on the rally. The ball path links the saved ball detections,
and each touch the model saw gets the box it was seen in. The touches, the score and
how the point was won come from PostgreSQL; nothing stored is changed. A render keeps
the footage's permission record: it is only for the uses that record allows.
"""

import csv
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from math import hypot, inf, isfinite
from pathlib import Path
from typing import NamedTuple
from uuid import UUID, uuid4

import cv2
import numpy as np
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from volleyanalytics.actions import SKILL_TO_CLASS, fixed_spots, moving_balls
from volleyanalytics.baseline import _tracker_config
from volleyanalytics.calibration import CourtCalibration
from volleyanalytics.models import Touch
from volleyanalytics.provenance import (
    load_json,
    require_model_permission,
    require_video_permission,
)
from volleyanalytics.review import LOSING, SCORING, WON, rallies
from volleyanalytics.video import frames_between, inspect_video

# The ball moves at most STEP_PX per frame: while a track lives, a candidate further from
# its last sighting is another object. A track lives FILL_FRAMES frames without a
# sighting, and its gaps are filled in a straight line.
STEP_PX = 120.0
FILL_FRAMES = 8
TRAIL_SEC = 0.6
# The render runs from LEAD_SEC before the first touch with a time to DECIDED_SEC after the
# touch that decided the point, or TAIL_SEC after the score changed if that is sooner or
# no touch decided it. The point (and the new score) shows DECIDED_SHOW_SEC after that
# touch, or when the board changed. A touch's box shows from BOX_BEFORE_SEC before it to
# BOX_AFTER_SEC after, following the player while a box of the same class overlaps the
# last by BOX_OVERLAP.
LEAD_SEC = 4.0
DECIDED_SEC = 3.0
DECIDED_SHOW_SEC = 0.3
TAIL_SEC = 1.5
MAX_RENDER_SEC = 60.0
BOX_BEFORE_SEC = 0.3
BOX_AFTER_SEC = 0.7
BOX_OVERLAP = 0.3
BALL_MARGIN_SEC = 1.0  # ball detections read around the window, so its edges can link

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, ORANGE = (255, 255, 255), (200, 200, 200), (0, 150, 255)
GREEN, YELLOW, RED = (90, 230, 90), (0, 230, 255), (80, 80, 255)


class BallPoint(NamedTuple):
    x: float
    y: float
    seen: bool  # False where a gap in the track was filled in
    track: int


def track_ball(
    moving: dict[int, list[tuple[float, float]]],
    step: float = STEP_PX,
    fill: int = FILL_FRAMES,
) -> dict[int, BallPoint]:
    """One ball position per frame, from the candidates `moving_balls` keeps.

    Of several candidates the track takes the one nearest where it expects the ball (its
    last velocity carried on). While the track lives, candidates further than `step` px
    per frame from its last sighting are skipped; after `fill` frames without a sighting
    the next candidate starts a new track.
    """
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


def _overlap(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - width * height
    return width * height / union


def touch_boxes(touches: list[dict], saved: list[dict], fps: float) -> dict[int, dict]:
    """The boxes of each touch the model saw, by touch sequence.

    A touch's detection is the one of its class at its frame whose score is the touch's
    confidence (the event's peak). Around it the box follows the same player, and holds
    where the player is not detected. `half` is the side the detections file covers.
    """
    indexes = []
    for file in saved:
        index: dict[int, list[dict]] = {}
        for clip in file["clips"]:
            for detection in clip["detections"]:
                index.setdefault(detection["frame_index"], []).append(detection)
        indexes.append(index)
    found = {}
    for touch in touches:
        if touch["confidence"] is None or touch["video_sec"] is None:
            continue
        kind, peak = SKILL_TO_CLASS[touch["skill"]], round(touch["video_sec"] * fps)
        matches = [
            (abs(d["score"] - touch["confidence"]), number, d["bbox"])
            for number, index in enumerate(indexes)
            for d in index.get(peak, ())
            if d["class"] == kind and abs(d["score"] - touch["confidence"]) < 1e-3
        ]
        if not matches:
            continue
        _, number, peak_box = min(matches)
        boxes = {peak: peak_box}
        for direction, span in ((-1, BOX_BEFORE_SEC), (1, BOX_AFTER_SEC)):
            box = peak_box
            for offset in range(1, round(span * fps) + 1):
                frame = peak + direction * offset
                same = [d["bbox"] for d in indexes[number].get(frame, ()) if d["class"] == kind]
                best = max(same, key=lambda b: _overlap(b, box), default=None)
                if best is not None and _overlap(best, box) >= BOX_OVERLAP:
                    box = best
                boxes[frame] = box
        found[touch["sequence"]] = {"half": saved[number].get("side"), "boxes": boxes}
    return found


def labelled_near(
    window: tuple[float, float], exports: list[Path], recording_id: str
) -> list[dict]:
    """How close the window comes to the moments in each Label Studio export.

    A task covers its clip (start to end frame) or its frame's time; tasks naming another
    recording are left out. `nearest_sec` is 0 when a moment lies inside the window.
    """
    found = []
    for export in exports:
        tasks = json.loads(export.read_text(encoding="utf-8"))
        if not isinstance(tasks, list):
            raise ValueError(f"{export} is not a Label Studio export (a list of tasks).")
        spans = []
        for task in tasks:
            data = task.get("data", {})
            if data.get("recording_id", recording_id) != recording_id:
                continue
            if {"start_frame", "end_frame", "fps"} <= data.keys():
                spans.append((data["start_frame"] / data["fps"], data["end_frame"] / data["fps"]))
            elif "timestamp_sec" in data:
                spans.append((data["timestamp_sec"], data["timestamp_sec"]))
            else:
                raise ValueError(f"A task in {export} has neither a clip nor a frame time.")
        gaps = [max(first - window[1], window[0] - last, 0.0) for first, last in spans]
        found.append(
            {
                "export": str(export),
                "moments": len(spans),
                "inside_window": sum(gap == 0 for gap in gaps),
                "nearest_sec": round(min(gaps), 1) if gaps else None,
            }
        )
    return found


def rally_context(session: Session, match_id: UUID, set_number: int, rally_number: int) -> dict:
    """The rally as the review page lists it, its stored touches, the score before it, and
    how the followed team won its earlier points in the set (reviewed ones only)."""
    listed = rallies(session, match_id)
    in_set = [r for r in listed["rallies"] if r["set"] == set_number]
    rally = next((r for r in in_set if r["number"] == rally_number), None)
    if rally is None:
        raise ValueError(f"Set {set_number} has no rally {rally_number}.")
    if rally["winning_side"] is None or rally["end_sec"] is None:
        raise ValueError("The rally has no winner or no end time to show.")
    before = dict(rally["score"])
    before[rally["winning_side"]] -= 1
    followed = listed["followed_side"]
    earlier = [r for r in in_set if r["number"] < rally_number and r["winning_side"] == followed]
    won = Counter(r["call"] for r in earlier if r["reviewed"])
    touches = session.scalars(
        select(Touch)
        .where(Touch.rally_id == UUID(rally["id"]), Touch.review_status != "rejected")
        .order_by(Touch.sequence)
    )
    return {
        "match_id": str(match_id),
        "teams": listed["teams"],
        "followed_side": followed,
        "rally": rally,
        "score_before": before,
        "won_before": {call: won[call] for call in WON},
        "unreviewed_won_before": sum(not r["reviewed"] for r in earlier),
        "touches": [
            {
                "sequence": t.sequence,
                "side": t.side,
                "skill": t.skill,
                "grade": t.grade,
                "video_sec": t.video_sec,
                "source": t.source,
                "confidence": t.confidence,
                "reviewed": t.review_status in ("confirmed", "corrected"),
            }
            for t in touches
        ],
    }


def _text(canvas, text: str, x: float, y: float, scale: float, color, thickness: int = 1):
    """Text with a dark outline, readable on any background (OpenCV fonts are ASCII)."""
    at = (round(x), round(y))
    cv2.putText(canvas, text, at, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, at, FONT, scale, color, thickness, cv2.LINE_AA)


def _shade(canvas, x1: float, y1: float, x2: float, y2: float, keep: float = 0.4) -> None:
    region = canvas[max(0, round(y1)) : round(y2), max(0, round(x1)) : round(x2)]
    region[:] = (region * keep).astype(np.uint8)


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _draw(canvas: np.ndarray, frame: int, players: list[dict], scene: dict) -> None:
    height, width = canvas.shape[:2]
    s = height / 720
    fps, followed, other = scene["fps"], scene["followed"], scene["other"]
    for player in players:
        status = player["court_filter_status"]
        if status == "excluded":
            continue
        ours = scene["followed_half"] is not None and player["half"] == scene["followed_half"]
        color = ORANGE if ours and status == "eligible" else GREY
        x1, y1, x2, y2 = (round(v) for v in player["bbox"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if color == ORANGE else 1)
        if player["track_id"] is not None and status == "eligible":
            _text(canvas, f"ID {player['track_id']}", x1, y1 - 4 * s, 0.4 * s, color)
    for touch in scene["touches"]:
        box = scene["boxes"].get(touch["sequence"], {}).get("boxes", {}).get(frame)
        if box is None:
            continue
        x1, y1, x2, y2 = (round(v) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN, max(2, round(3 * s)))
        label = f"{touch['skill']}: {touch['grade'].replace('_', ' ')}"
        _text(canvas, label, x1, y1 - 20 * s, 0.6 * s, GREEN, max(1, round(2 * s)))

    trail = round(TRAIL_SEC * fps)
    recent = [(f, scene["ball"][f]) for f in range(frame - trail, frame + 1) if f in scene["ball"]]
    if recent:
        track = recent[-1][1].track
        points = [(f, p) for f, p in recent if p.track == track]
        for (f0, p0), (_, p1) in zip(points, points[1:], strict=False):
            thickness = max(1, round(4 * s * (1 - (frame - f0) / (trail + 1))))
            cv2.line(
                canvas, (round(p0.x), round(p0.y)), (round(p1.x), round(p1.y)), YELLOW, thickness
            )
    if frame in scene["ball"]:
        point = scene["ball"][frame]
        centre, radius = (round(point.x), round(point.y)), max(3, round(8 * s))
        cv2.circle(canvas, centre, radius + 2, (0, 0, 0), 2)
        cv2.circle(canvas, centre, radius, YELLOW, -1 if point.seen else 2)

    changed = frame >= scene["decide_frame"]
    score = scene["after"] if changed else scene["before"]
    home, away = scene["teams"]["home"], scene["teams"]["away"]
    _shade(canvas, 0, 0, width, 40 * s)
    rally = scene["rally"]
    header = f"Set {rally['set']}  Rally {rally['number']}    {home} {score['home']} : "
    _text(canvas, header + f"{score['away']} {away}", 12 * s, 27 * s, 0.75 * s, WHITE, 2)
    private = f"Private: {scene['split']} footage, not for sharing"
    (size, _), _ = cv2.getTextSize(private, FONT, 0.55 * s, 1)
    _text(canvas, private, width - size - 12 * s, 26 * s, 0.55 * s, RED)

    won, extra = Counter(scene["won_before"]), scene["unreviewed_won_before"]
    if changed and rally["winning_side"] == scene["followed_side"]:
        if rally["reviewed"]:
            won[rally["call"]] += 1
        else:
            extra += 1
    tally = "  ".join(f"{call.replace('_', ' ')} {won[call]}" for call in WON)
    tally += f"  (+{extra} not reviewed)" if extra else ""
    _shade(canvas, 0, 40 * s, 520 * s, 92 * s)
    _text(canvas, f"{followed}: points in set {rally['set']}", 12 * s, 62 * s, 0.5 * s, WHITE)
    _text(canvas, tally, 12 * s, 84 * s, 0.5 * s, WHITE)

    shown = [t for t in scene["touches"] if t["display_frame"] <= frame]
    if shown:
        top, left = 40 * s, width - 330 * s
        _shade(canvas, left, top, width, top + (34 + 22 * len(shown)) * s)
        _text(canvas, f"{followed} touches", left + 10 * s, top + 22 * s, 0.5 * s, ORANGE)
        for row, touch in enumerate(shown, start=1):
            line = f"{touch['skill']}: {touch['grade'].replace('_', ' ')}"
            line += " (inferred)" if touch["confidence"] is None else ""
            line += " - reviewed" if touch["reviewed"] else ""
            color = GREEN if touch is shown[-1] else WHITE
            _text(canvas, line, left + 10 * s, top + (22 + 22 * row) * s, 0.5 * s, color)

    if frame >= scene["decide_frame"]:
        winner = scene["teams"][rally["winning_side"]]
        call = rally["call"] if rally["reviewed"] else None
        how = f"{followed}: {(call or rally['model_call']).replace('_', ' ')}"
        how += " (reviewed)" if call else " (model, not reviewed)"
        check = f"model called it: {rally['model_call'].replace('_', ' ')}"
        top = height - 150 * s
        _shade(canvas, width / 2 - 330 * s, top, width / 2 + 330 * s, top + 88 * s)
        for row, (line, scale) in enumerate(((f"Point {winner}", 0.9), (how, 0.6), (check, 0.5))):
            (size, _), _ = cv2.getTextSize(line, FONT, scale * s, 2)
            y = top + (30 + 26 * row) * s
            _text(canvas, line, width / 2 - size / 2, y, scale * s, WHITE if row else GREEN, 2)

    _shade(canvas, 0, height - 56 * s, width, height)
    legend = f"orange: {followed}'s half   grey: {other}'s or the court's edge   "
    legend += (
        "green: a touch the model saw   yellow: ball (hollow: gap filled)   red: board changed"
    )
    _text(canvas, legend, 12 * s, height - 38 * s, 0.42 * s, WHITE)
    left, right, y = 12 * s, width - 110 * s, height - 14 * s
    span = scene["end"] - 1 - scene["first"] or 1

    def at(f: int) -> int:
        return round(left + (right - left) * (f - scene["first"]) / span)

    cv2.line(canvas, (round(left), round(y)), (round(right), round(y)), GREY, 1)
    for touch in scene["touches"]:
        if touch["video_sec"] is not None:
            x = at(round(touch["video_sec"] * fps))
            cv2.line(canvas, (x, round(y - 6 * s)), (x, round(y + 6 * s)), ORANGE, 2)
    if scene["change_frame"] < scene["end"]:
        x = at(scene["change_frame"])
        cv2.line(canvas, (x, round(y - 8 * s)), (x, round(y + 8 * s)), RED, 2)
    x = at(frame)
    cv2.line(canvas, (x, round(y - 10 * s)), (x, round(y + 10 * s)), WHITE, 2)
    _text(canvas, _clock(frame / fps), right + 14 * s, y + 5 * s, 0.5 * s, WHITE)


def render_rally(
    *,
    video: Path,
    permission: Path,
    context: dict,
    player_manifest: Path,
    config_path: Path,
    calibration_path: Path,
    balls_path: Path,
    detections_paths: list[Path],
    output: Path,
    ball_min_confidence: float = 0.5,
    start_sec: float | None = None,
    end_sec: float | None = None,
    tuned_on: list[Path] | None = None,
    device: str = "cpu",
) -> dict:
    """Render the rally in `context` (see `rally_context`) to `output`/annotated.mp4.

    Also writes run.json (what went in), ball.csv and players.csv (what was drawn).
    `tuned_on` names the label exports anything was tuned or chosen on; run.json says
    how close the window comes to their moments (`labelled_near`).
    """
    source_record = require_video_permission(video, permission)
    model_record, checkpoint = require_model_permission(player_manifest, "players")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Player configuration must be a YAML mapping.")
    confidence, image_size = float(config["confidence"]), int(config["image_size"])
    if not isfinite(confidence) or not 0 < confidence < 1 or image_size < 32:
        raise ValueError("Confidence must be in (0, 1), and image_size at least 32.")
    tracker, tracker_settings = _tracker_config(config, config_path)
    info = inspect_video(video)
    fps = info.fps
    calibration = CourtCalibration.load(calibration_path)
    if calibration.source_sha256 != info.sha256:
        raise ValueError("Court calibration belongs to a different source video.")
    calibration.polygon_pixels(info.width, info.height)
    balls = load_json(balls_path)
    saved = [load_json(path) for path in detections_paths]
    for path, file in [(balls_path, balls), *zip(detections_paths, saved, strict=True)]:
        if file.get("video_sha256") != info.sha256:
            raise ValueError(f"{path} was made from a different video.")

    rally = context["rally"]
    touches, previous = [], None
    for touch in context["touches"]:  # an untimed touch shows with the one before it
        if touch["video_sec"] is not None:
            previous = round(touch["video_sec"] * info.fps)
        touches.append({**touch, "display_frame": previous})
    timed = [t["video_sec"] for t in touches if t["video_sec"] is not None]
    followed_side = context["followed_side"]
    deciding = [
        t["video_sec"]
        for t in touches
        if t["side"] == followed_side
        and t["video_sec"] is not None
        and t["grade"] in SCORING + LOSING
    ]
    decided_sec = min(deciding[-1] + DECIDED_SHOW_SEC if deciding else inf, rally["end_sec"])
    if start_sec is None:
        first_seen = min(timed) if timed else rally["end_sec"]
        start_sec = max(rally["start_sec"] or 0.0, first_seen - LEAD_SEC, 0.0)
    if end_sec is None:
        last = deciding[-1] + DECIDED_SEC if deciding else inf
        end_sec = min(last, rally["end_sec"] + TAIL_SEC, info.duration_sec)
    if not all(isfinite(t) for t in (start_sec, end_sec)) or not 0 <= start_sec < end_sec:
        raise ValueError("The render window must satisfy 0 <= start < end.")
    if end_sec > info.duration_sec + 1 / fps:
        raise ValueError("The render window ends after the video.")
    if end_sec - start_sec > MAX_RENDER_SEC:
        raise ValueError(f"Render at most {MAX_RENDER_SEC:.0f} s; set --start-sec/--end-sec.")
    first, end = round(start_sec * fps), round(end_sec * fps)
    near_labels = labelled_near((start_sec, end_sec), tuned_on or [], source_record["recording_id"])
    if output.exists():
        raise ValueError("Use a new output directory for each render; earlier ones stay.")

    margin = round(BALL_MARGIN_SEC * fps)
    candidates = [
        ball
        for clip in balls["clips"]
        for ball in clip["balls"]
        if first - margin <= ball["frame_index"] < end + margin
    ]
    every_ball = [ball for clip in balls["clips"] for ball in clip["balls"]]
    spots = fixed_spots(every_ball, ball_min_confidence, fps)
    path = track_ball(moving_balls(candidates, ball_min_confidence, fps, spots))
    boxes = touch_boxes(touches, saved, fps)
    halves = Counter(found["half"] for found in boxes.values() if found["half"])
    for touch in touches:
        if touch["display_frame"] is None:
            touch["display_frame"] = first
    change_frame = round(rally["end_sec"] * fps)
    other_side = "home" if followed_side == "away" else "away"
    scene = {
        "fps": fps,
        "first": first,
        "end": end,
        "teams": context["teams"],
        "followed_side": followed_side,
        "followed": context["teams"][followed_side],
        "other": context["teams"][other_side],
        "followed_half": halves.most_common(1)[0][0] if halves else None,
        "rally": rally,
        "before": context["score_before"],
        "after": rally["score"],
        "won_before": context["won_before"],
        "unreviewed_won_before": context["unreviewed_won_before"],
        "touches": touches,
        "boxes": boxes,
        "ball": path,
        "change_frame": change_frame,
        "decide_frame": round(decided_sec * fps),
        "split": source_record["split"],
    }

    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        raise ValueError("Detector runtime is missing; install requirements-models.txt.") from None
    if device != "cpu" and (not device.isdecimal() or not torch.cuda.is_available()):
        raise ValueError("Specify cpu or an available CUDA device index.")
    model = YOLO(str(checkpoint), task="detect")
    class_map = model_record["class_map"]
    if not set(class_map) <= set(model.names.values()):
        raise ValueError("Manifest source labels do not match checkpoint class names.")
    measure_memory = device != "cpu"
    if measure_memory:
        # The peak-memory counter cannot be reset before CUDA is initialised.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(int(device))
    class_ids = [key for key, name in model.names.items() if name in class_map]

    output.mkdir(parents=True)
    metadata = {
        "run_id": str(uuid4()),
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "recording_id": source_record["recording_id"],
        "split": source_record["split"],
        "allowed_uses": source_record["allowed_uses"],
        "video": asdict(info),
        "window": {
            "start_sec": start_sec,
            "end_sec": end_sec,
            "first_frame": first,
            "end_frame": end,
        },
        "match_id": context["match_id"],
        "rally": rally,
        "score_before": context["score_before"],
        "touches": touches,
        "touch_boxes": {seq: found["half"] for seq, found in boxes.items()},
        "players": {
            "model_id": model_record["model_id"],
            "checkpoint_sha256": model_record["sha256"],
            "class_map": class_map,
            "configuration": config,
            "tracker": tracker,
            "tracker_settings": tracker_settings,
        },
        "ball": {
            "detections": str(balls_path),
            "model_id": balls.get("model_id"),
            "min_confidence": ball_min_confidence,
            "step_px": STEP_PX,
            "fill_frames": FILL_FRAMES,
            "fixed_spots": spots,
            "frames_seen": sum(p.seen and first <= f < end for f, p in path.items()),
            "frames_filled": sum(not p.seen and first <= f < end for f, p in path.items()),
        },
        "actions": [
            {"detections": str(p), "model_id": f.get("model_id"), "side": f.get("side")}
            for p, f in zip(detections_paths, saved, strict=True)
        ],
        "calibration": str(calibration_path),
        "device": device,
        "versions": {name: version(name) for name in ("torch", "ultralytics", "opencv-python")},
        "limitations": [
            "Player track IDs are anonymous and may switch; players are not identified.",
            "Boxes are coloured by court half, not by team or shirt.",
            "The ball path links saved detections; hollow points fill gaps, they were not seen.",
            "Only the followed team's touches are stored; touches the model inferred have no box.",
            "Calls marked reviewed were checked by a person; the rest are the model's.",
        ]
        + (
            [
                "The recording is in the development split: parts of it were labelled to "
                "tune or choose models and rules (see tuned_on for how close they come)."
            ]
            if source_record["split"] == "development"
            else []
        )
        + (
            [
                "A reviewed point may have helped fit the point-call rules; the model's "
                "call on it is then in-sample."
            ]
            if rally["reviewed"]
            else []
        ),
        "tuned_on": near_labels,
    }
    report = output / "run.json"

    def save() -> None:
        report.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    save()
    writer, processed, clock = None, 0, time.perf_counter()
    try:
        writer = cv2.VideoWriter(
            str(output / "annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (info.width, info.height),
        )
        if not writer.isOpened():
            raise ValueError("MP4 writer could not open; check codec support.")
        with (
            (output / "players.csv").open("w", newline="", encoding="utf-8") as player_stream,
            (output / "ball.csv").open("w", newline="", encoding="utf-8") as ball_stream,
        ):
            player_rows = csv.writer(player_stream)
            player_rows.writerow(
                ["frame_index", "track_id", "x1", "y1", "x2", "y2", "confidence", "status", "half"]
            )
            ball_rows = csv.writer(ball_stream)
            ball_rows.writerow(["frame_index", "x", "y", "seen", "track"])
            for frame, image in frames_between(video, first, end):
                result = model.track(
                    source=image,
                    conf=confidence,
                    imgsz=image_size,
                    device=device,
                    verbose=False,
                    classes=class_ids,
                    tracker=tracker,
                    persist=True,
                )[0]
                players = []
                for box in result.boxes:
                    bbox = [float(v) for v in box.xyxy[0].tolist()]
                    player = {
                        "bbox": bbox,
                        "track_id": int(box.id.item()) if box.id is not None else None,
                        "confidence": float(box.conf.item()),
                        "court_filter_status": calibration.classify(bbox, info.width, info.height),
                        "half": calibration.court_side(bbox, info.width, info.height),
                    }
                    players.append(player)
                    player_rows.writerow(
                        [
                            frame,
                            player["track_id"],
                            *(round(v, 1) for v in bbox),
                            round(player["confidence"], 4),
                            player["court_filter_status"],
                            player["half"],
                        ]
                    )
                if frame in path:
                    point = path[frame]
                    ball_rows.writerow(
                        [frame, round(point.x, 1), round(point.y, 1), point.seen, point.track]
                    )
                canvas = image.copy()
                _draw(canvas, frame, players, scene)
                writer.write(canvas)
                processed += 1
        metadata.update(status="complete", frames_processed=processed)
    except Exception as exc:
        metadata.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        if writer is not None:
            writer.release()
        elapsed = time.perf_counter() - clock
        metadata.update(
            ended_at=datetime.now(UTC).isoformat(),
            elapsed_sec=elapsed,
            processing_fps=processed / elapsed if elapsed else None,
            peak_cuda_memory_bytes=(
                torch.cuda.max_memory_allocated(int(device)) if measure_memory else None
            ),
        )
        save()
    return metadata
