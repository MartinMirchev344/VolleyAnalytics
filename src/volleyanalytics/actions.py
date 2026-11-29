"""Score an action detector against touches a person marked on match clips.

The action models label single frames (serve, set, spike, block, defense). A touch
lasts several frames, so detections of one class on neighbouring frames are grouped
into one event, and events are matched one-to-one with the marked touches: same skill,
and the event overlaps the mark widened by a time tolerance. Marks use the stats
skills; reception, dig and freeball are all "defense" to the models, and attack is
"spike". Running the model is slow and scoring is fast, so detections are saved once
and can be scored again under different clean-up rules.
"""

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from volleyanalytics.calibration import CourtCalibration
from volleyanalytics.labeling import ACTION_LABELS
from volleyanalytics.provenance import require_model_permission, require_video_permission
from volleyanalytics.video import inspect_video, open_video

MODEL_CLASSES = ("serve", "set", "spike", "block", "defense")
SKILL_TO_CLASS = {
    "serve": "serve",
    "reception": "defense",
    "set": "set",
    "attack": "spike",
    "block": "block",
    "dig": "defense",
    "freeball": "defense",
}


@dataclass(frozen=True)
class EventRules:
    """How frame detections become events.

    min_confidence: detections below it are ignored.
    min_frames: events detected on fewer frames are dropped (one-frame flickers).
    max_gap: frames without a detection that may still lie inside one event.
    serve_absorbs_sec: a spike starting this close to a serve is the serve's own
        arm swing, not an attack (0 turns the rule off).
    """

    min_confidence: float = 0.25
    min_frames: int = 1
    max_gap: int = 2
    serve_absorbs_sec: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.min_confidence < 1 or self.min_frames < 1 or self.max_gap < 0:
            raise ValueError("Rules need 0 < min_confidence < 1, min_frames >= 1, max_gap >= 0.")
        if self.serve_absorbs_sec < 0:
            raise ValueError("serve_absorbs_sec must not be negative.")


def load_action_marks(export_path: Path) -> list[dict]:
    """Marked clips from a Label Studio export, with every mark in match frames.

    Label Studio numbers clip frames from 1, so clip frame n is match frame
    start_frame + n - 1. Clips without a finished annotation are left out.
    """
    tasks = json.loads(export_path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError("Expected a Label Studio JSON export (a list of tasks).")
    clips = []
    for task in tasks:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        latest = max(annotations, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0))
        data = task["data"]
        first = int(data["start_frame"])
        marks = []
        for item in latest.get("result", []):
            if item.get("type") != "timelinelabels":
                continue
            (skill,) = item["value"]["timelinelabels"]
            if skill not in ACTION_LABELS:
                raise ValueError(f"Unknown skill {skill!r} in the export.")
            for span in item["value"]["ranges"]:
                start, end = first + int(span["start"]) - 1, first + int(span["end"]) - 1
                if not first <= start <= end < int(data["end_frame"]):
                    raise ValueError(f"Mark {skill} {span} lies outside its clip.")
                marks.append({"skill": skill, "start_frame": start, "end_frame": end})
        clips.append(
            {
                "recording_id": data.get("recording_id"),
                "start_frame": first,
                "end_frame": int(data["end_frame"]),
                "fps": float(data["fps"]),
                "marks": sorted(marks, key=lambda m: m["start_frame"]),
            }
        )
    return sorted(clips, key=lambda c: c["start_frame"])


def group_events(detections: list[dict], rules: EventRules, fps: float) -> list[dict]:
    """Join same-class detections on nearby frames into events.

    `detections` are {frame_index, class, score} for one clip, already limited to the
    side being scored. Several boxes of one class in a frame count once (two blockers
    make one block).
    """
    best: dict[tuple[str, int], float] = {}
    for d in detections:
        if d["score"] >= rules.min_confidence:
            key = (d["class"], d["frame_index"])
            best[key] = max(best.get(key, 0.0), d["score"])
    events = []
    for cls in MODEL_CLASSES:
        frames = sorted((f, s) for (c, f), s in best.items() if c == cls)
        run: list[tuple[int, float]] = []
        for frame, score in [*frames, (None, 0.0)]:
            if run and (frame is None or frame - run[-1][0] > rules.max_gap + 1):
                if len(run) >= rules.min_frames:
                    peak = max(run, key=lambda item: item[1])
                    events.append(
                        {
                            "class": cls,
                            "start_frame": run[0][0],
                            "end_frame": run[-1][0],
                            "peak_frame": peak[0],
                            "peak_score": peak[1],
                            "frames": len(run),
                        }
                    )
                run = []
            if frame is not None:
                run.append((frame, score))
    if rules.serve_absorbs_sec:
        window = rules.serve_absorbs_sec * fps
        serves = [e["start_frame"] for e in events if e["class"] == "serve"]
        events = [
            e
            for e in events
            if e["class"] != "spike" or not any(abs(e["start_frame"] - s) <= window for s in serves)
        ]
    return sorted(events, key=lambda e: e["start_frame"])


def match_events(events: list[dict], marks: list[dict], tolerance: int) -> list[tuple]:
    """One-to-one matches (event index, mark index), strongest events first.

    An event matches a mark of the same model class when it overlaps the mark widened
    by `tolerance` frames on each side; the nearest such mark wins.
    """
    taken: set[int] = set()
    pairs = []
    for ei in sorted(range(len(events)), key=lambda i: -events[i]["peak_score"]):
        event = events[ei]
        options = [
            mi
            for mi, mark in enumerate(marks)
            if mi not in taken
            and SKILL_TO_CLASS[mark["skill"]] == event["class"]
            and event["start_frame"] <= mark["end_frame"] + tolerance
            and event["end_frame"] >= mark["start_frame"] - tolerance
        ]
        if options:
            centre = (event["start_frame"] + event["end_frame"]) / 2
            mi = min(
                options,
                key=lambda i: abs((marks[i]["start_frame"] + marks[i]["end_frame"]) / 2 - centre),
            )
            taken.add(mi)
            pairs.append((ei, mi))
    return pairs


def _clock(frame: int, fps: float) -> str:
    seconds = frame / fps
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _rates(found: int, events: int, marks: int) -> dict:
    return {
        "marks": marks,
        "events": events,
        "matched": found,
        "precision": found / events if events else None,
        "recall": found / marks if marks else None,
    }


def score_actions(clips: list[dict], rules: EventRules, tolerance_sec: float) -> dict:
    """Score saved detections (clips from `detect_actions`) against their marks."""
    if tolerance_sec < 0:
        raise ValueError("tolerance_sec must not be negative.")
    matched_classes, event_classes, mark_classes = [], [], []
    by_skill: dict[str, list[int]] = {s: [0, 0] for s in ACTION_LABELS}
    misses, false_events, confusions = [], [], {}
    for clip in clips:
        fps = clip["fps"]
        events = group_events(clip["detections"], rules, fps)
        marks = clip["marks"]
        pairs = match_events(events, marks, round(tolerance_sec * fps))
        hit_events = {e for e, _ in pairs}
        hit_marks = {m for _, m in pairs}
        event_classes += [e["class"] for e in events]
        mark_classes += [SKILL_TO_CLASS[m["skill"]] for m in marks]
        matched_classes += [events[e]["class"] for e, _ in pairs]
        widen = round(tolerance_sec * fps)
        for mi, mark in enumerate(marks):
            by_skill[mark["skill"]][0] += 1
            if mi in hit_marks:
                by_skill[mark["skill"]][1] += 1
                continue
            nearby = [
                e["class"]
                for ei, e in enumerate(events)
                if ei not in hit_events
                and e["start_frame"] <= mark["end_frame"] + widen
                and e["end_frame"] >= mark["start_frame"] - widen
            ]
            if nearby:
                key = f"{mark['skill']} seen as {nearby[0]}"
                confusions[key] = confusions.get(key, 0) + 1
            misses.append(
                {
                    "skill": mark["skill"],
                    "start_frame": mark["start_frame"],
                    "time": _clock(mark["start_frame"], fps),
                    "other_events_nearby": nearby,
                }
            )
        for ei, event in enumerate(events):
            if ei not in hit_events:
                false_events.append({**event, "time": _clock(event["start_frame"], fps)})
    by_class = {
        cls: _rates(matched_classes.count(cls), event_classes.count(cls), mark_classes.count(cls))
        for cls in MODEL_CLASSES
    }
    return {
        "rules": asdict(rules),
        "tolerance_sec": tolerance_sec,
        "overall": _rates(len(matched_classes), len(event_classes), len(mark_classes)),
        "by_class": by_class,
        "recall_by_skill": {
            skill: {"marks": n, "found": found, "recall": found / n if n else None}
            for skill, (n, found) in by_skill.items()
        },
        "confusions": dict(sorted(confusions.items(), key=lambda kv: -kv[1])),
        "misses": misses,
        "false_events": false_events,
    }


def _calibration_for(clip: dict, calibrations: list[tuple[Path, float, float]], fps: float):
    start, end = clip["start_frame"] / fps, clip["end_frame"] / fps
    covering = [path for path, first, last in calibrations if first <= start and end <= last]
    if not covering:
        raise ValueError(
            f"No court calibration covers the clip at {_clock(clip['start_frame'], fps)}."
        )
    if len(covering) > 1:
        raise ValueError(
            f"Several calibrations cover the clip at {_clock(clip['start_frame'], fps)}."
        )
    return covering[0]


def detect_actions(
    *,
    clips: list[dict],
    video: Path,
    permission: Path,
    model_manifest: Path,
    calibrations: list[tuple[Path, float, float]],
    side: str = "near",
    net_tolerance_m: float = 0.5,
    image_size: int = 640,
    min_confidence: float = 0.1,
    device: str = "cpu",
) -> dict:
    """Run an action model on every frame of the marked clips.

    Each detection keeps its court side; only those on `side` are scored. Frames are
    decoded in order from the start of the video, so indices match the marks exactly.
    """
    if side not in ("near", "far"):
        raise ValueError("side must be near or far.")
    source = require_video_permission(video, permission)
    model_record, checkpoint = require_model_permission(model_manifest, "actions")
    info = inspect_video(video)
    if any(c["recording_id"] not in (None, source["recording_id"]) for c in clips):
        raise ValueError("The marked clips come from a different recording.")
    loaded = {}
    for clip in clips:
        path = _calibration_for(clip, calibrations, info.fps)
        calibration = loaded.setdefault(path, CourtCalibration.load(path))
        if calibration.source_sha256 != info.sha256:
            raise ValueError(f"Court calibration {path} belongs to a different video.")
        clip["calibration"] = str(path)

    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ValueError("Detector runtime is missing; install requirements-models.txt.") from None
    model = YOLO(str(checkpoint), task="detect")
    class_map = model_record["class_map"]
    class_ids = [key for key, name in model.names.items() if name in class_map]
    spans = sorted(clips, key=lambda c: c["start_frame"])
    for clip in spans:
        clip["detections"], clip["other_side_detections"] = [], 0
    capture = open_video(video)
    try:
        for index in range(spans[-1]["end_frame"]):
            if not capture.grab():
                raise ValueError(f"Video ended early at frame {index}.")
            clip = next((c for c in spans if c["start_frame"] <= index < c["end_frame"]), None)
            if clip is None:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {index}.")
            calibration = loaded[Path(clip["calibration"])]
            result = model.predict(
                image,
                conf=min_confidence,
                imgsz=image_size,
                device=device,
                classes=class_ids,
                verbose=False,
            )[0]
            for box in result.boxes:
                bbox = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                if calibration.court_side(bbox, info.width, info.height, net_tolerance_m) != side:
                    clip["other_side_detections"] += 1
                    continue
                clip["detections"].append(
                    {
                        "frame_index": index,
                        "class": class_map[model.names[int(box.cls.item())]],
                        "score": round(float(box.conf.item()), 4),
                        "bbox": bbox,
                    }
                )
    finally:
        capture.release()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "recording_id": source["recording_id"],
        "video_sha256": info.sha256,
        "model_id": model_record["model_id"],
        "checkpoint_sha256": model_record["sha256"],
        "image_size": image_size,
        "min_confidence": min_confidence,
        "side": side,
        "net_tolerance_m": net_tolerance_m,
        "clips": spans,
    }


def evaluate_actions(
    *,
    output: Path,
    rules: EventRules,
    tolerance_sec: float = 0.5,
    labels: Path | None = None,
    detections: Path | None = None,
    **detect_options,
) -> dict:
    """Score an action model on marked clips; writes `output` (a new JSON report).

    Give `labels` (a Label Studio export) to run the model, which also writes the
    detections beside the report, or `detections` (a saved file) to score it again.
    """
    if (labels is None) == (detections is None):
        raise ValueError("Give either the marked clips (labels) or saved detections.")
    if output.exists():
        raise ValueError("Use a new report path; earlier reports stay unchanged.")
    if detections is not None:
        run = json.loads(detections.read_text(encoding="utf-8"))
        saved = detections
    else:
        clips = load_action_marks(labels)
        if not clips:
            raise ValueError("No marked clips in the export yet.")
        run = detect_actions(clips=clips, **detect_options)
        run["labels"] = str(labels)
        saved = output.with_name(output.stem + "-detections.json")
        if saved.exists():
            raise ValueError(f"{saved} exists; use a new report name.")
        output.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(run) + "\n", encoding="utf-8")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "detections": str(saved),
        "model_id": run["model_id"],
        "checkpoint_sha256": run["checkpoint_sha256"],
        "side": run["side"],
        "clips": [
            {
                "start_frame": c["start_frame"],
                "end_frame": c["end_frame"],
                "calibration": c["calibration"],
                "marks": len(c["marks"]),
            }
            for c in run["clips"]
        ],
        **score_actions(run["clips"], rules, tolerance_sec),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
