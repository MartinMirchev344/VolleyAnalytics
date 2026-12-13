"""Label Studio batches that turn a match's checked touches into action-detector training data.

A detector learns from every box in a training frame, and from every action left without
one, as "nothing happens here". The followed team's checks say nothing about the other
team, so each frame is labelled in full by a person, starting from what is known:

- **Frames:** one image at each touch of the followed team that has a time (the model's,
  kept or rejected, and those added on the jersey page). It is pre-filled with the action
  model's boxes on that frame (a box over another of the same player is dropped); a kept
  touch's own box carries its checked skill. A rejected touch's box stays, flagged in the
  task's note: a block jump that missed the ball is still a block to the eye.
- **Moments:** a short clip for each touch known without a time (a deciding touch point
  review added, a serve taken from the scoreboard) or with an estimated one (a reception
  inferred from the rally's order, with no detection), where the person draws the
  player's box at the moment of the touch. The clip covers where the touch can be: after
  the team's timed touch before it and before the one after it, in the part of the rally
  such a touch comes in (`moment_window`).

Rallies inside held-out evaluation stretches are left out, so those stretches stay held
out. Faults are not ball contacts and get no box.
"""

import hashlib
import json
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path

import cv2
import yaml

from volleyanalytics.actions import SKILL_TO_CLASS
from volleyanalytics.evaluation import iou
from volleyanalytics.labeling import rectangle_result
from volleyanalytics.provenance import load_json, require_video_permission
from volleyanalytics.review import LOSING, SCORING
from volleyanalytics.training import ACTIONS
from volleyanalytics.video import file_sha256, inspect_video, open_video

MIN_SCORE = 0.25  # model boxes below this are not pre-filled
SAME_PLAYER_IOU = 0.6  # a box overlapping a better one this much is the same player
TOUCH_BOX_IOU = 0.5  # a pre-filled box this close to a touch's box is that touch
# Where a touch without a time can be. Measured on the first match: each of its 100 timed
# serves, attacks, receptions, digs, freeballs and blocks, treated as untimed, fell inside.
SAME_SIDE_SEC = 8.0  # the team's next touch, the ball not crossing, came within 7.6 s
OTHER_SIDE_SEC = 16.0  # after its serve, attack or block the other team plays first
SENDS_OVER = ("serve", "attack", "block")
RECEPTION_TO_SET_SEC = 3.0  # a reception came 0.9-1.6 s before the team's set
DECIDING_FROM_END_SEC = 12.0  # a touch that won or lost the point came 4.9-10 s
DECIDING_TO_END_SEC = 3.0  # before the scoreboard changed
SERVE_AFTER_START_SEC = 6.0  # a serve came 7.8-35 s after the score last changed
SERVE_TO_END_SEC = 4.0  # and 5.2 s or more before it changed again
NEIGHBOUR_MARGIN_SEC = 0.3
MAX_MOMENT_SEC = 25.0
COLOURS = {
    "serve": "#f2b632",
    "defense": "#0e7a84",
    "set": "#6a4c93",
    "spike": "#d1495b",
    "block": "#2e86ab",
}
WHAT = (
    "Box every player playing the ball in this frame, both teams: serving, setting, "
    "attacking (hitting it over the net, not a decoy jump), blocking (jumping at the net "
    "against a hit, whether or not the ball meets the hands) or defending (reception, dig, "
    "freeball). Fix or delete the pre-filled boxes; leave the frame empty if nobody is."
)


MOMENT = (
    "Find the moment of the touch below. On that one frame, box every player playing the "
    "ball, both teams, by the frames project's rule (one keyframe per box)."
)


def frames_label_config() -> str:
    labels = "\n".join(
        f'    <Label value="{name}" background="{COLOURS[name]}"/>' for name in ACTIONS
    )
    return f"""<View>
  <Header value="{WHAT}"/>
  <Text name="note" value="$note"/>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
{labels}
  </RectangleLabels>
</View>
"""


def moments_label_config(fps: float) -> str:
    labels = "\n".join(
        f'    <Label value="{name}" background="{COLOURS[name]}"/>' for name in ACTIONS
    )
    return f"""<View>
  <Header value="{MOMENT}"/>
  <Text name="note" value="$note"/>
  <Labels name="label" toName="video">
{labels}
  </Labels>
  <Video name="video" value="$video" frameRate="{fps:g}" timelineHeight="80"/>
  <VideoRectangle name="box" toName="video"/>
</View>
"""


def held_out_spans(batches: list[Path], recording_id: str) -> list[tuple[int, int]]:
    """Frame spans of held-out evaluation batches (label-actions-export batch.json files)."""
    spans = []
    for path in batches:
        batch = load_json(path)
        if batch.get("recording_id") != recording_id:
            raise ValueError(f"{path} belongs to another recording.")
        spans += [(clip["start_frame"], clip["end_frame"]) for clip in batch["clips"]]
    return sorted(spans)


def detections_by_frame(saved: list[dict]) -> dict[int, list[dict]]:
    seen: dict[int, list[dict]] = {}
    for file in saved:
        for clip in file["clips"]:
            for detection in clip["detections"]:
                seen.setdefault(detection["frame_index"], []).append(detection)
    return seen


def frame_boxes(candidates: list[dict], kept: list[tuple[list[float], str]], min_score: float):
    """The pre-filled boxes of one frame: the model's, one per player, with kept touches'
    boxes carrying their checked class (added when the model's box there was dropped)."""
    boxes = []
    for detection in sorted(candidates, key=lambda d: -d["score"]):
        if detection["score"] < min_score or detection["class"] not in ACTIONS:
            continue
        if all(iou(detection["bbox"], b["bbox"]) < SAME_PLAYER_IOU for b in boxes):
            boxes.append(
                {
                    "bbox": detection["bbox"],
                    "label": detection["class"],
                    "score": detection["score"],
                }
            )
    for bbox, label in kept:
        closest = max(boxes, key=lambda b: iou(bbox, b["bbox"]), default=None)
        if closest is not None and iou(bbox, closest["bbox"]) >= TOUCH_BOX_IOU:
            closest.update(label=label, score=1.0)
        else:
            boxes.append({"bbox": bbox, "label": label, "score": 1.0})
    return boxes


def _in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < b and a < end for a, b in spans)


def moment_window(
    touch: dict, before: tuple[float, str] | None, after: tuple[float, str] | None
) -> tuple[float, float]:
    """Seconds where a touch without a time can be: `(start, end)`.

    `before` and `after` are the team's nearest timed touches in the rally, as
    `(video_sec, skill)`. Where they leave less than a second, the rally alone decides.
    """
    start, end, skill = touch["rally_start_sec"] or 0.0, touch["rally_end_sec"], touch["skill"]
    low = start + (SERVE_AFTER_START_SEC if skill in ("serve", "reception") else 0.0)
    high = end if end is not None else low + 2 * MAX_MOMENT_SEC
    if end is not None and touch["grade"] in SCORING + LOSING:
        low, high = max(low, end - DECIDING_FROM_END_SEC), min(high, end - DECIDING_TO_END_SEC)
    elif end is not None and skill == "serve":
        high = min(high, end - SERVE_TO_END_SEC)
    rally = (low, high)
    if before is not None:
        reach = OTHER_SIDE_SEC if before[1] in SENDS_OVER else SAME_SIDE_SEC
        low, high = max(low, before[0] + NEIGHBOUR_MARGIN_SEC), min(high, before[0] + reach)
    if after is not None:
        if skill == "reception" and after[1] == "set":
            reach = RECEPTION_TO_SET_SEC
        else:
            reach = OTHER_SIDE_SEC if skill in SENDS_OVER else SAME_SIDE_SEC
        low, high = max(low, after[0] - reach), min(high, after[0] - NEIGHBOUR_MARGIN_SEC)
    if high - low < 1.0:
        low, high = rally
    if high - low > MAX_MOMENT_SEC:
        if skill == "reception" and after is None:  # it follows the serve, early on
            high = low + MAX_MOMENT_SEC
        else:
            low = high - MAX_MOMENT_SEC
    return low, high


def _timed_by_rally(touches: list[dict]) -> dict[str, list[tuple[int, float, str]]]:
    """Each rally's kept touches with a measured time: (sequence, video_sec, skill)."""
    found: dict[str, list[tuple[int, float, str]]] = {}
    for touch in touches:
        inferred = touch["source"] == "model" and touch["confidence"] is None
        if touch["video_sec"] is not None and not touch["rejected"] and not inferred:
            entry = (touch["sequence"], touch["video_sec"], touch["skill"])
            found.setdefault(touch["rally_id"], []).append(entry)
    return found


def plan_batch(
    listing: dict,
    boxes: dict[str, dict],
    seen: dict[int, list[dict]],
    fps: float,
    held_out: list[tuple[int, int]],
    min_score: float = MIN_SCORE,
) -> tuple[list[dict], list[dict], dict]:
    """What to label: frames (with pre-filled boxes), moments (clips), and what was left out.

    `listing` is `jerseys.touches`, `boxes` is `jerseys.player_boxes` (each model touch's
    box by frame), `seen` the saved model detections by frame.
    """
    team = listing["teams"][listing["followed_side"]]
    timed = _timed_by_rally(listing["touches"])
    at: dict[int, list[dict]] = {}
    moments = []
    left_out = {"held_out": 0, "not_a_contact": 0}
    for touch in listing["touches"]:
        label = SKILL_TO_CLASS.get(touch["skill"])
        if label is None:
            left_out["not_a_contact"] += 1
            continue
        start = round((touch["rally_start_sec"] or 0.0) * fps)
        end = round(touch["rally_end_sec"] * fps) if touch["rally_end_sec"] else start + 1
        if _in_spans(start, end + 1, held_out):
            left_out["held_out"] += 1
            continue
        where = f"Set {touch['set']}, rally {touch['rally']}"
        inferred = touch["source"] == "model" and touch["confidence"] is None
        if touch["video_sec"] is not None and not inferred:
            at.setdefault(round(touch["video_sec"] * fps), []).append({**touch, "where": where})
        elif not touch["rejected"]:
            if inferred and touch["video_sec"] is not None:
                source = "from the rally's order (its time is a guess)"
            elif touch["source"] == "scoreboard":
                source = "from the scoreboard"
            else:
                source = "in point review"
            others = timed.get(touch["rally_id"], [])
            sequence = touch["sequence"]
            before = max(((s, k) for q, s, k in others if q < sequence), default=None)
            after = min(((s, k) for q, s, k in others if q > sequence), default=None)
            low, high = moment_window(touch, before, after)
            clip = {"start": low, "end": high}
            first = max(round(clip["start"] * fps), 0)
            moments.append(
                {
                    "touch_id": touch["id"],
                    "set": touch["set"],
                    "rally": touch["rally"],
                    "skill": touch["skill"],
                    "label": label,
                    "start_frame": first,
                    "end_frame": max(round(clip["end"] * fps), first + 1),
                    "note": (
                        f"{where}: {team}'s {touch['skill']} ({touch['grade']}), "
                        f"added {source}; label it {label}."
                    ),
                }
            )
    frames = []
    for frame, here in sorted(at.items()):
        kept, notes = [], []
        for touch in here:
            box = boxes.get(touch["id"], {}).get("boxes", {}).get(str(frame))
            skill, label = touch["skill"], SKILL_TO_CLASS[touch["skill"]]
            if touch["rejected"]:
                notes.append(
                    f"{team}: the model's {touch['model_skill'] or skill} here was rejected "
                    "on the jersey page (no touch of theirs); keep its box only if the "
                    "player is playing the ball."
                )
            elif box is None:
                notes.append(f"{team}: {skill} ({label}) with no box yet: draw it.")
            else:
                kept.append((box, label))
                notes.append(f"{team}: {skill} ({label}), checked.")
        frames.append(
            {
                "frame": frame,
                "set": here[0]["set"],
                "rally": here[0]["rally"],
                "touch_ids": [t["id"] for t in here],
                "note": f"{here[0]['where']}. " + " ".join(notes),
                "boxes": frame_boxes(seen.get(frame, []), kept, min_score),
            }
        )
    return frames, moments, left_out


def write_batch(
    *,
    video: Path,
    permission: Path,
    output: Path,
    frames: list[dict],
    moments: list[dict],
    model_version: str,
) -> dict:
    """Write the frames' images and the moments' WebM clips with their Label Studio tasks."""
    source = require_video_permission(video, permission)
    if output.exists():
        raise ValueError("Use a new batch directory; earlier batches stay unchanged.")
    if not frames and not moments:
        raise ValueError("Nothing to label.")
    info = inspect_video(video)
    wanted = {f["frame"] for f in frames}
    last = max([*wanted, *(m["end_frame"] - 1 for m in moments)])
    if last >= info.frame_count:
        raise ValueError(f"Frame {last} lies outside the video.")
    images, clips = output / "frames" / "images", output / "moments" / "clips"
    images.mkdir(parents=True)
    clips.mkdir(parents=True)
    names = {f["frame"]: f"{source['recording_id']}_f{f['frame']:07d}.jpg" for f in frames}
    writers: dict[int, cv2.VideoWriter] = {}
    capture = open_video(video)
    try:
        for index in range(last + 1):
            # grab() decodes without converting, so skipping is cheap and indices stay exact.
            if not capture.grab():
                raise ValueError(f"Video ended early at frame {index}.")
            open_now = [
                n for n, m in enumerate(moments) if m["start_frame"] <= index < m["end_frame"]
            ]
            if index not in wanted and not open_now:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {index}.")
            if index in wanted:
                cv2.imwrite(str(images / names[index]), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for n in open_now:
                if n not in writers:
                    moment = moments[n]
                    name = f"{source['recording_id']}_f{moment['start_frame']:07d}_{n:03d}.webm"
                    moment["clip"] = name
                    writers[n] = cv2.VideoWriter(
                        str(clips / name),
                        cv2.VideoWriter_fourcc(*"VP80"),
                        info.fps,
                        (info.width, info.height),
                    )
                    if not writers[n].isOpened():
                        raise ValueError("OpenCV cannot write WebM (VP8) video on this machine.")
                writers[n].write(image)
            for n in [n for n in writers if moments[n]["end_frame"] == index + 1]:
                writers.pop(n).release()
    finally:
        for writer in writers.values():
            writer.release()
        capture.release()

    frame_tasks = [
        {
            "data": {
                "image": f"/data/local-files/?d={output.name}/frames/images/{names[f['frame']]}",
                "recording_id": source["recording_id"],
                "frame_index": f["frame"],
                "timestamp_sec": round(f["frame"] / info.fps, 3),
                "set": f["set"],
                "rally": f["rally"],
                "note": f["note"],
            },
            "predictions": [
                {
                    "model_version": model_version,
                    "result": [
                        rectangle_result(b["bbox"], info.width, info.height, b["label"], b["score"])
                        for b in f["boxes"]
                    ],
                }
            ],
        }
        for f in frames
    ]
    moment_tasks = [
        {
            "data": {
                "video": f"/data/local-files/?d={output.name}/moments/clips/{m['clip']}",
                "recording_id": source["recording_id"],
                "start_frame": m["start_frame"],
                "end_frame": m["end_frame"],
                "fps": info.fps,
                "set": m["set"],
                "rally": m["rally"],
                "touch_id": m["touch_id"],
                "action": m["label"],
                "note": m["note"],
            }
        }
        for m in moments
    ]
    for folder, tasks, config in (
        ("frames", frame_tasks, frames_label_config()),
        ("moments", moment_tasks, moments_label_config(info.fps)),
    ):
        (output / folder / "tasks.json").write_text(
            json.dumps(tasks, indent=1) + "\n", encoding="utf-8"
        )
        (output / folder / "label-config.xml").write_text(config, encoding="utf-8")
    return {
        "recording_id": source["recording_id"],
        "video_sha256": info.sha256,
        "fps": info.fps,
        "frames": len(frame_tasks),
        "prefilled_boxes": sum(len(f["boxes"]) for f in frames),
        "moments": len(moment_tasks),
        "moments_by_action": {
            label: sum(m["label"] == label for m in moments)
            for label in ACTIONS
            if any(m["label"] == label for m in moments)
        },
    }


def export_touch_labels(
    *,
    session,
    match_id,
    video: Path,
    permission: Path,
    detections: list[Path],
    held_out: list[Path],
    output: Path,
    min_score: float = MIN_SCORE,
) -> dict:
    """Plan and write a batch for a match whose touches were checked on the jersey page."""
    from volleyanalytics.jerseys import player_boxes, touches

    if not 0 < min_score < 1:
        raise ValueError("min_score must be in (0, 1).")
    record = require_video_permission(video, permission)
    saved = [load_json(path) for path in detections]
    listing = touches(session, match_id)
    boxes = player_boxes(session, match_id, detections)
    fps = listing["fps"]
    spans = held_out_spans(held_out, record["recording_id"])
    frames, moments, left_out = plan_batch(
        listing, boxes, detections_by_frame(saved), fps, spans, min_score
    )
    models = sorted({file["model_id"] for file in saved})
    summary = write_batch(
        video=video,
        permission=permission,
        output=output,
        frames=frames,
        moments=moments,
        model_version="checked touches over " + "; ".join(models),
    )
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "match_id": str(match_id),
        **summary,
        "left_out": left_out,
        "held_out_batches": [str(path) for path in held_out],
        "held_out_spans": spans,
        "detections": [
            {"file": str(path), "sha256": file_sha256(path), "model_id": file["model_id"]}
            for path, file in zip(detections, saved, strict=True)
        ],
        "min_score": min_score,
        "classes": list(ACTIONS),
    }
    (output / "batch.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


_XYWH = ("x", "y", "width", "height")


def _result(task: dict) -> list[dict] | None:
    """The latest finished annotation's regions, or None when the task was not labelled."""
    done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return done[-1]["result"] if done else None


def yolo_line(label: str, x: float, y: float, width: float, height: float) -> str:
    """A YOLO label line from a Label Studio box in percent of the image."""
    if label not in ACTIONS:
        raise ValueError(f"Unknown action {label!r}; use one of {list(ACTIONS)}.")
    left, top = max(x, 0.0), max(y, 0.0)
    right, bottom = min(x + width, 100.0), min(y + height, 100.0)
    if right <= left or bottom <= top:
        raise ValueError("Box has no area inside the image.")
    centre_x, centre_y = (left + right) / 200, (top + bottom) / 200
    return (
        f"{ACTIONS.index(label)} {centre_x:.6f} {centre_y:.6f} "
        f"{(right - left) / 100:.6f} {(bottom - top) / 100:.6f}"
    )


def labelled_frames(frames_export: list[dict]) -> tuple[list[dict], int]:
    """Labelled frames from the frames project (an empty frame is a frame with no action)."""
    found, unlabelled = [], 0
    for task in frames_export:
        result = _result(task)
        if result is None:
            unlabelled += 1
            continue
        data = task["data"]
        lines = [
            yolo_line(r["value"]["rectanglelabels"][0], *(r["value"][k] for k in _XYWH))
            for r in result
            if r.get("type") == "rectanglelabels"
        ]
        name = data["image"].split("/")[-1]
        found.append(
            {
                "frame": data["frame_index"],
                "set": data["set"],
                "rally": data["rally"],
                "image": name,
                "lines": lines,
            }
        )
    return found, unlabelled


def labelled_moments(moments_export: list[dict]) -> tuple[list[dict], int]:
    """Labelled frames from the moments project: each box keyframe gives a match frame
    (clip frame n, counted from 1, is match frame start_frame + n - 1)."""
    found, unlabelled = [], 0
    for task in moments_export:
        result = _result(task)
        if result is None:
            unlabelled += 1
            continue
        data = task["data"]
        labels = {r["id"]: r["value"]["labels"] for r in result if r.get("type") == "labels"}
        by_frame: dict[int, list[str]] = {}
        for region in result:
            if region.get("type") != "videorectangle":
                continue
            names = region["value"].get("labels") or labels.get(region.get("id"))
            if not names:
                raise ValueError(f"A box in task {task.get('id')} has no action.")
            for key in region["value"]["sequence"]:
                if key.get("enabled", True):
                    frame = data["start_frame"] + key["frame"] - 1
                    line = yolo_line(names[0], *(key[k] for k in _XYWH))
                    by_frame.setdefault(frame, []).append(line)
        if not by_frame:
            unlabelled += 1  # opened but nothing boxed: the touch was not found
        for frame, lines in sorted(by_frame.items()):
            found.append(
                {"frame": frame, "set": data["set"], "rally": data["rally"], "lines": lines}
            )
    return found, unlabelled


def _export(folder: Path) -> list[dict]:
    path = folder / "export.json"
    if not path.is_file():
        raise ValueError(f"Export the {folder.name} project as JSON to {path}.")
    tasks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError(f"{path} must be a Label Studio JSON export (a list of tasks).")
    return tasks


def in_valid(set_number: int, rally: int, share: float) -> bool:
    """Whether a rally goes to validation; frames of one rally never straddle the split."""
    digest = hashlib.sha256(f"{set_number}-{rally}".encode()).hexdigest()
    return int(digest, 16) % 1000 < round(share * 1000)


def build_dataset(
    *,
    batch: Path,
    video: Path,
    permission: Path,
    output: Path,
    base: Path | None = None,
    base_sample: int = 3000,
    repeat: int = 5,
    valid_share: float = 0.2,
    seed: int = 1,
) -> dict:
    """A YOLO dataset from a labelled touch batch (its frames/ and moments/ export.json).

    Match frames are split by rally, train frames repeated `repeat` times so that they are
    not swamped by `base_sample` images drawn from a public dataset's train split (the base
    must use the same classes). Validation holds match frames only: that is the footage
    the model is for.
    """
    if output.exists():
        raise ValueError("Use a new dataset folder; datasets are never overwritten.")
    if repeat < 1 or base_sample < 0 or not 0 < valid_share < 1:
        raise ValueError("repeat must be positive, base_sample nonnegative, valid_share in (0, 1).")
    record = load_json(batch / "batch.json")
    source = require_video_permission(video, permission)
    if record["video_sha256"] != source["sha256"]:
        raise ValueError("The batch was made from a different video.")
    frames, frames_left = labelled_frames(_export(batch / "frames"))
    moments, moments_left = labelled_moments(_export(batch / "moments"))
    if not frames and not moments:
        raise ValueError("No labelled frames in the batch.")
    base_names: list[str] = []
    if base is not None:
        names = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))["names"]
        names = list(names.values()) if isinstance(names, dict) else list(names)
        if names != list(ACTIONS):
            raise ValueError(f"Base dataset classes {names} differ from {list(ACTIONS)}.")
        pool = sorted(p.name for p in (base / "train" / "images").iterdir())
        base_names = random.Random(seed).sample(pool, min(base_sample, len(pool)))

    for split in ("train", "valid"):
        (output / split / "images").mkdir(parents=True)
        (output / split / "labels").mkdir(parents=True)

    def put(split: str, stem: str, image: Path | None, lines: list[str], pixels=None) -> None:
        target = output / split / "images" / f"{stem}.jpg"
        if image is not None:
            shutil.copyfile(image, target)
        else:
            cv2.imwrite(str(target), pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
        text = "\n".join(lines) + ("\n" if lines else "")
        (output / split / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")

    counts = {"train": 0, "valid": 0}

    def add(item: dict, image: Path | None, pixels=None) -> None:
        split = "valid" if in_valid(item["set"], item["rally"], valid_share) else "train"
        stem = f"{source['recording_id']}_f{item['frame']:07d}"
        for copy in range(1 if split == "valid" else repeat):
            put(split, f"{stem}_{copy}", image, item["lines"], pixels)
        counts[split] += 1

    for item in frames:
        add(item, batch / "frames" / "images" / item["image"])
    wanted = {m["frame"]: m for m in moments if m["frame"] not in {f["frame"] for f in frames}}
    if wanted:
        capture = open_video(video)
        try:
            for index in range(max(wanted) + 1):
                if not capture.grab():
                    raise ValueError(f"Video ended early at frame {index}.")
                if index in wanted:
                    ok, pixels = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Could not decode frame {index}.")
                    add(wanted[index], None, pixels)
        finally:
            capture.release()
    for name in base_names:
        label = base / "train" / "labels" / f"{Path(name).stem}.txt"
        lines = label.read_text(encoding="utf-8").split("\n") if label.is_file() else []
        put(
            "train",
            f"public_{Path(name).stem}",
            base / "train" / "images" / name,
            [line for line in lines if line.strip()],
        )

    licence = "private match footage (development and evaluation only)"
    if base is not None:
        base_yaml = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
        licence += f", and {base_yaml.get('roboflow', {}).get('license')}"
    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "train": "../train/images",
                "val": "../valid/images",
                "nc": len(ACTIONS),
                "names": list(ACTIONS),
                "license": licence,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "batch": str(batch),
        "recording_id": source["recording_id"],
        "video_sha256": source["sha256"],
        "match_frames": counts,
        "from_frames_project": len(frames),
        "from_moments_project": len(wanted),
        "unlabelled_tasks": {"frames": frames_left, "moments": moments_left},
        "boxes": {
            label: sum(
                line.split()[0] == str(n) for item in [*frames, *moments] for line in item["lines"]
            )
            for n, label in enumerate(ACTIONS)
        },
        "train_repeat": repeat,
        "valid_share": valid_share,
        "base": str(base) if base else None,
        "base_images": len(base_names),
        "seed": seed,
        "license": licence,
    }
    (output / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
