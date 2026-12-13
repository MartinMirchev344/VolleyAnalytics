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
  player's box at the moment of the touch.

Rallies inside held-out evaluation stretches are left out, so those stretches stay held
out. Faults are not ball contacts and get no box.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import cv2

from volleyanalytics.actions import SKILL_TO_CLASS
from volleyanalytics.evaluation import iou
from volleyanalytics.labeling import rectangle_result
from volleyanalytics.provenance import load_json, require_video_permission
from volleyanalytics.training import ACTIONS
from volleyanalytics.video import file_sha256, inspect_video, open_video

MIN_SCORE = 0.25  # model boxes below this are not pre-filled
SAME_PLAYER_IOU = 0.6  # a box overlapping a better one this much is the same player
TOUCH_BOX_IOU = 0.5  # a pre-filled box this close to a touch's box is that touch
MOMENT_LEAD_SEC = 2.0  # a deciding touch's clip starts this much before the jersey page's
# An inferred reception's clip, around its estimated time (1.5 s before the next set).
INFERRED_BEFORE_SEC = 2.5
INFERRED_AFTER_SEC = 1.5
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
  <Header value="Find the moment of the touch below, and box that player on that frame."/>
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
                start = touch["video_sec"] - INFERRED_BEFORE_SEC
                clip = {"start": start, "end": touch["video_sec"] + INFERRED_AFTER_SEC}
                source = "from the rally's order (its time is a guess)"
            else:
                clip = touch["clip"]
                lead = 0.0 if touch["skill"] == "serve" else MOMENT_LEAD_SEC
                clip = {"start": clip["start"] - lead, "end": clip["end"]}
                source = (
                    "from the scoreboard" if touch["source"] == "scoreboard" else "in point review"
                )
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
