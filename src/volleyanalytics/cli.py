"""Small local commands for the feasibility milestone."""

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="volleyanalytics", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report installed versions and run a CUDA tensor check")
    commands.add_parser("db-check", help="Check PostgreSQL using DATABASE_URL")
    inspect = commands.add_parser("inspect", help="Inspect a local video's metadata and SHA256")
    inspect.add_argument("--input", type=Path, required=True)
    register = commands.add_parser(
        "import-video",
        help="Register a video inside VOLLEYANALYTICS_STORAGE_ROOT in PostgreSQL (no copy)",
    )
    register.add_argument("--file", type=Path, required=True)
    stats = commands.add_parser("stats", help="Print a match box score computed in PostgreSQL")
    stats.add_argument("--match-id", type=UUID, required=True)
    stats.add_argument(
        "--reviewed-only", action="store_true", help="Count only confirmed/corrected records"
    )
    stats.add_argument("--format", choices=("text", "json"), default="text")
    calibrate = commands.add_parser("calibrate", help="Click court and playable-region polygons")
    calibrate.add_argument("--input", type=Path, required=True)
    calibrate.add_argument("--permission-record", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--author", required=True)
    calibrate.add_argument("--frame-index", type=int, default=0)
    calibrate.add_argument(
        "--mode", choices=("strict_court", "court_plus_free_zone"), default="court_plus_free_zone"
    )
    calibrate.add_argument("--margin-fraction", type=float, default=0.01)
    baseline = commands.add_parser(
        "baseline", help="Run a licensed local checkpoint on a short rally"
    )
    baseline.add_argument("--input", type=Path, required=True)
    baseline.add_argument("--permission-record", type=Path, required=True)
    baseline.add_argument("--model-manifest", type=Path, required=True)
    baseline.add_argument("--task", choices=("players", "ball", "actions"), required=True)
    baseline.add_argument("--output", type=Path, required=True)
    baseline.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    baseline.add_argument("--calibration", type=Path)
    baseline.add_argument("--start-sec", type=float, required=True)
    baseline.add_argument("--end-sec", type=float, required=True)
    baseline.add_argument(
        "--track",
        action="store_true",
        help="Track players (tracker set in --config, default ByteTrack)",
    )
    baseline.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    export = commands.add_parser(
        "label-export", help="Export frames pre-filled with player boxes for Label Studio"
    )
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--permission-record", type=Path, required=True)
    export.add_argument("--model-manifest", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True, help="New batch folder")
    export.add_argument("--count", type=int, default=150)
    export.add_argument(
        "--test-from-sec", type=float, required=True, help="Frames from here on are test frames"
    )
    export.add_argument("--image-size", type=int, default=1280)
    export.add_argument("--min-confidence", type=float, default=0.3)
    export.add_argument("--calibration", type=Path, help="Drop pre-filled boxes off the court")
    export.add_argument("--calibration-from-sec", type=float, help="Calibration valid from")
    export.add_argument("--calibration-until-sec", type=float, help="Calibration valid until")
    export.add_argument("--only-split", choices=("train", "test"), help="Export one split")
    export.add_argument(
        "--side", choices=("near", "far"), help="Pre-fill only players on this half of the court"
    )
    export.add_argument("--net-tolerance-m", type=float, default=0.5)
    export.add_argument("--seed", type=int, default=1)
    export.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    evaluate = commands.add_parser(
        "evaluate", help="Score a player or ball model against labelled frames"
    )
    evaluate.add_argument(
        "--labels", type=Path, required=True, help="Label Studio export.json or YOLO dataset folder"
    )
    evaluate.add_argument("--model-manifest", type=Path, required=True)
    evaluate.add_argument("--task", choices=("players", "ball"), required=True)
    evaluate.add_argument("--output", type=Path, required=True, help="New JSON report path")
    evaluate.add_argument("--split", default="test", help="Dataset split for a YOLO folder")
    evaluate.add_argument("--image-size", type=int, default=1280)
    evaluate.add_argument("--threshold", type=float, default=0.3)
    evaluate.add_argument("--ball-distance", type=float, default=10.0, help="Pixels")
    evaluate.add_argument("--calibration", type=Path, help="Also score with the court filter")
    evaluate.add_argument(
        "--side", choices=("near", "far"), help="Score only players on this half of the court"
    )
    evaluate.add_argument("--net-tolerance-m", type=float, default=0.5)
    evaluate.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    balls = commands.add_parser(
        "clip-balls", help="Find the ball on every frame of marked clips (for action scoring)"
    )
    balls.add_argument("--labels", type=Path, required=True, help="Label Studio export")
    balls.add_argument("--input", type=Path, required=True)
    balls.add_argument("--permission-record", type=Path, required=True)
    balls.add_argument("--model-manifest", type=Path, required=True)
    balls.add_argument("--image-size", type=int, default=960)
    balls.add_argument("--output", type=Path, required=True, help="New JSON file")
    balls.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    actions = commands.add_parser(
        "evaluate-actions", help="Score an action model against touches marked on match clips"
    )
    source = actions.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels", type=Path, help="Label Studio export of the marked clips")
    source.add_argument("--detections", type=Path, help="Saved detections to score again")
    actions.add_argument("--input", type=Path, help="Match video (with --labels)")
    actions.add_argument("--permission-record", type=Path)
    actions.add_argument("--model-manifest", type=Path)
    actions.add_argument(
        "--calibration",
        nargs=2,
        action="append",
        default=[],
        metavar=("COURT_JSON", "SPAN"),
        help="Court calibration and the match span it is valid for, e.g. 0:00-51:50",
    )
    actions.add_argument("--side", choices=("near", "far"), default="near")
    actions.add_argument("--net-tolerance-m", type=float, default=0.5)
    actions.add_argument("--image-size", type=int, default=640)
    _add_rule_arguments(actions)
    actions.add_argument("--balls", type=Path, help="Ball detections from clip-balls")
    actions.add_argument(
        "--scoreboard",
        type=Path,
        help="scoreboard-read report: name touches by rally order (reception, dig)",
    )
    actions.add_argument("--tolerance-sec", type=float, default=0.5)
    actions.add_argument("--output", type=Path, required=True, help="New JSON report path")
    actions.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    detect = commands.add_parser(
        "match-detect", help="Run the action and ball models over every rally of a match"
    )
    detect.add_argument("--scoreboard", type=Path, required=True, help="scoreboard-read report")
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--permission-record", type=Path, required=True)
    detect.add_argument("--actions-model-manifest", type=Path, required=True)
    detect.add_argument("--side", choices=("near", "far"), default="near")
    detect.add_argument("--image-size", type=int, default=640, help="Action model input size")
    detect.add_argument(
        "--ball-model-manifest", type=Path, help="Also run the ball model (once per match)"
    )
    detect.add_argument("--ball-image-size", type=int, default=960)
    detect.add_argument(
        "--calibration",
        nargs=2,
        action="append",
        required=True,
        metavar=("COURT_JSON", "SPAN"),
        help="Court calibration and the match span it is valid for, e.g. 0:00-51:50",
    )
    detect.add_argument(
        "--output", type=Path, required=True, help="New detections file (balls go beside it)"
    )
    detect.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    box = commands.add_parser(
        "match-import",
        help="Store a match's scoreboard rallies and model touches in PostgreSQL",
    )
    box.add_argument("--scoreboard", type=Path, required=True, help="scoreboard-read report")
    box.add_argument(
        "--detections", type=Path, nargs="+", required=True, help="match-detect files (per half)"
    )
    box.add_argument("--balls", type=Path, required=True, help="From match-detect")
    _add_rule_arguments(box)
    box.add_argument(
        "--far-rules",
        nargs="+",
        default=[],
        metavar="NAME=VALUE",
        help="Rules that differ on the far half, e.g. min_frames=1 ball_margin=none",
    )
    box.add_argument(
        "--far-skills",
        nargs="+",
        choices=("serve", "reception", "set", "attack", "block", "dig", "freeball"),
        help="Skills the far half contributes (default: all)",
    )
    box.add_argument(
        "--team",
        choices=("home", "guest"),
        help="Follow one team (its scoreboard panel): keep only its touches",
    )
    box.add_argument("--home-team", required=True, help="Team on the scoreboard's home panel")
    box.add_argument("--away-team", required=True, help="Team on the scoreboard's guest panel")
    box.add_argument("--competition")
    store = box.add_mutually_exclusive_group()
    store.add_argument(
        "--replace-match",
        type=UUID,
        help="Replace this match's machine records and teams (refused if any were reviewed)",
    )
    store.add_argument(
        "--dry-run", action="store_true", help="Print what would be stored; touch no database"
    )
    store.add_argument(
        "--check-match",
        type=UUID,
        help="Store nothing; compare the point calls with this match's reviewed calls",
    )
    train = commands.add_parser(
        "train", help="Fine-tune a licensed detector on a YOLO dataset (writes a model manifest)"
    )
    train.add_argument("--dataset", type=Path, required=True, help="YOLO dataset folder")
    train.add_argument("--task", choices=("players", "ball", "actions"), required=True)
    train.add_argument("--base-model-manifest", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True, help="New model folder")
    train.add_argument("--model-id", required=True, help="Name recorded in the new manifest")
    train.add_argument("--image-size", type=int, default=640)
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("--dataset-source-sha256", help="Hash of the downloaded dataset zip")
    train.add_argument("--device", default="0", help="cpu or CUDA device index (e.g. 0)")
    train.add_argument("--optimizer", choices=("auto", "SGD", "AdamW"), default="auto")
    train.add_argument("--lr0", type=float, help="Learning rate (needs a named --optimizer)")
    train.add_argument("--freeze", type=int, help="Leave this many first layers as they are")
    dedupe = commands.add_parser(
        "dataset-dedupe",
        help="Copy a YOLO dataset so that no image appears in more than one split",
    )
    dedupe.add_argument("--dataset", type=Path, required=True, help="Source YOLO dataset folder")
    dedupe.add_argument("--output", type=Path, required=True, help="New folder for the copy")
    clips = commands.add_parser(
        "label-actions-export",
        help="Cut match stretches into clips for marking touches in Label Studio",
    )
    clips.add_argument("--input", type=Path, required=True)
    clips.add_argument("--permission-record", type=Path, required=True)
    clips.add_argument("--output", type=Path, required=True, help="New batch folder")
    clips.add_argument(
        "--clip", action="append", required=True, help="Match time span such as 14:00-17:00"
    )
    touch_labels = commands.add_parser(
        "touch-label-export",
        help="Export a checked match's touches as frames and clips to label for training",
    )
    touch_labels.add_argument("--match-id", type=UUID, required=True)
    touch_labels.add_argument("--input", type=Path, required=True)
    touch_labels.add_argument("--permission-record", type=Path, required=True)
    touch_labels.add_argument(
        "--detections", type=Path, nargs="+", required=True, help="match-detect files (per half)"
    )
    touch_labels.add_argument(
        "--held-out",
        type=Path,
        nargs="*",
        default=[],
        help="batch.json of held-out label-actions-export batches, whose rallies are left out",
    )
    touch_labels.add_argument("--output", type=Path, required=True, help="New batch folder")
    touch_labels.add_argument(
        "--min-score", type=float, default=0.25, help="Lowest model score pre-filled"
    )
    touch_data = commands.add_parser(
        "touch-dataset",
        help="Build a YOLO action dataset from a labelled touch-label-export batch",
    )
    touch_data.add_argument("--batch", type=Path, required=True, help="Labelled batch folder")
    touch_data.add_argument("--input", type=Path, required=True)
    touch_data.add_argument("--permission-record", type=Path, required=True)
    touch_data.add_argument("--output", type=Path, required=True, help="New dataset folder")
    touch_data.add_argument(
        "--base", type=Path, help="Public YOLO action dataset to draw extra train images from"
    )
    touch_data.add_argument("--base-sample", type=int, default=3000)
    touch_data.add_argument(
        "--repeat", type=int, default=5, help="Copies of each match train frame"
    )
    touch_data.add_argument("--valid-share", type=float, default=0.2, help="Share of rallies")
    touch_data.add_argument("--seed", type=int, default=1)
    ball_frames = commands.add_parser(
        "ball-label-export", help="Export frame stretches for clicking the ball in play"
    )
    ball_frames.add_argument("--input", type=Path, required=True)
    ball_frames.add_argument("--permission-record", type=Path, required=True)
    ball_frames.add_argument("--output", type=Path, required=True, help="New batch folder")
    ball_frames.add_argument(
        "--span", action="append", required=True, help="Match time span such as 7:09-7:15"
    )
    ball_frames.add_argument("--step", type=int, default=2, help="Every n-th frame")
    ball_check = commands.add_parser(
        "evaluate-ball-track", help="Compare saved ball detections with the ball track"
    )
    ball_check.add_argument("--labels", type=Path, required=True, help="Ball batch export")
    ball_check.add_argument("--balls", type=Path, required=True, help="Saved ball detections")
    ball_check.add_argument(
        "--ball-config", type=Path, default=Path("configs/ball.yaml"), help="Ball settings"
    )
    ball_check.add_argument("--distance", type=float, default=15.0, help="Pixels")
    layout = commands.add_parser(
        "scoreboard-layout", help="Record where the scoreboard and its panels are"
    )
    layout.add_argument("--input", type=Path, required=True)
    layout.add_argument("--permission-record", type=Path, required=True)
    layout.add_argument("--frame-index", type=int, required=True, help="Reference frame")
    layout.add_argument("--board", required=True, help="Board box x,y,w,h in pixels")
    layout.add_argument(
        "--panel",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "BOX"),
        help="home, guest or sets, with x,y,w,h relative to the board",
    )
    layout.add_argument("--author", required=True)
    layout.add_argument("--output", type=Path, required=True)
    board_sample = commands.add_parser(
        "scoreboard-sample", help="Find the scoreboard on sampled frames and save the crops"
    )
    board_sample.add_argument("--input", type=Path, required=True)
    board_sample.add_argument("--permission-record", type=Path, required=True)
    board_sample.add_argument("--layout", type=Path, required=True)
    board_sample.add_argument("--every-sec", type=float, default=0.5)
    board_sample.add_argument("--output", type=Path, required=True, help="New .npz file")
    board_labels = commands.add_parser(
        "scoreboard-label-export", help="Export board images for typing the score shown"
    )
    board_labels.add_argument("--samples", type=Path, required=True)
    board_labels.add_argument("--output", type=Path, required=True, help="New batch folder")
    board_labels.add_argument("--count", type=int, default=60)
    board_labels.add_argument("--seed", type=int, default=1)
    board_labels.add_argument(
        "--reading",
        type=Path,
        help="scoreboard-read report: pick scores not labelled yet, rarest digits first",
    )
    board_read = commands.add_parser(
        "scoreboard-read", help="Read the score through the match from labelled board samples"
    )
    board_read.add_argument("--samples", type=Path, required=True)
    board_read.add_argument(
        "--labels", type=Path, nargs="+", required=True, help="Label Studio exports"
    )
    board_read.add_argument("--folds", type=int, default=5)
    board_read.add_argument("--output", type=Path, required=True, help="New JSON report path")
    studio = commands.add_parser(
        "label-studio", help="Start the local Label Studio (localhost only, no telemetry)"
    )
    studio.add_argument("--port", type=int, default=8080)
    web = commands.add_parser(
        "app", help="Serve the web app: box scores, point review and touch checking (this computer)"
    )
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--ui-dir", type=Path, help="Built interface folder (default: web/dist)")
    web.add_argument(
        "--detections",
        type=Path,
        nargs="*",
        default=[],
        help="Saved action detections (match-detect output) to zoom in on each touch's player",
    )
    schema = commands.add_parser(
        "api-schema", help="Write the API description the interface's types are generated from"
    )
    schema.add_argument("--output", type=Path, default=Path("web/src/api/openapi.json"))
    review = commands.add_parser(
        "review", help="Open the app's point review for a match (this computer only)"
    )
    review.add_argument("--match-id", type=UUID, required=True)
    review.add_argument("--port", type=int, default=8765)
    review.add_argument(
        "--summary",
        action="store_true",
        help="Print how often the model called the point right, and start no page",
    )
    jerseys = commands.add_parser(
        "jerseys",
        help="Open the app's touch checking for a match: jersey numbers, skills (this computer)",
    )
    jerseys.add_argument("--match-id", type=UUID, required=True)
    jerseys.add_argument("--port", type=int, default=8766)
    jerseys.add_argument(
        "--detections",
        type=Path,
        nargs="*",
        default=[],
        help="Saved action detections (match-detect output) to zoom in on each touch's player",
    )
    jerseys.add_argument(
        "--summary",
        action="store_true",
        help="Print how the model's touches fared in the checks, and start no page",
    )
    render = commands.add_parser(
        "render-rally",
        help="Render one rally with players, ball, touches and the point (for private viewing)",
    )
    render.add_argument("--match-id", type=UUID, required=True)
    render.add_argument("--set", type=int, required=True)
    render.add_argument("--rally", type=int, required=True, help="Rally number in the set")
    render.add_argument("--permission-record", type=Path, required=True)
    render.add_argument("--player-model-manifest", type=Path, required=True)
    render.add_argument("--config", type=Path, default=Path("configs/players.yaml"))
    render.add_argument(
        "--calibration", type=Path, required=True, help="Court calibration for the rally's time"
    )
    render.add_argument("--balls", type=Path, required=True, help="Saved ball detections")
    render.add_argument(
        "--detections", type=Path, nargs="+", required=True, help="Saved action detections"
    )
    render.add_argument(
        "--ball-config", type=Path, default=Path("configs/ball.yaml"), help="Ball settings"
    )
    render.add_argument("--start-sec", type=float, help="Default: a few seconds before a touch")
    render.add_argument("--end-sec", type=float, help="Default: just after the score changed")
    render.add_argument(
        "--tuned-on",
        type=Path,
        nargs="+",
        default=[],
        help="Label exports anything was tuned or chosen on; run.json says how close they come",
    )
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--device", default="cpu", help="cpu or CUDA device index (e.g. 0)")
    return parser


def _add_rule_arguments(parser: argparse.ArgumentParser) -> None:
    """How detections become events (see `EventRules`)."""
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument(
        "--block-min-frames", type=int, help="Frames a block needs (default: --min-frames)"
    )
    parser.add_argument("--max-gap", type=int, default=2, help="Frames")
    parser.add_argument(
        "--serve-absorbs-sec", type=float, default=0.0, help="Drop spikes this close to a serve"
    )
    parser.add_argument(
        "--ball-margin",
        type=float,
        help="Keep actions only when a moving ball comes this many box heights near",
    )
    parser.add_argument("--ball-window-sec", type=float, default=0.2)
    parser.add_argument("--ball-min-confidence", type=float, default=0.3)


def _side_rules(rules, far: list[str]) -> dict:
    """The rules per half: the far half's differ by `far` (NAME=VALUE, "none" for None)."""
    from dataclasses import fields, replace

    types = {f.name: f.type for f in fields(rules)}
    changes = {}
    for item in far:
        name, sep, value = item.partition("=")
        if not sep or name not in types:
            raise ValueError(
                f"Far rule {item!r} must be NAME=VALUE with NAME one of {list(types)}."
            )
        if value.lower() == "none":
            changes[name] = None
        else:
            changes[name] = int(value) if "int" in str(types[name]) else float(value)
    return {"near": rules, "far": replace(rules, **changes)}


def _event_rules(args: argparse.Namespace):
    from volleyanalytics.actions import EventRules

    return EventRules(
        min_confidence=args.min_confidence,
        min_frames=args.min_frames,
        block_min_frames=args.block_min_frames,
        max_gap=args.max_gap,
        serve_absorbs_sec=args.serve_absorbs_sec,
        ball_margin=args.ball_margin,
        ball_window_sec=args.ball_window_sec,
        ball_min_confidence=args.ball_min_confidence,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            from volleyanalytics.diagnostics import environment_report

            result = environment_report()
        elif args.command == "db-check":
            from volleyanalytics.db import check_database

            result = check_database()
        elif args.command == "inspect":
            from volleyanalytics.video import inspect_video

            result = inspect_video(args.input).to_dict()
        elif args.command == "import-video":
            from volleyanalytics.db import session_scope
            from volleyanalytics.ingest import import_video
            from volleyanalytics.storage import LocalStorage

            storage = LocalStorage.from_environment()
            with session_scope() as session:
                result = import_video(session, storage, args.file)
        elif args.command == "stats":
            from volleyanalytics.db import session_scope
            from volleyanalytics.stats import match_report, render_text

            with session_scope() as session:
                result = match_report(session, args.match_id, args.reviewed_only)
            if args.format == "text":
                print(render_text(result))
                return 0
        elif args.command == "evaluate":
            from volleyanalytics.evaluation import evaluate

            result = evaluate(
                labels=args.labels,
                model_manifest=args.model_manifest,
                task=args.task,
                output=args.output,
                image_size=args.image_size,
                threshold=args.threshold,
                ball_distance=args.ball_distance,
                calibration_path=args.calibration,
                side=args.side,
                net_tolerance_m=args.net_tolerance_m,
                split=args.split,
                device=args.device,
            )
        elif args.command == "clip-balls":
            from volleyanalytics.actions import detect_clip_balls, load_action_marks

            if args.output.exists():
                raise ValueError("Use a new output path; earlier files stay unchanged.")
            clips = load_action_marks(args.labels)
            if not clips:
                raise ValueError("No marked clips in the export yet.")
            found = detect_clip_balls(
                clips=clips,
                video=args.input,
                permission=args.permission_record,
                model_manifest=args.model_manifest,
                image_size=args.image_size,
                device=args.device,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(found) + "\n", encoding="utf-8")
            result = {
                "model_id": found["model_id"],
                "balls_per_clip": [len(c["balls"]) for c in found["clips"]],
            }
        elif args.command == "match-detect":
            from volleyanalytics.boxscore import detect_match
            from volleyanalytics.labeling import parse_span

            result = detect_match(
                scoreboard=args.scoreboard,
                video=args.input,
                permission=args.permission_record,
                actions_manifest=args.actions_model_manifest,
                calibrations=[(Path(path), *parse_span(span)) for path, span in args.calibration],
                output=args.output,
                side=args.side,
                image_size=args.image_size,
                ball_manifest=args.ball_model_manifest,
                ball_image_size=args.ball_image_size,
                device=args.device,
            )
        elif args.command == "match-import":
            from volleyanalytics.boxscore import build_box_score_records, import_box_score, summary

            records = build_box_score_records(
                scoreboard=args.scoreboard,
                detections=args.detections,
                balls=args.balls,
                rules=_side_rules(_event_rules(args), args.far_rules),
                skills={"far": set(args.far_skills)} if args.far_skills else None,
                team=args.team,
            )
            result = summary(records)
            if args.check_match:
                from volleyanalytics.db import session_scope
                from volleyanalytics.review import check_calls

                with session_scope() as session:
                    result = check_calls(session, args.check_match, records)
            elif not args.dry_run:
                from volleyanalytics.db import session_scope

                with session_scope() as session:
                    result["stored"] = import_box_score(
                        session,
                        records,
                        home_team=args.home_team,
                        away_team=args.away_team,
                        competition=args.competition,
                        replace_match=args.replace_match,
                    )
        elif args.command == "evaluate-actions":
            from volleyanalytics.actions import evaluate_actions
            from volleyanalytics.labeling import parse_span

            rules = _event_rules(args)
            options = {}
            if args.labels:
                needed = (args.input, args.permission_record, args.model_manifest)
                if None in needed or not args.calibration:
                    raise ValueError(
                        "--labels needs --input, --permission-record, --model-manifest "
                        "and at least one --calibration."
                    )
                options = {
                    "video": args.input,
                    "permission": args.permission_record,
                    "model_manifest": args.model_manifest,
                    "calibrations": [
                        (Path(path), *parse_span(span)) for path, span in args.calibration
                    ],
                    "side": args.side,
                    "net_tolerance_m": args.net_tolerance_m,
                    "image_size": args.image_size,
                    "device": args.device,
                }
            result = evaluate_actions(
                output=args.output,
                rules=rules,
                tolerance_sec=args.tolerance_sec,
                labels=args.labels,
                detections=args.detections,
                balls=args.balls,
                scoreboard=args.scoreboard,
                **options,
            )
            result = {k: result[k] for k in ("model_id", "overall", "by_class", "confusions")}
        elif args.command == "train":
            from volleyanalytics.training import train_detector

            result = train_detector(
                dataset=args.dataset,
                task=args.task,
                base_manifest=args.base_model_manifest,
                output=args.output,
                model_id=args.model_id,
                image_size=args.image_size,
                epochs=args.epochs,
                patience=args.patience,
                batch=args.batch,
                workers=args.workers,
                seed=args.seed,
                device=args.device,
                dataset_source_sha256=args.dataset_source_sha256,
                optimizer=args.optimizer,
                lr0=args.lr0,
                freeze=args.freeze,
            )
        elif args.command == "dataset-dedupe":
            from volleyanalytics.training import remove_cross_split_duplicates

            result = remove_cross_split_duplicates(args.dataset, args.output)
        elif args.command == "scoreboard-layout":
            from volleyanalytics.scoreboard import create_layout, parse_box

            panels = dict((name, parse_box(box)) for name, box in args.panel)
            if len(panels) != len(args.panel):
                raise ValueError("Give each panel once.")
            result = create_layout(
                video=args.input,
                permission=args.permission_record,
                frame_index=args.frame_index,
                board=parse_box(args.board),
                panels=panels,
                author=args.author,
                output=args.output,
            )
        elif args.command == "scoreboard-sample":
            from volleyanalytics.scoreboard import sample_scoreboard

            result = sample_scoreboard(
                video=args.input,
                permission=args.permission_record,
                layout_path=args.layout,
                output=args.output,
                every_sec=args.every_sec,
            )
        elif args.command == "scoreboard-label-export":
            from volleyanalytics.scoreboard import export_score_labels

            result = export_score_labels(
                samples=args.samples,
                output=args.output,
                count=args.count,
                seed=args.seed,
                reading=args.reading,
            )
        elif args.command == "scoreboard-read":
            from volleyanalytics.scoreboard import read_scoreboard

            result = read_scoreboard(
                samples=args.samples, labels=args.labels, output=args.output, folds=args.folds
            )
        elif args.command == "label-studio":
            from volleyanalytics.labeling import start_label_studio

            return start_label_studio(args.port)
        elif args.command == "app":
            from volleyanalytics.api.app import serve

            return serve(args.port, args.ui_dir, args.detections)
        elif args.command == "api-schema":
            from volleyanalytics.api.app import openapi_schema

            text = json.dumps(openapi_schema(), indent=2, ensure_ascii=False) + "\n"
            args.output.write_text(text, encoding="utf-8")
            result = {"written": str(args.output)}
        elif args.command in ("review", "jerseys"):
            from volleyanalytics.db import session_scope

            with session_scope() as session:
                if args.command == "review" and args.summary:
                    from volleyanalytics.review import rallies

                    result = rallies(session, args.match_id)["agreement"]
                elif args.summary:
                    from volleyanalytics.jerseys import checks

                    result = checks(session, args.match_id)
                else:
                    from volleyanalytics.api.app import screen_path

                    screen = "review" if args.command == "review" else "touches"
                    path = screen_path(session, args.match_id, screen)
            if not args.summary:
                # The app's screen for this match: Point review or Touch checking.
                from volleyanalytics.api.app import serve

                return serve(args.port, None, getattr(args, "detections", ()), path)
        elif args.command == "render-rally":
            from volleyanalytics.ball import BallSettings
            from volleyanalytics.db import session_scope
            from volleyanalytics.review import match_video
            from volleyanalytics.showcase import rally_context, render_rally

            with session_scope() as session:
                context = rally_context(session, args.match_id, args.set, args.rally)
                video = match_video(session, args.match_id)
            result = render_rally(
                video=video,
                permission=args.permission_record,
                context=context,
                player_manifest=args.player_model_manifest,
                config_path=args.config,
                calibration_path=args.calibration,
                balls_path=args.balls,
                detections_paths=args.detections,
                output=args.output,
                ball_settings=BallSettings.load(args.ball_config),
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                tuned_on=args.tuned_on,
                device=args.device,
            )
            result = {
                key: result[key]
                for key in (
                    "status",
                    "window",
                    "frames_processed",
                    "elapsed_sec",
                    "ball",
                    "tuned_on",
                )
                if key in result
            } | {"output": str(args.output)}
        elif args.command == "label-actions-export":
            from volleyanalytics.labeling import export_action_clips, parse_span

            result = export_action_clips(
                video=args.input,
                permission=args.permission_record,
                output=args.output,
                spans=[parse_span(text) for text in args.clip],
            )
        elif args.command == "touch-label-export":
            from volleyanalytics.db import session_scope
            from volleyanalytics.touchlabels import export_touch_labels

            with session_scope() as session:
                result = export_touch_labels(
                    session=session,
                    match_id=args.match_id,
                    video=args.input,
                    permission=args.permission_record,
                    detections=args.detections,
                    held_out=args.held_out,
                    output=args.output,
                    min_score=args.min_score,
                )
        elif args.command == "touch-dataset":
            from volleyanalytics.touchlabels import build_dataset

            result = build_dataset(
                batch=args.batch,
                video=args.input,
                permission=args.permission_record,
                output=args.output,
                base=args.base,
                base_sample=args.base_sample,
                repeat=args.repeat,
                valid_share=args.valid_share,
                seed=args.seed,
            )
        elif args.command == "ball-label-export":
            from volleyanalytics.labeling import export_ball_frames, parse_span

            result = export_ball_frames(
                video=args.input,
                permission=args.permission_record,
                output=args.output,
                spans=[parse_span(text) for text in args.span],
                step=args.step,
            )
        elif args.command == "evaluate-ball-track":
            from volleyanalytics.ball import BallSettings
            from volleyanalytics.evaluation import check_ball_track

            result = check_ball_track(
                labels=args.labels,
                balls=args.balls,
                settings=BallSettings.load(args.ball_config),
                distance=args.distance,
            )
        elif args.command == "label-export":
            from volleyanalytics.labeling import export_batch

            result = export_batch(
                video=args.input,
                permission=args.permission_record,
                model_manifest=args.model_manifest,
                output=args.output,
                count=args.count,
                test_from_sec=args.test_from_sec,
                image_size=args.image_size,
                min_confidence=args.min_confidence,
                calibration_path=args.calibration,
                calibration_from_sec=args.calibration_from_sec,
                calibration_until_sec=args.calibration_until_sec,
                only_split=args.only_split,
                side=args.side,
                net_tolerance_m=args.net_tolerance_m,
                seed=args.seed,
                device=args.device,
            )
        elif args.command == "calibrate":
            from volleyanalytics.calibration import calibrate_interactively
            from volleyanalytics.provenance import require_video_permission

            require_video_permission(args.input, args.permission_record)
            if args.output.exists():
                raise ValueError("Calibration output exists; choose a new versioned filename.")
            calibrate_interactively(
                args.input,
                args.output,
                args.author,
                args.frame_index,
                args.mode,
                args.margin_fraction,
            )
            result = {"saved": str(args.output)}
        else:
            from volleyanalytics.baseline import run_baseline

            result = run_baseline(
                video=args.input,
                permission=args.permission_record,
                model_manifest=args.model_manifest,
                task=args.task,
                output=args.output,
                config_path=args.config,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                calibration_path=args.calibration,
                track=args.track,
                device=args.device,
            )
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Database/driver exceptions can contain connection strings and credentials.
        print(f"Operation failed ({type(exc).__name__}); check setup and inputs.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
