"""A whole match's rallies and touches, estimated by the models, for the box score.

Rallies come from the scoreboard reading: one per point, numbered within its set, won
by the team that gained the point and served by the winner of the set's previous
point. A correction takes the corrected point back. The action model runs over every
rally on one half of the court at a time (near, far or both runs), so touches are
recorded for the team playing on that half in each set; teams change ends between
sets. The ball model runs once and gates both halves.

Grades are left neutral except where the rally outcome decides them: when the last
touch seen in a rally belongs to the team that won it, that touch is a kill (attack),
a block point or an ace (serve); the ball's path can make a lost serve or attack an
error; and a rally still undecided is graded from the last touch seen (`infer_endings`).
With only one half analysed, the other team's touches are unseen, so such grades are
weaker. Players are not identified, so every touch is unattributed.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from volleyanalytics.actions import (
    EventRules,
    _calibration_for,
    _clock,
    detect_actions,
    detect_clip_balls,
    group_events,
    mark_serve_zone,
)
from volleyanalytics.ball import BallSettings, moving_balls
from volleyanalytics.touches import near_team, order_touches, other_team
from volleyanalytics.video import inspect_video

# A rally window ends at the score change and starts at the previous one, but never
# earlier than this (set breaks and timeouts hold no play).
MAX_RALLY_SEC = 45.0
SIDE = {"home": "home", "guest": "away"}
NEUTRAL = {
    "serve": "in_play",
    "reception": "ok",
    "set": "good",
    "attack": "in_play",
    "block": "touch",
    "dig": "good",
    "freeball": "good",
}
WINNING = {"serve": "ace", "attack": "kill", "block": "point"}
# After a near team's last touch in a rally it lost, where the ball goes next tells an
# error from the opponent's play: a ball landing in the near half this soon after an
# attack was blocked back; no ball there for this long means the ball never came back
# (a serve or attack out or in the net on the far side). Balls are seen well only on
# the near half, so far-half touches are not graded this way.
BLOCKED_SEC = 1.2
RETURN_SEC = 4.0
NET_MARGIN_M = 0.5  # a ball counts as in the near half this far from the centre line


def match_rallies(reading: dict, fps: float, max_rally_sec: float = MAX_RALLY_SEC) -> list[dict]:
    """One rally per point on the scoreboard, after corrections.

    Each rally has set, number, start_frame, end_frame, server and winner (scoreboard
    teams). Its window starts at the previous score change (or the set's reset), at most
    `max_rally_sec` before the point.
    """
    changes = [{**p, "kind": "point"} for p in reading["points"]]
    changes += reading["other_changes"]
    changes.sort(key=lambda c: (c["frame"], c["kind"] != "point"))
    points: list[dict] = []
    starts: dict[int, int] = {}  # set -> frame of its reset
    for change in changes:
        if change["kind"] == "point":
            points.append(change)
        elif change["kind"] == "reset":
            starts[change["set"] + 1] = change["frame"]
        elif change["kind"] == "correction":
            taken = [t for t in (0, 1) if change["score"][t] < change["from"][t]]
            team = ("home", "guest")[taken[0]] if taken else None
            for point in reversed(points):
                if point["set"] == change["set"] and point["winner"] == team:
                    points.remove(point)
                    break
    cap = round(max_rally_sec * fps)
    rallies = []
    for point in points:
        same_set = [r for r in rallies if r["set"] == point["set"]]
        before = same_set[-1]["end_frame"] if same_set else starts.get(point["set"], 0)
        rallies.append(
            {
                "set": point["set"],
                "number": len(same_set) + 1,
                "start_frame": max(before, point["frame"] - cap, 0),
                "end_frame": point["frame"],
                "server": same_set[-1]["winner"] if same_set else None,
                "winner": point["winner"],
            }
        )
    return rallies


def detection_spans(
    rallies: list[dict], calibrations: list[tuple[Path, float, float]], fps: float
) -> list[dict]:
    """Stretches of match frames to run the models on: rally windows, joined where they
    touch and cut where a calibration ends. Frames no calibration covers are skipped."""
    spans: list[list[int]] = []
    for rally in sorted(rallies, key=lambda r: r["start_frame"]):
        if spans and rally["start_frame"] <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], rally["end_frame"])
        else:
            spans.append([rally["start_frame"], rally["end_frame"]])
    clips = []
    for start, end in spans:
        for _, first, last in calibrations:
            lo, hi = max(start, round(first * fps)), min(end, int(last * fps))
            if lo < hi:
                clips.append({"recording_id": None, "start_frame": lo, "end_frame": hi})
    for clip in clips:
        _calibration_for(clip, calibrations, fps)  # exactly one calibration each
    return sorted(clips, key=lambda c: c["start_frame"])


def detect_match(
    *,
    scoreboard: Path,
    video: Path,
    permission: Path,
    actions_manifest: Path,
    calibrations: list[tuple[Path, float, float]],
    output: Path,
    side: str = "near",
    ball_manifest: Path | None = None,
    ball_image_size: int = 960,
    image_size: int = 640,
    device: str = "cpu",
) -> dict:
    """Run the action model on one half of the court over every rally, and the ball
    model too when `ball_manifest` is given (it covers both halves, so once is enough).

    Writes `output` (action detections) and `output`-balls beside it, in the formats
    `evaluate-actions` reads.
    """
    balls_output = output.with_name(output.stem + "-balls.json")
    if output.exists() or (ball_manifest is not None and balls_output.exists()):
        raise ValueError("Use new output paths; earlier detections stay unchanged.")
    reading = json.loads(scoreboard.read_text(encoding="utf-8"))
    info = inspect_video(video)
    if reading["video_sha256"] != info.sha256:
        raise ValueError("The scoreboard reading comes from a different video.")
    spans = detection_spans(match_rallies(reading, info.fps), calibrations, info.fps)
    for span in spans:
        span["fps"] = info.fps
    run = detect_actions(
        clips=[dict(s) for s in spans],
        video=video,
        permission=permission,
        model_manifest=actions_manifest,
        calibrations=calibrations,
        side=side,
        image_size=image_size,
        device=device,
    )
    for clip in run["clips"]:
        clip["marks"] = []
    run["scoreboard"] = str(scoreboard)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run) + "\n", encoding="utf-8")
    result = {
        "side": side,
        "spans": len(spans),
        "frames": sum(s["end_frame"] - s["start_frame"] for s in spans),
        "detections": sum(len(c["detections"]) for c in run["clips"]),
        "output": str(output),
    }
    if ball_manifest is not None:
        balls = detect_clip_balls(
            clips=[dict(s) for s in spans],
            video=video,
            permission=permission,
            model_manifest=ball_manifest,
            image_size=ball_image_size,
            device=device,
        )
        balls_output.write_text(json.dumps(balls) + "\n", encoding="utf-8")
        result |= {
            "balls": sum(len(c["balls"]) for c in balls["clips"]),
            "balls_output": str(balls_output),
        }
    return result


def _rally_of(rallies: list[dict], frame: int) -> int | None:
    for index, rally in enumerate(rallies):
        if rally["start_frame"] <= frame < rally["end_frame"]:
            return index
    return None


def match_touches(
    rallies: list[dict],
    sides: dict[str, list[dict]],
    rules: EventRules | dict[str, EventRules],
    skills: dict[str, set[str]] | None = None,
    team: str | None = None,
) -> tuple[list[dict], dict]:
    """Touches from each analysed half, named by their place in the rally.

    With `team` (a scoreboard team, "home" or "guest") only that team's touches are
    returned, from whichever half it plays in each set; the other team's seen touches
    still decide grades (a reception after our serve means it was no ace). The box
    score then follows one team, and the report credits its other points to opponent
    errors.

    `sides` maps "near" and/or "far" to detection clips with their `balls` attached;
    `rules` may differ per half (far players are small and seen on fewer frames), and
    `skills` may limit which skills a half contributes (from a camera behind one end
    line, a far attack or block at the net is hard to tell from a near player jumping).
    The near team of each set is found from the serves on both halves.

    Every rally whose server the scoreboard knows gets that team's serve: the detected
    one if seen, else one taken from the scoreboard (no time, `source` "scoreboard").
    Returns the touches (rally index, team, court side, skill, grade, frame or None,
    confidence, source) in rally order and the near-team finding, with `checks` per
    half (see `serve_checks`).
    """
    if not sides or not all(sides.values()) or set(sides) - {"near", "far"}:
        raise ValueError("Give detection clips for the near and/or far half.")
    if team not in (None, "home", "guest"):
        raise ValueError("team must be home or guest (the scoreboard panel).")
    if isinstance(rules, EventRules):
        rules = dict.fromkeys(sides, rules)
    fps = next(iter(sides.values()))[0]["fps"]
    events: dict[str, list[dict]] = {}
    loaded: dict = {}
    for side, clips in sides.items():
        events[side] = []
        for clip in clips:
            found = group_events(clip["detections"], rules[side], fps, clip.get("balls"))
            if side == "near":  # far players are too small to place
                mark_serve_zone(found, clip.get("calibration"), loaded)
            events[side] += found

    def serves(side):
        return [e["start_frame"] for e in events.get(side, []) if e["class"] == "serve"]

    near = near_team(rallies, serves("near"), serves("far"))
    team_on = {
        "near": near["by_set"],
        "far": {number: other_team(team) for number, team in near["by_set"].items()},
    }
    touches = []
    for side, found in events.items():
        for event in order_touches(found, rallies, team_on[side], fps):
            index = _rally_of(rallies, event["start_frame"])
            if index is None:
                continue
            if skills is not None and event["skill"] not in skills.get(side, set(NEUTRAL)):
                continue
            touches.append(
                {
                    "rally": index,
                    "team": team_on[side][rallies[index]["set"]],
                    "court_side": side,
                    "skill": event["skill"],
                    "grade": NEUTRAL[event["skill"]],
                    "frame": event.get("peak_frame", event["start_frame"]),
                    "confidence": None if event.get("inferred") else event["peak_score"],
                    "inferred": bool(event.get("inferred")),
                    "source": "model",
                }
            )
    for index, rally in enumerate(rallies):
        server = rally["server"]
        if server is None or rally["set"] not in team_on["near"]:
            continue
        if not any(
            t["rally"] == index and t["skill"] == "serve" and t["team"] == server for t in touches
        ):
            touches.append(
                {
                    "rally": index,
                    "team": server,
                    "court_side": "near" if team_on["near"][rally["set"]] == server else "far",
                    "skill": "serve",
                    "grade": NEUTRAL["serve"],
                    "frame": None,
                    "confidence": None,
                    "inferred": True,
                    "source": "scoreboard",
                }
            )
    touches.sort(key=_touch_order)
    for index, rally in enumerate(rallies):
        seen = [t for t in touches if t["rally"] == index and not t["inferred"]]
        if seen and seen[-1]["team"] == rally["winner"] and seen[-1]["skill"] in WINNING:
            seen[-1]["grade"] = WINNING[seen[-1]["skill"]]
    inside = _near_half_balls(sides.get("near", []), rules.get("near"), fps)
    grade_errors(rallies, touches, inside, fps)
    infer_endings(rallies, touches, team_on["near"])
    touches.sort(key=_touch_order)
    near["checks"] = serve_checks(rallies, events, touches, team_on)
    if team is not None:  # the other team's touches only helped to grade
        touches = [t for t in touches if t["team"] == team]
    return touches, near


def _near_half_balls(clips: list[dict], rules: EventRules | None, fps: float) -> dict:
    """Frames with a moving ball whose floor point lies inside the near half."""
    from volleyanalytics.calibration import CENTRE_LINE_M, COURT_WIDTH_M, CourtCalibration

    inside: dict[int, bool] = {}
    loaded: dict[str, CourtCalibration] = {}
    for clip in clips:
        if not clip.get("balls") or not clip.get("calibration"):
            continue
        calibration = loaded.setdefault(
            clip["calibration"], CourtCalibration.load(Path(clip["calibration"]))
        )
        size = (calibration.source_width, calibration.source_height)
        least = rules.ball_min_confidence if rules else 0.3
        moving = moving_balls(clip["balls"], fps, BallSettings(min_confidence=least))
        for frame, points in moving.items():
            for x, y in points:
                position = calibration.court_position([x - 1, y - 1, x + 1, y], *size)
                if (
                    position is not None
                    and 0 <= position[0] <= COURT_WIDTH_M
                    and 0 <= position[1] <= CENTRE_LINE_M - NET_MARGIN_M
                ):
                    inside[frame] = True
    return inside


def grade_errors(
    rallies: list[dict], touches: list[dict], inside: dict[int, bool], fps: float
) -> None:
    """Grade a near-half serve or attack that lost the rally as an error (or blocked).

    Only when it is the last touch seen in the rally and the ball's path decides it:
    `inside` marks frames with the ball in the near half. A ball back there within
    BLOCKED_SEC of an attack means it was blocked; no ball there for RETURN_SEC after a
    serve or attack means it never came back. Without ball frames nothing is graded.
    """
    if not inside:
        return
    blocked, back = round(BLOCKED_SEC * fps), round(RETURN_SEC * fps)
    for index, rally in enumerate(rallies):
        seen = [t for t in touches if t["rally"] == index and not t["inferred"]]
        if not seen:
            continue
        last = seen[-1]
        if (
            last["court_side"] != "near"
            or last["team"] == rally["winner"]
            or last["skill"] not in ("serve", "attack")
        ):
            continue
        start = last["frame"] + round(0.3 * fps)  # the ball leaving the player's hands
        end = min(last["frame"] + back, rally["end_frame"])
        returned = next((f for f in range(start, end) if inside.get(f)), None)
        if returned is None:
            last["grade"] = "error"
        elif last["skill"] == "attack" and returned - last["frame"] <= blocked:
            last["grade"] = "blocked"


def infer_endings(rallies: list[dict], touches: list[dict], near: dict[int, str]) -> None:
    """Grade how a rally ended when the model missed the touch that ended it.

    Only in rallies with no deciding grade yet, from the last touch seen (either team)
    and the scoreboard winner:

    - a team's set: its attack ended the rally, a kill if it won, else an error;
    - the loser's block touch: the winner's attack beat the block (a kill);
    - the winner's reception or dig: the loser's serve or attack went out, and the
      winner only reached for it;
    - the loser's serve, or no touch seen at all after it: a serve error.

    A missed attack is added (`inferred`, without a frame); an error otherwise grades
    the loser's own serve or attack. `near` names the near team in each set.
    """
    deciding = {"ace", "kill", "point", "error", "blocked"}
    for index, rally in enumerate(rallies):
        mine = [t for t in touches if t["rally"] == index]
        if rally["set"] not in near or any(t["grade"] in deciding for t in mine):
            continue
        winner, loser = rally["winner"], other_team(rally["winner"])

        def attack(team: str, grade: str, rally=index, number=rally["set"]) -> None:
            side = "near" if near[number] == team else "far"
            touches.append(
                {
                    "rally": rally,
                    "team": team,
                    "court_side": side,
                    "skill": "attack",
                    "grade": grade,
                    "frame": None,
                    "confidence": None,
                    "inferred": True,
                    "source": "model",
                }
            )

        seen = [t for t in mine if not t["inferred"]]
        last = seen[-1] if seen else None
        lost = [t for t in mine if t["team"] == loser]
        serve = next((t for t in lost if t["skill"] == "serve"), None)
        if last is None or (last["skill"] == "serve" and last["team"] == loser):
            if serve is not None:
                serve["grade"] = "error"
        elif last["skill"] == "set":
            attack(last["team"], "kill" if last["team"] == winner else "error")
        elif last["skill"] == "block" and last["team"] == loser:
            attack(winner, "kill")
        elif last["skill"] == "reception" and last["team"] == winner:
            if serve is not None:
                serve["grade"] = "error"
        elif last["skill"] == "dig" and last["team"] == winner:
            if lost and lost[-1]["skill"] == "attack":
                lost[-1]["grade"] = "error"
            else:
                attack(loser, "error")


def _touch_order(touch: dict) -> tuple:
    """Rally order: a serve without a frame comes first, other touches without one last."""
    if touch["frame"] is None:
        return (touch["rally"], -1 if touch["skill"] == "serve" else float("inf"))
    return (touch["rally"], touch["frame"])


def serve_checks(
    rallies: list[dict], events: dict[str, list[dict]], touches: list[dict], team_on: dict
) -> dict:
    """Checks that need no marked touches: the scoreboard says who served each rally.

    Per half: in rallies its team served, how often a serve was seen; in rallies the
    other team served, how often a serve was seen anyway (false) and how often a
    reception was seen (not inferred). Rallies with an unknown server are left out.
    """
    checks = {}
    for side, found in events.items():
        tally = dict.fromkeys(
            ("own_serve_rallies", "serve_seen", "other_serve_rallies", "false_serve"), 0
        )
        tally["reception_seen"] = 0
        for index, rally in enumerate(rallies):
            team = team_on[side].get(rally["set"])
            if rally["server"] is None or team is None:
                continue
            serves = any(
                e["class"] == "serve"
                and rally["start_frame"] <= e["start_frame"] < rally["end_frame"]
                for e in found
            )
            if rally["server"] == team:
                tally["own_serve_rallies"] += 1
                tally["serve_seen"] += serves
            else:
                tally["other_serve_rallies"] += 1
                tally["false_serve"] += serves
                tally["reception_seen"] += any(
                    t["rally"] == index
                    and t["court_side"] == side
                    and t["skill"] == "reception"
                    and not t["inferred"]
                    for t in touches
                )
        checks[side] = tally
    return checks


def build_box_score_records(
    *,
    scoreboard: Path,
    detections: list[Path],
    balls: Path,
    rules: EventRules | dict[str, EventRules],
    skills: dict[str, set[str]] | None = None,
    team: str | None = None,
) -> dict:
    """Rallies and touches for a match from saved readings and detections (no database).

    `detections` are `match-detect` files, at most one per half of the court.
    """
    reading = json.loads(scoreboard.read_text(encoding="utf-8"))
    found = json.loads(balls.read_text(encoding="utf-8"))
    spans = {(c["start_frame"], c["end_frame"]): c["balls"] for c in found["clips"]}
    runs = {}
    for path in detections:
        run = json.loads(path.read_text(encoding="utf-8"))
        if not reading["video_sha256"] == run["video_sha256"] == found["video_sha256"]:
            raise ValueError("The scoreboard, detections and balls come from different videos.")
        if run["side"] in runs:
            raise ValueError(f"Two detection files for the {run['side']} half.")
        for clip in run["clips"]:
            clip["balls"] = spans[(clip["start_frame"], clip["end_frame"])]
        runs[run["side"]] = run
    fps = next(iter(runs.values()))["clips"][0]["fps"]
    rallies = match_rallies(reading, fps)
    touches, near = match_touches(
        rallies, {s: r["clips"] for s, r in runs.items()}, rules, skills, team
    )
    return {
        "video_sha256": reading["video_sha256"],
        "fps": fps,
        "team": team,
        "rallies": rallies,
        "touches": touches,
        "near": near,
        "sources": {
            "scoreboard": str(scoreboard),
            "detections": [str(p) for p in detections],
            "balls": str(balls),
            "action_models": {s: r["model_id"] for s, r in runs.items()},
            "ball_model": found["model_id"],
        },
    }


def import_box_score(
    session: Session,
    records: dict,
    *,
    home_team: str,
    away_team: str,
    competition: str | None,
    replace_match: UUID | None = None,
    organization_id: UUID | None = None,
) -> dict:
    """Store a new match with the model's rallies and touches (all unreviewed).

    With `replace_match`, the records go into that match instead, replacing its earlier
    machine records, and the match takes the given teams (and competition, if given); it
    is refused if any of its rallies or touches was reviewed or entered by a person,
    since those must never be lost to a rerun.
    """
    from volleyanalytics.models import LOCAL_ORGANIZATION_ID, Match, Team

    owner = organization_id or LOCAL_ORGANIZATION_ID
    if replace_match is not None:
        replaced = session.get(Match, replace_match)
        if replaced is not None:
            owner = replaced.organization_id

    def team(name: str) -> Team:
        found = session.scalar(select(Team).where(Team.organization_id == owner, Team.name == name))
        if found is None:
            found = Team(name=name, organization_id=owner)
            session.add(found)
            session.flush()
        return found

    fields = {
        "home_team_id": team(home_team).id,
        "away_team_id": team(away_team).id,
        "followed_side": SIDE.get(records.get("team")),
    }
    if replace_match is not None:
        return _replace_match_records(session, records, replace_match, fields, competition)
    match = Match(**fields, competition=competition, organization_id=owner)
    session.add(match)
    session.flush()
    return _store_records(session, records, match)


def _replace_match_records(
    session: Session, records: dict, match_id: UUID, fields: dict, competition: str | None
) -> dict:
    from volleyanalytics.models import Match, Rally, Touch

    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"No match with ID {match_id}.")
    for table in (Rally, Touch):
        kept = (table.review_status != "unreviewed") | (table.source == "human")
        if table is Touch:  # a corrected skill or a jersey number is a person's work too
            kept = (
                kept
                | Touch.model_skill.is_not(None)
                | Touch.checked_grade.is_not(None)
                | Touch.checked_at.is_not(None)
                | Touch.roster_id.is_not(None)
            )
        found = session.scalar(
            select(func.count()).select_from(table).where(table.match_id == match_id, kept)
        )
        if found:
            raise ValueError(
                f"Match {match_id} has reviewed or hand-entered {table.__tablename__}; "
                "import into a new match instead."
            )
    removed = {
        "touches": session.execute(delete(Touch).where(Touch.match_id == match_id)).rowcount,
        "rallies": session.execute(delete(Rally).where(Rally.match_id == match_id)).rowcount,
    }
    for field, value in fields.items():
        setattr(match, field, value)
    if competition is not None:
        match.competition = competition
    return {**_store_records(session, records, match), "replaced": removed}


def _store_records(session: Session, records: dict, match) -> dict:
    from volleyanalytics.models import Rally, Touch, Video

    video = session.scalar(
        select(Video).where(
            Video.organization_id == match.organization_id,
            Video.sha256 == records["video_sha256"],
        )
    )
    if video is not None:
        if video.match_id not in (None, match.id):
            raise ValueError("The video already belongs to another match.")
        video.match_id = match.id
    fps = records["fps"]
    stored = []
    for rally in records["rallies"]:
        row = Rally(
            match_id=match.id,
            video_id=video.id if video else None,
            set_number=rally["set"],
            rally_number=rally["number"],
            serving_side=SIDE[rally["server"]] if rally["server"] else None,
            winning_side=SIDE[rally["winner"]],
            start_sec=rally["start_frame"] / fps,
            end_sec=rally["end_frame"] / fps,
            source="scoreboard",
        )
        session.add(row)
        stored.append(row)
    session.flush()
    sequence: dict[int, int] = {}
    for touch in records["touches"]:
        sequence[touch["rally"]] = sequence.get(touch["rally"], 0) + 1
        session.add(
            Touch(
                match_id=match.id,
                rally_id=stored[touch["rally"]].id,
                sequence=sequence[touch["rally"]],
                side=SIDE[touch["team"]],
                skill=touch["skill"],
                grade=touch["grade"],
                video_sec=None if touch["frame"] is None else touch["frame"] / fps,
                source=touch["source"],
                confidence=touch["confidence"],
            )
        )
    session.flush()
    return {
        "match_id": str(match.id),
        "video_registered": video is not None,
        "rallies": len(stored),
        "touches": len(records["touches"]),
        "near_team_by_set": {str(k): v for k, v in records["near"]["by_set"].items()},
        "created_at": datetime.now(UTC).isoformat(),
    }


def summary(records: dict) -> dict:
    """Counts by set and skill, for a check before importing."""
    by_set: dict[int, dict] = {}
    for rally in records["rallies"]:
        entry = by_set.setdefault(rally["set"], {"home": 0, "guest": 0, "rallies": 0})
        entry[rally["winner"]] += 1
        entry["rallies"] += 1
    skills: dict[str, dict[str, int]] = {}
    for touch in records["touches"]:
        side = skills.setdefault(touch["court_side"], {})
        key = f"{touch['skill']} {touch['grade']}"
        side[key] = side.get(key, 0) + 1
    fps = records["fps"]
    return {
        "sets": {str(k): v for k, v in sorted(by_set.items())},
        "near_team_by_set": {str(k): v for k, v in records["near"]["by_set"].items()},
        "touches": len(records["touches"]),
        "inferred": sum(t["inferred"] for t in records["touches"]),
        "serves_from_scoreboard": sum(t["source"] == "scoreboard" for t in records["touches"]),
        "serve_checks": records["near"]["checks"],
        "skills": {side: dict(sorted(counts.items())) for side, counts in skills.items()},
        "first_rally": _clock(records["rallies"][0]["start_frame"], fps)
        if records["rallies"]
        else None,
    }
