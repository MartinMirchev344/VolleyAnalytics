"""Check the followed team's touches and name their players, on a local page.

The page plays each of the followed team's touches and, where the action model saw the
touch, zooms in on the player's box (see `showcase.touch_boxes`). The reviewer types the
jersey number. A number becomes the match's roster entry for that number (a player named
"#N" until given a name), and the touch's `roster_id` points at it, so the box score gets
per-player rows. A roster entry no touch or lineup uses any more is removed while it still
has its placeholder name and no libero mark, so a mistyped number leaves nothing behind.

Suggestions come from the rules of the game. A team keeps its server while it wins its
serves, and its serving turns go round its six players, so a serve gets the number of
another serve in the same turn, else of the turn six (twelve, ...) before or after it in
the set. A set gets the number that set most often in that set, once it is seen twice.
Nothing else is suggested.

The page also corrects the touches the model saw. A touch that was none of the followed
team's ball contacts (nobody touched the ball, say a block without contact; it was the
other team; or it is listed twice, as when a serve already known from the scoreboard is
seen as an attack) is rejected: it stays stored, out of the box score. A touch of the
wrong skill gets its skill, and the model's skill and grade are kept (`model_skill`,
`model_grade`). A serve is never corrected to or from: the scoreboard says who served.
A touch that did not decide the point can be graded (a poor dig, a perfect reception):
the grade is kept in `checked_grade` and the model's in `model_grade`. A touch the model
missed is added at the moment shown (a human touch with a time, in
time order); one added by mistake is removed. A reviewed rally keeps its reviewed call:
the decision is applied again after a change.

A touch changed here, or in a set marked as checked, records when a person checked it
(`checked_at`), and the box score counts it as reviewed. Taking a set's mark away clears
the record from all its touches.
"""

import json
from collections import Counter
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from volleyanalytics.boxscore import NEUTRAL
from volleyanalytics.models import Match, MatchRoster, Player, Rally, SetLineup, Touch, Video
from volleyanalytics.review import (
    LOSING,
    SCORING,
    ReviewHandler,
    _followed,
    decide,
    match_video,
    rallies,
    reviewed_call,
)

# A touch with a time plays from CLIP_BEFORE_SEC before it to CLIP_AFTER_SEC after, then
# stops on the touch. A serve known only from the scoreboard plays SERVE_FROM_SEC to
# SERVE_TO_SEC after the score last changed (the serve usually comes 8-17 s after it). A
# touch added in point review plays the last END_CLIP_SEC of the rally.
CLIP_BEFORE_SEC = 1.5
CLIP_AFTER_SEC = 1.0
SERVE_FROM_SEC = 5.0
SERVE_TO_SEC = 20.0
END_CLIP_SEC = 6.0
END_TAIL_SEC = 0.5
SERVER_CYCLE = 6  # serving turns go round six players
MIN_SETTER_SETS = 2
# Skills a touch the model saw can be corrected to (a serve comes from the scoreboard).
SKILLS = ("reception", "dig", "set", "attack", "block", "freeball")
# Grades a person gives a touch that did not decide the point; point review gives the rest.
GRADES = {
    "reception": ("perfect", "positive", "ok", "poor"),
    "set": ("good", "poor"),
    "dig": ("good", "poor"),
    "freeball": ("good", "poor"),
    "attack": ("in_play",),
    "block": ("touch",),
}


def placeholder(number: int) -> str:
    return f"#{number}"


def _jersey(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 99:
        raise ValueError("A jersey number must be a whole number from 0 to 99.")
    return value


def assign(session: Session, match_id: UUID, touch_id: UUID, number: int | None) -> None:
    """Give a followed-team touch to the player wearing `number`; None takes it away."""
    followed = _followed(session, match_id)
    touch = _our_touch(session, match_id, touch_id, followed)
    if number is None:
        touch.roster_id = None
    else:
        entry = _entry(session, match_id, followed, _jersey(number))
        if entry is None:
            owner = session.get(Match, match_id).organization_id
            player = Player(display_name=placeholder(number), organization_id=owner)
            session.add(player)
            session.flush()
            entry = MatchRoster(
                match_id=match_id, player_id=player.id, side=followed, jersey_number=number
            )
            session.add(entry)
            session.flush()
        touch.roster_id = entry.id
    touch.checked_at = datetime.now(UTC)
    session.flush()
    _drop_unused(session, match_id)


def correct(
    session: Session,
    match_id: UUID,
    touch_id: UUID,
    *,
    rejected: bool | None = None,
    skill: str | None = None,
    grade: str | None = None,
) -> None:
    """Reject a touch the model saw or bring it back, give it its right skill, or grade
    it (see the module notes); one change at a time."""
    followed = _followed(session, match_id)
    touch = _our_touch(session, match_id, touch_id, followed)
    added = touch.source == "human" and touch.video_sec is not None
    if touch.source != "model" and not (grade is not None and added):
        raise ValueError("Only touches the model saw are corrected here; use point review.")
    if [rejected, skill, grade].count(None) != 2:
        raise ValueError("Send one of rejected, skill or grade.")
    if grade is not None:
        allowed = list(GRADES.get(touch.skill, ()))
        if touch.review_status == "rejected":
            raise ValueError("Bring the touch back before grading it.")
        if touch.grade in SCORING + LOSING:
            raise ValueError("This touch decided the point: change that in point review.")
        if not allowed:
            raise ValueError(f"A {touch.skill}'s grade comes from the board or point review.")
        if grade not in allowed:
            raise ValueError(f"A {touch.skill} is graded one of {allowed}.")
    if rejected is not None and not isinstance(rejected, bool):
        raise ValueError("Rejected must be true or false.")
    if skill is not None:
        if (touch.model_skill or touch.skill) == "serve" or skill == "serve":
            raise ValueError(
                "A serve's skill does not change: the scoreboard says who served. "
                "Reject a touch that is a serve listed twice."
            )
        if skill not in SKILLS:
            raise ValueError(f"Skill must be one of {list(SKILLS)}.")
        if touch.review_status == "rejected":
            raise ValueError("Bring the touch back before correcting its skill.")
    rally = session.get(Rally, touch.rally_id)
    call = reviewed_call(session, rally, followed)

    if grade is not None:
        own = NEUTRAL[touch.skill] if added or touch.model_skill else touch.model_grade
        own = own or touch.grade  # what the touch has without a person's grade
        if grade == own:
            touch.checked_grade = None
            if touch.model_grade == grade and touch.model_skill is None:
                touch.model_grade = None
        else:
            if not added and touch.model_skill is None and touch.model_grade is None:
                touch.model_grade = touch.grade
            touch.checked_grade = grade
        touch.grade = grade
    elif rejected is not None:
        touch.checked_grade = None  # not our touch: its grade goes too
        if rejected and touch.model_skill is not None:  # no decided grade stays on it
            touch.grade = NEUTRAL[touch.skill]
        elif rejected and touch.model_grade is not None:
            touch.grade, touch.model_grade = touch.model_grade, None  # the model's grade
        touch.review_status = "rejected" if rejected else "unreviewed"
    elif skill == touch.model_skill:  # back to what the model saw
        touch.skill, touch.grade, touch.checked_grade = skill, touch.model_grade, None
        touch.model_skill = touch.model_grade = None
    elif skill != touch.skill:
        touch.checked_grade = None  # the grade was for the other skill
        if touch.model_skill is None:
            touch.model_skill, touch.model_grade = touch.skill, touch.model_grade or touch.grade
        touch.skill, touch.grade = skill, NEUTRAL[skill]
    touch.checked_at = datetime.now(UTC)
    session.flush()
    if call is not None:
        decide(session, match_id, rally.id, call)


def add_touch(
    session: Session, match_id: UUID, rally_id: UUID, skill: str, video_sec: float
) -> UUID:
    """Add a ball contact of the followed team that the model missed, at `video_sec`."""
    followed = _followed(session, match_id)
    rally = session.get(Rally, rally_id)
    if rally is None or rally.match_id != match_id:
        raise ValueError(f"No rally {rally_id} in match {match_id}.")
    if skill not in SKILLS:
        raise ValueError(f"Skill must be one of {list(SKILLS)}; the scoreboard gives serves.")
    if isinstance(video_sec, bool) or not isinstance(video_sec, int | float):
        raise ValueError("The time must be a number of seconds.")
    start, end = rally.start_sec or 0.0, rally.end_sec
    if not isfinite(video_sec) or video_sec < start or (end is not None and video_sec > end):
        raise ValueError("The time must fall inside the rally.")
    call = reviewed_call(session, rally, followed)
    touches = session.scalars(
        select(Touch).where(Touch.rally_id == rally.id).order_by(Touch.sequence)
    ).all()
    # Before the first touch timed after it, else before the touches a decision added.
    later = [t.sequence for t in touches if t.video_sec is not None and t.video_sec > video_sec]
    added = [t.sequence for t in touches if t.source == "human" and t.video_sec is None]
    position = (later or added or [max((t.sequence for t in touches), default=0) + 1])[0]
    for touch in reversed(touches):  # one at a time, so no two share a sequence
        if touch.sequence >= position:
            touch.sequence += 1
            session.flush()
    touch = Touch(
        match_id=match_id,
        rally_id=rally.id,
        sequence=position,
        side=followed,
        skill=skill,
        grade=NEUTRAL[skill],
        video_sec=float(video_sec),
        source="human",
        review_status="unreviewed",
        checked_at=datetime.now(UTC),
    )
    session.add(touch)
    session.flush()
    if call is not None:
        decide(session, match_id, rally.id, call)
    return touch.id


def remove_touch(session: Session, match_id: UUID, touch_id: UUID) -> None:
    """Remove a touch added on this page (a human touch with a time)."""
    followed = _followed(session, match_id)
    touch = _our_touch(session, match_id, touch_id, followed)
    if touch.source != "human" or touch.video_sec is None:
        raise ValueError("Only touches added on this page can be removed; reject the others.")
    rally = session.get(Rally, touch.rally_id)
    call = reviewed_call(session, rally, followed)
    session.delete(touch)
    session.flush()
    _drop_unused(session, match_id)
    if call is not None:
        decide(session, match_id, rally.id, call)


def check_set(session: Session, match_id: UUID, set_number: int, checked: bool) -> None:
    """Record that a person checked every followed-team touch of a set, or clear it."""
    followed = _followed(session, match_id)
    if isinstance(set_number, bool) or not isinstance(set_number, int):
        raise ValueError("The set must be a number.")
    if not isinstance(checked, bool):
        raise ValueError("Send checked as true or false.")
    in_set = select(Rally.id).where(Rally.match_id == match_id, Rally.set_number == set_number)
    found = session.scalars(
        select(Touch).where(
            Touch.match_id == match_id, Touch.side == followed, Touch.rally_id.in_(in_set)
        )
    ).all()
    if not found:
        raise ValueError(f"Set {set_number} has no touches of the followed team.")
    now = datetime.now(UTC) if checked else None
    for touch in found:
        touch.checked_at = now
    session.flush()


def _our_touch(session: Session, match_id: UUID, touch_id: UUID, followed: str) -> Touch:
    touch = session.get(Touch, touch_id)
    if touch is None or touch.match_id != match_id or touch.side != followed:
        raise ValueError(f"No touch {touch_id} of the followed team in match {match_id}.")
    return touch


def update_player(
    session: Session,
    match_id: UUID,
    number: int,
    name: str | None = None,
    libero: bool | None = None,
) -> None:
    """Name the followed team's player wearing `number` (blank for "#N"), or mark a libero."""
    followed = _followed(session, match_id)
    entry = _entry(session, match_id, followed, _jersey(number))
    if entry is None:
        raise ValueError(f"No #{number} on the roster yet; give a touch that number first.")
    if name is not None:
        if not isinstance(name, str):
            raise ValueError("A name must be text.")
        name = " ".join(name.split())
        if len(name) > 200:
            raise ValueError("A name is at most 200 characters.")
        session.get(Player, entry.player_id).display_name = name or placeholder(number)
    if libero is not None:
        if not isinstance(libero, bool):
            raise ValueError("Libero must be true or false.")
        entry.is_libero = libero
    session.flush()
    _drop_unused(session, match_id)


def _entry(session: Session, match_id: UUID, side: str, number: int) -> MatchRoster | None:
    return session.scalar(
        select(MatchRoster).where(
            MatchRoster.match_id == match_id,
            MatchRoster.side == side,
            MatchRoster.jersey_number == number,
        )
    )


def _drop_unused(session: Session, match_id: UUID) -> None:
    used = select(Touch.roster_id).where(Touch.roster_id.is_not(None))
    lined = select(SetLineup.roster_id)
    unused = session.scalars(
        select(MatchRoster).where(
            MatchRoster.match_id == match_id,
            MatchRoster.id.not_in(used),
            MatchRoster.id.not_in(lined),
            MatchRoster.is_libero.is_(False),
        )
    ).all()
    for entry in unused:
        player = session.get(Player, entry.player_id)
        if player.display_name != placeholder(entry.jersey_number):
            continue
        session.delete(entry)
        session.flush()
        others = select(func.count()).where(MatchRoster.player_id == player.id)
        if session.scalar(others) == 0:
            session.delete(player)
    session.flush()


def clip(touch: dict, rally: dict) -> dict:
    """Where the page plays a touch: from `start` to `end`, then it stops on `at`."""
    if touch["video_sec"] is not None:
        at = touch["video_sec"]
        return {"start": max(at - CLIP_BEFORE_SEC, 0.0), "end": at + CLIP_AFTER_SEC, "at": at}
    start, end = rally["start_sec"] or 0.0, rally["end_sec"]
    if touch["skill"] == "serve" or end is None:
        last = start + SERVE_TO_SEC if end is None else min(start + SERVE_TO_SEC, end)
        return {"start": start + SERVE_FROM_SEC, "end": last, "at": None}
    return {"start": max(end - END_CLIP_SEC, start, 0.0), "end": end + END_TAIL_SEC, "at": None}


def serving_turns(listed: list[dict], followed: str, served: set[str]) -> dict[str, tuple]:
    """Each rally the followed team served -> (set, its serving turn in the set).

    `listed` are rallies in order (see `review.rallies`); `served` are the rallies where the
    followed team has a serve touch. A rally's server is read from the board, else from
    the serve touch, else it is the winner of the rally before.
    """
    turns, count, before = {}, Counter(), None
    for rally in listed:
        if before is not None and before[0]["set"] != rally["set"]:
            before = None
        side = rally["serving_side"]
        if side is None and rally["id"] in served:
            side = followed
        if side is None and before is not None:
            side = before[0]["winning_side"]
        if side == followed:
            if before is None or before[1] != followed:
                count[rally["set"]] += 1
            turns[rally["id"]] = (rally["set"], count[rally["set"]])
        before = (rally, side)
    return turns


def suggest(touches: list[dict], turns: dict[str, tuple]) -> None:
    """Set each touch's `suggestion` and `why` from the numbers already given (see the
    module notes). Touches are dicts with id, rally_id, set, skill and jersey."""
    serves: dict[tuple, list[dict]] = {}
    setters: dict[int, Counter] = {}
    for touch in touches:
        if touch["skill"] == "serve" and touch["rally_id"] in turns:
            serves.setdefault(turns[touch["rally_id"]], []).append(touch)
        if touch["skill"] == "set" and touch["jersey"] is not None:
            setters.setdefault(touch["set"], Counter())[touch["jersey"]] += 1
    for touch in touches:
        touch["suggestion"] = touch["why"] = None
        if touch["skill"] == "serve" and touch["rally_id"] in turns:
            number, turn = turns[touch["rally_id"]]
            for offset in _turn_offsets(serves, number, turn):
                given = [
                    other["jersey"]
                    for other in serves.get((number, turn + offset), [])
                    if other is not touch and other["jersey"] is not None
                ]
                if given:
                    touch["suggestion"] = Counter(given).most_common(1)[0][0]
                    when = "later" if offset > 0 else "earlier"
                    touch["why"] = (
                        "same serving turn"
                        if offset == 0
                        else f"same server as {abs(offset)} serving turns {when}"
                    )
                    break
        elif touch["skill"] == "set":
            seen = Counter(setters.get(touch["set"], Counter()))
            if touch["jersey"] is not None:
                seen[touch["jersey"]] -= 1
            common = seen.most_common(1)
            if common and common[0][1] >= MIN_SETTER_SETS:
                touch["suggestion"], touch["why"] = common[0][0], "usual setter in this set"


def _turn_offsets(serves: dict[tuple, list], number: int, turn: int) -> list[int]:
    last = max((t for s, t in serves if s == number), default=turn)
    offsets = [0]
    for k in range(SERVER_CYCLE, max(last, turn) + SERVER_CYCLE, SERVER_CYCLE):
        offsets += [-k, k]
    return offsets


def touches(session: Session, match_id: UUID) -> dict:
    """The followed team's touches in rally order, with clips, numbers and suggestions."""
    followed = _followed(session, match_id)
    listed = rallies(session, match_id)
    by_id = {r["id"]: r for r in listed["rallies"]}
    video = session.scalar(select(Video).where(Video.match_id == match_id))
    rows = session.execute(
        select(Touch, MatchRoster.jersey_number)
        .outerjoin(MatchRoster, MatchRoster.id == Touch.roster_id)
        .where(Touch.match_id == match_id, Touch.side == followed)
    ).all()
    found = []
    for touch, jersey in rows:
        rally = by_id.get(str(touch.rally_id))
        if rally is None:  # a rejected rally
            continue
        entry = {
            "id": str(touch.id),
            "rally_id": rally["id"],
            "set": rally["set"],
            "rally": rally["number"],
            "score": rally["score"],
            "rally_start_sec": rally["start_sec"],
            "rally_end_sec": rally["end_sec"],
            "sequence": touch.sequence,
            "skill": touch.skill,
            "model_skill": touch.model_skill,
            "grade": touch.grade,
            "model_grade": touch.model_grade,
            "checked_grade": touch.checked_grade,
            "source": touch.source,
            "confidence": touch.confidence,
            "video_sec": touch.video_sec,
            "rejected": touch.review_status == "rejected",
            "checked_by_person": touch.checked_at is not None,
            "jersey": jersey,
        }
        entry["clip"] = clip(entry, rally)
        found.append(entry)
    found.sort(key=lambda t: (t["set"], t["rally"], t["sequence"]))
    live = [t for t in found if not t["rejected"]]
    served = {t["rally_id"] for t in live if t["skill"] == "serve"}
    for touch in found:
        touch["suggestion"] = touch["why"] = None
    suggest(live, serving_turns(listed["rallies"], followed, served))

    counts = Counter(t["jersey"] for t in live if t["jersey"] is not None)
    roster = session.execute(
        select(MatchRoster.jersey_number, MatchRoster.is_libero, Player.display_name)
        .join(Player, Player.id == MatchRoster.player_id)
        .where(MatchRoster.match_id == match_id, MatchRoster.side == followed)
        .order_by(MatchRoster.jersey_number)
    ).all()
    return {
        "match_id": str(match_id),
        "teams": listed["teams"],
        "followed_side": followed,
        "fps": video.fps if video else None,
        "touches": found,
        "checked": len(live),
        "named": sum(counts.values()),
        # A set is checked once every touch it keeps has been checked by a person.
        "sets": [
            {
                "set": number,
                "checked": all(t["checked_by_person"] for t in live if t["set"] == number),
            }
            for number in sorted({t["set"] for t in found})
        ],
        "roster": [
            {
                "jersey_number": number,
                "name": None if name == placeholder(number) else name,
                "libero": libero,
                "touches": counts[number],
            }
            for number, libero, name in roster
        ],
    }


def checks(session: Session, match_id: UUID) -> dict:
    """How the model's touches of the followed team fared in a person's checks.

    Every touch the model saw was checked here: a rejected one was none of the team's ball
    contacts, one with `model_skill` had another skill, the rest were right. Touches the
    importer inferred from the rally's order (a reception placed before the set that
    follows it, with no detection and so no confidence) are counted apart: they measure
    the rule, not the model. Serves the model missed come from the scoreboard. The team's
    touches that decided a point are all known (point review added those the model
    missed), so the model's recall is measured on them; the touches added on this page
    are listed, but other misses went unrecorded.
    A deciding touch counts as seen when the model detected it with its skill (an inferred
    touch was not seen), and as graded right when it also had the reviewed grade.
    """
    followed = _followed(session, match_id)
    rows = session.execute(
        select(Rally.set_number, Touch)
        .join(Rally, Rally.id == Touch.rally_id)
        .where(
            Touch.match_id == match_id,
            Touch.side == followed,
            Rally.review_status != "rejected",
        )
    ).all()
    by_skill: dict[str, Counter] = {}
    inferred: dict[str, Counter] = {}
    by_set: dict[int, Counter] = {}
    corrected: dict[str, Counter] = {}
    serves: dict[int, Counter] = {}
    deciding: dict[str, Counter] = {}
    added = {"on_page": Counter(), "in_point_review": Counter()}
    for set_number, touch in rows:
        kept = touch.review_status != "rejected"
        seen = touch.source == "model" and touch.confidence is not None
        skill = touch.model_skill or touch.skill
        outcome = "rejected" if not kept else "other_skill" if touch.model_skill else "right"
        if seen:
            by_skill.setdefault(skill, Counter())[outcome] += 1
            by_set.setdefault(set_number, Counter())[outcome] += 1
            if kept and touch.model_skill:
                corrected.setdefault(skill, Counter())[touch.skill] += 1
        elif touch.source == "model" and touch.video_sec is not None:
            inferred.setdefault(skill, Counter())[outcome] += 1
        elif touch.source == "human" and touch.skill != "fault":  # a fault is no contact
            added["on_page" if touch.video_sec is not None else "in_point_review"][touch.skill] += 1
        if not kept:
            continue
        if touch.skill == "serve":
            by_model = seen
            serves.setdefault(set_number, Counter())["model" if by_model else "not"] += 1
        if touch.grade in SCORING + LOSING and touch.skill != "fault":
            entry = deciding.setdefault(touch.skill, Counter())
            entry["total"] += 1
            if seen and touch.model_skill is None:
                entry["seen"] += 1
                entry["graded_right"] += touch.model_grade is None

    def rates(counts: Counter) -> dict:
        total = counts.total()
        kept = total - counts["rejected"]
        return {
            "touches": total,
            "rejected": counts["rejected"],
            "other_skill": counts["other_skill"],
            "real_touch": round(kept / total, 3) if total else None,
            "right_skill": round(counts["right"] / total, 3) if total else None,
        }

    def found(counts: Counter) -> dict:
        return {"by_model": counts["model"], "of": counts.total()}

    def recall(counts: Counter) -> dict:
        return {key: counts[key] for key in ("total", "seen", "graded_right")}

    order = [s for s in ("serve", *SKILLS) if s in by_skill or s in deciding or s in inferred]
    return {
        "model_touches": {
            **{skill: rates(by_skill[skill]) for skill in order if skill in by_skill},
            "all": rates(sum(by_skill.values(), Counter())),
        },
        "model_touches_by_set": {str(n): rates(c) for n, c in sorted(by_set.items())},
        "inferred_touches": {skill: rates(inferred[skill]) for skill in order if skill in inferred},
        "corrected_to": {skill: dict(corrected[skill]) for skill in order if skill in corrected},
        "serves": {
            **{str(n): found(c) for n, c in sorted(serves.items())},
            "all": found(sum(serves.values(), Counter())),
        },
        "deciding_touches": {
            **{skill: recall(deciding[skill]) for skill in order if skill in deciding},
            "all": recall(sum(deciding.values(), Counter())),
        },
        "added": {where: dict(sorted(counts.items())) for where, counts in added.items()},
    }


def player_boxes(
    session: Session, match_id: UUID, detections: list[Path], skip_other_videos: bool = False
) -> dict[str, dict]:
    """Each followed-team touch's player box by frame, from saved action detections.
    Files made from another video are refused, or with `skip_other_videos` left out."""
    from volleyanalytics.actions import SKILL_TO_CLASS
    from volleyanalytics.provenance import load_json
    from volleyanalytics.showcase import touch_boxes

    followed = _followed(session, match_id)
    video = session.scalar(select(Video).where(Video.match_id == match_id))
    if video is None:
        raise ValueError(f"Match {match_id} has no registered video.")
    saved = []
    for path in detections:
        file = load_json(path)
        if file.get("video_sha256") == video.sha256:
            saved.append(file)
        elif not skip_other_videos:
            raise ValueError(f"{path} was made from a different video.")
    rows = session.scalars(
        select(Touch).where(
            Touch.match_id == match_id,
            Touch.side == followed,
            Touch.confidence.is_not(None),
            Touch.video_sec.is_not(None),
            func.coalesce(Touch.model_skill, Touch.skill).in_(SKILL_TO_CLASS),
        )
    ).all()
    asked = [
        {
            "sequence": n,
            "skill": t.model_skill or t.skill,  # the class the model saw
            "confidence": t.confidence,
            "video_sec": t.video_sec,
        }
        for n, t in enumerate(rows)
    ]
    return {
        str(rows[n].id): {
            "half": found["half"],
            "boxes": {str(frame): box for frame, box in sorted(found["boxes"].items())},
        }
        for n, found in touch_boxes(asked, saved, video.fps).items()
    }


PAGE = Path(__file__).with_name("jerseys.html")


class JerseyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, sessions: sessionmaker, match_id: UUID, video: Path, boxes: dict):
        super().__init__(address, JerseyHandler)
        self.sessions, self.match_id, self.video, self.boxes = sessions, match_id, video, boxes


class JerseyHandler(ReviewHandler):
    """Serves this page; the video and the JSON replies work as in point review."""

    server: JerseyServer

    def do_GET(self):  # noqa: N802
        if self.path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/touches":
            self._listing()
        elif self.path == "/api/boxes":
            self._json(HTTPStatus.OK, self.server.boxes)
        elif self.path == "/video":
            self._video()
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self):  # noqa: N802
        # Only JSON, as in point review: another site cannot send it without a preflight.
        paths = (
            "/api/jersey",
            "/api/player",
            "/api/touch",
            "/api/add",
            "/api/remove",
            "/api/check",
        )
        if self.path not in paths or not self.headers.get("Content-Type", "").startswith(
            "application/json"
        ):
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if not isinstance(body, dict):
                raise ValueError("Send a JSON object.")
            match_id = self.server.match_id
            with self.server.sessions.begin() as session:
                if self.path == "/api/jersey":
                    assign(session, match_id, UUID(body["touch_id"]), body["jersey_number"])
                elif self.path == "/api/add":
                    add_touch(
                        session,
                        match_id,
                        UUID(body["rally_id"]),
                        body["skill"],
                        body["video_sec"],
                    )
                elif self.path == "/api/remove":
                    remove_touch(session, match_id, UUID(body["touch_id"]))
                elif self.path == "/api/check":
                    check_set(session, match_id, body["set"], body["checked"])
                elif self.path == "/api/touch":
                    correct(
                        session,
                        match_id,
                        UUID(body["touch_id"]),
                        rejected=body.get("rejected"),
                        skill=body.get("skill"),
                        grade=body.get("grade"),
                    )
                else:
                    update_player(
                        session,
                        match_id,
                        body["jersey_number"],
                        body.get("name"),
                        body.get("libero"),
                    )
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        self._listing()

    def _listing(self):
        try:
            with self.server.sessions() as session:
                self._json(HTTPStatus.OK, touches(session, self.server.match_id))
        except ValueError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})


def serve_jerseys(match_id: UUID, port: int, detections: list[Path]) -> int:
    """Serve the jersey-number page on this computer only until Ctrl+C."""
    from sqlalchemy import create_engine

    from volleyanalytics.db import database_url

    engine = create_engine(database_url(), connect_args={"connect_timeout": 5})
    sessions = sessionmaker(engine)
    try:
        with sessions() as session:
            _followed(session, match_id)
            video = match_video(session, match_id)
            boxes = player_boxes(session, match_id, detections)
        server = JerseyServer(("127.0.0.1", port), sessions, match_id, video, boxes)
        print(
            f"Jersey numbers: http://127.0.0.1:{port} (Ctrl+C to stop);"
            f" {len(boxes)} touches have a player box",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        engine.dispose()
    return 0
