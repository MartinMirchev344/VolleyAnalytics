"""Review how each point was won, for a match that follows one team.

The reviewer watches the end of each rally and picks how the point was won, seen from
the followed team: when it won, by its ace, kill or block, or by an opponent error; when
it lost, by one of its own errors or by the opponent's play. The scoreboard already
gives the winner, so only that choice is asked.

A decision is stored on the followed team's touches, so the box score keeps coming from
graded touches: the touch that decided the point gets the decided grade (a touch is
added when the model never saw it), and any other deciding grade the model gave is made
neutral. A changed model touch keeps its own grade in `model_grade`, so how often the
model called the point right can be measured. Deciding again first restores what the
model said; no decision (`None`) restores it and marks the rally unreviewed.

Touches a person checked on the jersey page stay checked: a rejected touch (no touch,
the other team's, or listed twice) takes no part, a touch whose skill was corrected
keeps its skill (and the model's grade in `model_grade`), a grade a person gave
(`checked_grade`) is where a decision starts, and a touch a person added there (a human
touch with a time) is kept like a model touch. A touch an earlier
decision added (a human touch without a time) is reused when the same decision needs
it again, so its jersey number stays. The model's call still reads what the model said,
rejected touches and model skills included.
"""

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from volleyanalytics.boxscore import NEUTRAL, SIDE
from volleyanalytics.models import Match, Rally, Team, Touch

# How the followed team won or lost a point, and the touch that decided it.
WON = {
    "ace": ("serve", "ace"),
    "kill": ("attack", "kill"),
    "block": ("block", "point"),
    "their_error": None,
}
LOST = {
    "serve_error": ("serve", "error"),
    "reception_error": ("reception", "error"),
    "attack_error": ("attack", "error"),
    "blocked": ("attack", "blocked"),
    "other_error": ("fault", "error"),
    "their_play": None,
}
SCORING = ("ace", "kill", "point")
LOSING = ("error", "blocked")
# The clip starts this long before the followed team's last touch the model saw, or this
# long before the score changed when it saw none.
LEAD_SEC = 2.0
NO_TOUCH_SEC = 8.0
PAIR_SEC = 2.0  # a fresh rally is a stored one if their score changes are this close


def options(rally: Rally, followed: str) -> list[str]:
    """Decisions that fit the rally: only the serving team can ace or miss a serve."""
    serving = rally.serving_side
    ours, theirs = serving in (None, followed), serving in (None, _other(followed))
    if rally.winning_side == followed:
        return [d for d in WON if d != "ace" or ours]
    return [d for d in LOST if (d != "serve_error" or ours) and (d != "reception_error" or theirs)]


def point_call(touches: list[tuple[str, str, str]], winner: str, followed: str) -> str:
    """How the point was won, from (side, skill, grade) touches in rally order."""
    ours = [(skill, grade) for side, skill, grade in touches if side == followed]
    if winner == followed:
        scoring = [touch for touch in ours if touch[1] in SCORING]
        found = {value: name for name, value in WON.items() if value}
        return found[scoring[-1]] if scoring else "their_error"
    errors = [touch for touch in ours if touch[1] in LOSING]
    found = {value: name for name, value in LOST.items() if value}
    return found.get(errors[-1], "other_error") if errors else "their_play"


def model_view(touches: list[Touch]) -> list[tuple[str, str, str]]:
    """The touches as the model left them: its own skills and grades, rejected touches
    included, without touches people added."""
    return [
        (t.side, t.model_skill or t.skill, t.model_grade or t.grade)
        for t in touches
        if t.source != "human"
    ]


def reviewed_call(session: Session, rally: Rally, followed: str) -> str | None:
    """How a reviewed rally's point was won, from its touches; None if not reviewed."""
    if rally.review_status not in ("confirmed", "corrected") or rally.winning_side is None:
        return None
    kept = session.scalars(
        select(Touch)
        .where(Touch.rally_id == rally.id, Touch.review_status != "rejected")
        .order_by(Touch.sequence)
    ).all()
    return point_call([(t.side, t.skill, t.grade) for t in kept], rally.winning_side, followed)


def _other(side: str) -> str:
    return "away" if side == "home" else "home"


def _followed(session: Session, match_id: UUID) -> str:
    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"No match with ID {match_id}.")
    if match.followed_side is None:
        raise ValueError("The match follows no single team; import it with --team to review.")
    return match.followed_side


def decide(session: Session, match_id: UUID, rally_id: UUID, decision: str | None) -> None:
    """Store how a rally's point was won (see the module notes); None undoes a review."""
    followed = _followed(session, match_id)
    rally = session.get(Rally, rally_id)
    if rally is None or rally.match_id != match_id:
        raise ValueError(f"No rally {rally_id} in match {match_id}.")
    if rally.winning_side is None:
        raise ValueError("The rally has no winner to explain.")
    allowed = options(rally, followed)
    if decision is not None and decision not in allowed:
        raise ValueError(f"Decision must be one of {allowed} for this rally.")
    touches = session.scalars(
        select(Touch).where(Touch.rally_id == rally.id).order_by(Touch.sequence)
    ).all()
    ours, added = [], []
    for touch in touches:  # back to what the model said, as the touches were checked
        if touch.side != followed or touch.review_status == "rejected":
            continue
        if touch.source == "human" and touch.video_sec is None:
            added.append(touch)  # an earlier decision's: reused below if wanted again
            continue
        if touch.checked_grade is not None:  # a person's grade (model_grade keeps the model's)
            touch.grade = touch.checked_grade
        elif touch.model_skill is not None:  # the model's grade belongs to the model's skill
            touch.grade = NEUTRAL[touch.skill]
        elif touch.model_grade is not None:
            touch.grade, touch.model_grade = touch.model_grade, None
        touch.review_status = "unreviewed"
        ours.append(touch)
    session.flush()
    if decision is None:
        for touch in added:
            session.delete(touch)
        rally.review_status = "unreviewed"
        session.flush()
        return

    wanted = (WON | LOST)[decision]
    keep = None
    if wanted is not None:
        same = [touch for touch in ours if touch.skill == wanted[0]]
        keep = same[-1] if same else None
    for touch in ours:
        if touch is not keep and touch.grade in SCORING + LOSING:
            _regrade(touch, NEUTRAL[touch.skill])
    if wanted is not None:
        again = next((t for t in added if t.skill == wanted[0]), None)
        if keep is None and again is not None:  # the same touch, keeping its player
            added.remove(again)
            again.grade, again.review_status = wanted[1], "confirmed"
        elif keep is None:
            remaining = session.scalars(
                select(Touch.sequence).where(Touch.rally_id == rally.id)
            ).all()
            session.add(
                Touch(
                    match_id=match_id,
                    rally_id=rally.id,
                    sequence=max(remaining, default=0) + 1,
                    side=followed,
                    skill=wanted[0],
                    grade=wanted[1],
                    source="human",
                    review_status="confirmed",
                )
            )
        elif keep.grade == wanted[1]:
            keep.review_status = "confirmed"
        else:
            _regrade(keep, wanted[1])
    for touch in added:
        session.delete(touch)
    rally.review_status = "confirmed"
    session.flush()


def _regrade(touch: Touch, grade: str) -> None:
    if touch.model_skill is None and touch.checked_grade is None:  # else it is kept already
        touch.model_grade = touch.grade
    touch.grade, touch.review_status = grade, "corrected"


def rallies(session: Session, match_id: UUID) -> dict:
    """Every rally with its score, clip, the model's call and the reviewed call."""
    followed = _followed(session, match_id)
    match = session.get(Match, match_id)
    names = {
        "home": session.get(Team, match.home_team_id).name,
        "away": session.get(Team, match.away_team_id).name,
    }
    rows = session.scalars(
        select(Rally)
        .where(Rally.match_id == match_id, Rally.review_status != "rejected")
        .order_by(Rally.set_number, Rally.rally_number)
    ).all()
    touches: dict[UUID, list[Touch]] = {}
    for touch in session.scalars(
        select(Touch).where(Touch.match_id == match_id).order_by(Touch.sequence)
    ):
        touches.setdefault(touch.rally_id, []).append(touch)
    listed, score = [], {}
    for rally in rows:
        points = score.setdefault(rally.set_number, {"home": 0, "away": 0})
        if rally.winning_side:
            points[rally.winning_side] += 1
        found = touches.get(rally.id, [])
        kept = [t for t in found if t.review_status != "rejected"]
        reviewed = rally.review_status in ("confirmed", "corrected")
        entry = {
            "id": str(rally.id),
            "set": rally.set_number,
            "number": rally.rally_number,
            "score": dict(points),
            "serving_side": rally.serving_side,
            "winning_side": rally.winning_side,
            "start_sec": rally.start_sec,
            "end_sec": rally.end_sec,
            "options": [],
            "model_call": None,
            "call": None,
            "reviewed": reviewed,
        }
        if rally.winning_side and rally.end_sec is not None:
            seen = [t.video_sec for t in kept if t.side == followed and t.video_sec is not None]
            start = seen[-1] - LEAD_SEC if seen else rally.end_sec - NO_TOUCH_SEC
            view = [(t.side, t.skill, t.grade) for t in kept]
            entry |= {
                "clip_start_sec": max(start, rally.start_sec or 0.0, 0.0),
                "options": options(rally, followed),
                "model_call": point_call(model_view(found), rally.winning_side, followed),
                "call": point_call(view, rally.winning_side, followed) if reviewed else None,
            }
        listed.append(entry)
    return {
        "match_id": str(match_id),
        "teams": names,
        "followed_side": followed,
        "rallies": listed,
        "agreement": agreement(listed),
    }


def agreement(listed: list[dict]) -> dict:
    """How often the model's call matched the reviewed call, with the mix-ups."""
    done = [r for r in listed if r["reviewed"] and r["call"]]
    mixups: dict[str, dict[str, int]] = {}
    for rally in done:
        if rally["call"] != rally["model_call"]:
            row = mixups.setdefault(rally["model_call"], {})
            row[rally["call"]] = row.get(rally["call"], 0) + 1
    return {
        "reviewed": len(done),
        "total": sum(1 for r in listed if r["options"]),
        "agreed": sum(1 for r in done if r["call"] == r["model_call"]),
        "model_call_to_reviewed_call": mixups,
    }


def check_calls(session: Session, match_id: UUID, records: dict) -> dict:
    """How often fresh model records (from `build_box_score_records`) call the reviewed
    points of a match right, to measure a rule or model change without touching the
    reviews. Rallies are paired by set and by when the score changed, within PAIR_SEC:
    two readings of the board can place a change a sample or two apart."""
    followed = _followed(session, match_id)
    if SIDE.get(records.get("team")) != followed:
        raise ValueError("Build the records with --team for the team the match follows.")
    fps = records["fps"]
    fresh = []
    for index, rally in enumerate(records["rallies"]):
        seen = [
            (SIDE[t["team"]], t["skill"], t["grade"])
            for t in records["touches"]
            if t["rally"] == index
        ]
        call = point_call(seen, SIDE[rally["winner"]], followed)
        fresh.append((rally["set"], rally["end_frame"] / fps, call))
    reviewed = [r for r in rallies(session, match_id)["rallies"] if r["reviewed"] and r["call"]]
    paired, used = [], set()
    for rally in reviewed:
        near = [
            (abs(end - rally["end_sec"]), index)
            for index, (number, end, _) in enumerate(fresh)
            if number == rally["set"]
            and index not in used
            and abs(end - rally["end_sec"]) <= PAIR_SEC
        ]
        if near:
            index = min(near)[1]
            used.add(index)
            paired.append({**rally, "model_call": fresh[index][2]})
    by_set: dict[str, dict[str, int]] = {}
    for rally in paired:
        tally = by_set.setdefault(str(rally["set"]), {"compared": 0, "agreed": 0})
        tally["compared"] += 1
        tally["agreed"] += rally["call"] == rally["model_call"]
    found = agreement(paired)
    return {
        "reviewed": len(reviewed),
        "compared": len(paired),
        "agreed": found["agreed"],
        "by_set": by_set,
        "model_call_to_reviewed_call": found["model_call_to_reviewed_call"],
    }


PAGE = Path(__file__).with_name("review.html")
CHUNK = 1 << 20
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, sessions: sessionmaker, match_id: UUID, video: Path):
        super().__init__(address, ReviewHandler)
        self.sessions, self.match_id, self.video = sessions, match_id, video


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, format, *args):  # noqa: A002 - quiet; errors go back as JSON
        pass

    def do_GET(self):  # noqa: N802
        if self.path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/rallies":
            try:
                with self.server.sessions() as session:
                    self._json(HTTPStatus.OK, rallies(session, self.server.match_id))
            except ValueError as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        elif self.path == "/video":
            self._video()
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self):  # noqa: N802
        # Only JSON: a page on another site cannot send that here without a preflight,
        # which this server never answers.
        if self.path != "/api/decide" or not self.headers.get("Content-Type", "").startswith(
            "application/json"
        ):
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with self.server.sessions.begin() as session:
                decide(session, self.server.match_id, UUID(body["rally_id"]), body["decision"])
            with self.server.sessions() as session:
                self._json(HTTPStatus.OK, rallies(session, self.server.match_id))
        except (ValueError, KeyError, TypeError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def _video(self):
        size = self.server.video.stat().st_size
        start, end = 0, size - 1
        found = RANGE.match(self.headers.get("Range", ""))
        if found and (found[1] or found[2]):
            if found[1]:
                start = int(found[1])
                end = min(int(found[2]), size - 1) if found[2] else size - 1
            else:  # the last N bytes
                start = max(size - int(found[2]), 0)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        kind = mimetypes.guess_type(self.server.video.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        try:
            with self.server.video.open("rb") as file:
                file.seek(start)
                left = end - start + 1
                while left > 0 and (data := file.read(min(CHUNK, left))):
                    self.wfile.write(data)
                    left -= len(data)
        except (ConnectionError, OSError):
            pass  # the browser seeks by dropping the connection

    def _json(self, status: HTTPStatus, value: dict):
        self._send(status, json.dumps(value).encode(), "application/json")

    def _send(self, status: HTTPStatus, body: bytes, kind: str):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def match_video(session: Session, match_id: UUID) -> Path:
    from volleyanalytics.models import Video
    from volleyanalytics.storage import LocalStorage

    video = session.scalar(select(Video).where(Video.match_id == match_id))
    if video is None:
        raise ValueError(f"Match {match_id} has no registered video.")
    path = LocalStorage.from_environment().path(video.storage_key)
    if not path.is_file():
        raise ValueError(f"The match video is missing from storage: {video.storage_key}")
    return path


def serve_review(match_id: UUID, port: int) -> int:
    """Serve the review page on this computer only until Ctrl+C."""
    from sqlalchemy import create_engine

    from volleyanalytics.db import database_url

    engine = create_engine(database_url(), connect_args={"connect_timeout": 5})
    sessions = sessionmaker(engine)
    try:
        with sessions() as session:
            _followed(session, match_id)
            video = match_video(session, match_id)
        server = ReviewServer(("127.0.0.1", port), sessions, match_id, video)
        print(f"Point review: http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        engine.dispose()
    return 0
