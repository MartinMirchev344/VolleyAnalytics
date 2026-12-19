"""Response shapes. The web interface's TypeScript types are generated from these."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

Side = Literal["home", "away"]


class SetScore(BaseModel):
    set_number: int
    home: int
    away: int


class MatchSummary(BaseModel):
    id: UUID
    home_team: str
    away_team: str
    competition: str | None
    starts_at: datetime | None
    venue: str | None
    city: str | None
    followed_side: Side | None
    sets: list[SetScore]
    has_video: bool


class VideoInfo(BaseModel):
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


class MatchDetail(MatchSummary):
    spectators: int | None
    referees: list[str]
    first_referee: str | None
    second_referee: str | None
    video: VideoInfo | None


class MatchChange(BaseModel):
    """The details to change; a missing field stays as it is, null clears one."""

    model_config = ConfigDict(extra="forbid")

    competition: str | None = Field(default=None, max_length=200)
    starts_at: datetime | None = None
    venue: str | None = Field(default=None, max_length=200)
    city: str | None = Field(default=None, max_length=200)
    spectators: int | None = Field(default=None, ge=0)
    first_referee: str | None = Field(default=None, max_length=200)
    second_referee: str | None = Field(default=None, max_length=200)


class TeamChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(max_length=200)


class ServeLine(BaseModel):
    total: int
    errors: int
    aces: int


class ReceptionLine(BaseModel):
    total: int
    errors: int
    positive_pct: float | None
    perfect_pct: float | None


class AttackLine(BaseModel):
    total: int
    errors: int
    blocked: int
    kills: int
    kill_pct: float | None


class BlockLine(BaseModel):
    points: int


class PointsLine(BaseModel):
    total: int
    break_points: int
    won_minus_lost: int


class SkillLine(BaseModel):
    points: PointsLine
    serve: ServeLine
    reception: ReceptionLine
    attack: AttackLine
    block: BlockLine
    unreviewed_touches: int


class PlayerLine(SkillLine):
    side: Side
    jersey_number: int
    name: str
    libero: bool
    # Per set: the starting zone, "*" for a substitute or libero, "" when not played.
    sets: list[str]


class SetLine(BaseModel):
    set_number: int
    home_points: int
    away_points: int
    complete: bool
    duration_sec: float | None
    # The score when a team first reached 8, 16 and 21 points.
    partials: dict[str, str | None]


class PointsWon(BaseModel):
    set_number: int
    side: Side
    serve: int
    attack: int
    block: int
    opponent_error: int
    unclassified: int


class RecordCounts(BaseModel):
    rallies: int
    unreviewed_rallies: int
    touches: int
    unreviewed_touches: int


class BoxScoreMatch(BaseModel):
    match_id: UUID
    home_team: str
    away_team: str
    competition: str | None
    starts_at: datetime | None
    venue: str | None
    city: str | None
    spectators: int | None
    referees: list[str]
    followed_side: Side | None


class SetsWon(BaseModel):
    home: int
    away: int


class BoxScore(BaseModel):
    match: BoxScoreMatch
    reviewed_only: bool
    records: RecordCounts
    result: SetsWon
    sets: list[SetLine]
    points_won: list[PointsWon]
    players: list[PlayerLine]
    team_totals: dict[Side, SkillLine]


class Score(BaseModel):
    home: int
    away: int


class RallyEntry(BaseModel):
    id: UUID
    set: int
    number: int
    score: Score
    serving_side: Side | None
    winning_side: Side | None
    start_sec: float | None
    end_sec: float | None
    # Where the clip to watch starts; missing when the rally has no winner or end time.
    clip_start_sec: float | None = None
    # How the point could have been won, seen from the followed team.
    options: list[str]
    model_call: str | None
    call: str | None
    reviewed: bool


class Agreement(BaseModel):
    reviewed: int
    total: int
    agreed: int
    model_call_to_reviewed_call: dict[str, dict[str, int]]


class TeamNames(BaseModel):
    home: str
    away: str


class RallyList(BaseModel):
    match_id: UUID
    teams: TeamNames
    followed_side: Side
    rallies: list[RallyEntry]
    agreement: Agreement


class Health(BaseModel):
    status: Literal["ok"]
    database: bool


class Decision(BaseModel):
    """How the followed team won or lost the point; null undoes the review."""

    decision: str | None


class Clip(BaseModel):
    start: float
    end: float
    # The moment of the touch, where playback stops; null when its time is not known.
    at: float | None


class TouchEntry(BaseModel):
    id: UUID
    rally_id: UUID
    set: int
    rally: int
    score: Score
    rally_start_sec: float | None
    rally_end_sec: float | None
    sequence: int
    skill: str
    model_skill: str | None
    grade: str
    model_grade: str | None
    checked_grade: str | None
    source: Literal["human", "model", "scoreboard"]
    confidence: float | None
    video_sec: float | None
    rejected: bool
    checked_by_person: bool
    jersey: int | None
    clip: Clip
    # A likely jersey number from the numbers already given, and why.
    suggestion: int | None
    why: str | None


class SetChecked(BaseModel):
    set: int
    checked: bool


class RosterEntry(BaseModel):
    jersey_number: int
    name: str | None
    libero: bool
    touches: int


class TouchList(BaseModel):
    match_id: UUID
    teams: TeamNames
    followed_side: Side
    fps: float | None
    touches: list[TouchEntry]
    checked: int
    named: int
    sets: list[SetChecked]
    roster: list[RosterEntry]


class PlayerBoxes(BaseModel):
    # The half of the court the detections file covers.
    half: Literal["near", "far"] | None
    # Frame number -> [x1, y1, x2, y2] in video pixels.
    boxes: dict[str, list[float]]


class JerseyChange(BaseModel):
    jersey_number: int | None


class TouchChange(BaseModel):
    """One change at a time: reject or restore, a new skill, or a grade."""

    rejected: bool | None = None
    skill: str | None = None
    grade: str | None = None


class NewTouch(BaseModel):
    rally_id: UUID
    skill: str
    video_sec: float


class SetCheck(BaseModel):
    checked: bool


class PlayerChange(BaseModel):
    # A blank name goes back to "#N"; a missing field stays as it is.
    name: str | None = None
    libero: bool | None = None
    # A new jersey number for the player; their touches stay theirs.
    number: int | None = Field(default=None, ge=0, le=99)
