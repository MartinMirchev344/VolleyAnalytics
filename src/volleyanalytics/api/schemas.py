"""Response shapes. The web interface's TypeScript types are generated from these."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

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
    video: VideoInfo | None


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
