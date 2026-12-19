"""Matches of the organization: the list, one match, its box score and its video."""

import mimetypes
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from volleyanalytics.api.deps import MatchDep, OrganizationDep, SessionDep, StorageDep
from volleyanalytics.api.schemas import (
    BoxScore,
    MatchChange,
    MatchDetail,
    MatchSummary,
    Side,
    TeamChange,
    VideoInfo,
)
from volleyanalytics.details import rename_team, update_match
from volleyanalytics.models import Match, Rally, Team, Video
from volleyanalytics.stats import match_report
from volleyanalytics.storage import LocalStorage

router = APIRouter(prefix="/matches", tags=["matches"])


def _summaries(session: Session, organization: UUID, match_id: UUID | None = None) -> list[dict]:
    home, away = aliased(Team), aliased(Team)
    query = (
        select(Match, home.name, away.name)
        .join(home, home.id == Match.home_team_id)
        .join(away, away.id == Match.away_team_id)
        .where(Match.organization_id == organization)
        .order_by(Match.starts_at.desc().nulls_last(), Match.created_at.desc())
    )
    if match_id is not None:
        query = query.where(Match.id == match_id)
    rows = session.execute(query).all()
    ids = [match.id for match, _, _ in rows]
    sets: dict[UUID, list[dict]] = {}
    for row in session.execute(
        select(
            Rally.match_id,
            Rally.set_number,
            func.count().filter(Rally.winning_side == "home"),
            func.count().filter(Rally.winning_side == "away"),
        )
        .where(Rally.match_id.in_(ids), Rally.review_status != "rejected")
        .group_by(Rally.match_id, Rally.set_number)
        .order_by(Rally.set_number)
    ):
        sets.setdefault(row[0], []).append({"set_number": row[1], "home": row[2], "away": row[3]})
    with_video = set(session.scalars(select(Video.match_id).where(Video.match_id.in_(ids))).all())
    return [
        {
            "id": match.id,
            "home_team": home_name,
            "away_team": away_name,
            "competition": match.competition,
            "starts_at": match.starts_at,
            "venue": match.venue,
            "city": match.city,
            "followed_side": match.followed_side,
            "sets": sets.get(match.id, []),
            "has_video": match.id in with_video,
        }
        for match, home_name, away_name in rows
    ]


@router.get("", response_model=list[MatchSummary])
def list_matches(session: SessionDep, organization: OrganizationDep):
    return _summaries(session, organization)


def _detail(session: Session, match: Match) -> dict:
    (summary,) = _summaries(session, match.organization_id, match.id)
    video = session.scalar(select(Video).where(Video.match_id == match.id))
    return {
        **summary,
        "spectators": match.spectators,
        "referees": [name for name in (match.first_referee, match.second_referee) if name],
        "first_referee": match.first_referee,
        "second_referee": match.second_referee,
        "video": VideoInfo.model_validate(video, from_attributes=True) if video else None,
    }


@router.get("/{match_id}", response_model=MatchDetail)
def get_match(match: MatchDep, session: SessionDep):
    return _detail(session, match)


@router.patch("/{match_id}", response_model=MatchDetail)
def change_match(body: MatchChange, match: MatchDep, session: SessionDep):
    """Correct the match's details: competition, start, venue, city, spectators, referees."""
    update_match(session, match.id, body.model_dump(exclude_unset=True))
    session.commit()
    return _detail(session, match)


@router.patch("/{match_id}/teams/{side}", response_model=MatchDetail)
def change_team(side: Side, body: TeamChange, match: MatchDep, session: SessionDep):
    """Rename the home or away team; the name changes in all the team's matches."""
    rename_team(session, match.id, side, body.name)
    session.commit()
    return _detail(session, match)


@router.get("/{match_id}/boxscore", response_model=BoxScore)
def get_box_score(match: MatchDep, session: SessionDep, reviewed_only: bool = False):
    return match_report(session, match.id, reviewed_only=reviewed_only)


@router.get("/{match_id}/video", response_class=FileResponse)
def get_video(match: MatchDep, session: SessionDep, storage: StorageDep):
    """The match video. Byte ranges are honoured, so the player can seek."""
    video = session.scalar(select(Video).where(Video.match_id == match.id))
    if video is None:
        raise HTTPException(status_code=404, detail="The match has no registered video.")
    if not isinstance(storage, LocalStorage):
        raise HTTPException(status_code=501, detail="Playback from this storage is not built.")
    path = storage.path(video.storage_key)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The match video is missing from storage.")
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=kind, headers={"Cache-Control": "private"})
