"""Matches of the organization: the list, one match, its box score and its video."""

import mimetypes
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from volleyanalytics.api.deps import MatchDep, OrganizationDep, SessionDep, StorageDep
from volleyanalytics.api.schemas import BoxScore, MatchDetail, MatchSummary, RallyList, VideoInfo
from volleyanalytics.models import Match, Rally, Team, Video
from volleyanalytics.review import rallies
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


@router.get("/{match_id}", response_model=MatchDetail)
def get_match(match: MatchDep, session: SessionDep):
    (summary,) = _summaries(session, match.organization_id, match.id)
    video = session.scalar(select(Video).where(Video.match_id == match.id))
    return {
        **summary,
        "spectators": match.spectators,
        "referees": [name for name in (match.first_referee, match.second_referee) if name],
        "video": VideoInfo.model_validate(video, from_attributes=True) if video else None,
    }


@router.get("/{match_id}/boxscore", response_model=BoxScore)
def get_box_score(match: MatchDep, session: SessionDep, reviewed_only: bool = False):
    return match_report(session, match.id, reviewed_only=reviewed_only)


@router.get("/{match_id}/rallies", response_model=RallyList)
def list_rallies(match: MatchDep, session: SessionDep):
    """Every rally with its score, the clip to watch, the model's call and the review."""
    return rallies(session, match.id)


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
