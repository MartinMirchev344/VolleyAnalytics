"""Point review: each rally of a match that follows one team, and how its point was won."""

from uuid import UUID

from fastapi import APIRouter

from volleyanalytics.api.deps import MatchDep, SessionDep
from volleyanalytics.api.schemas import Decision, RallyList
from volleyanalytics.review import decide, rallies

router = APIRouter(prefix="/matches/{match_id}/rallies", tags=["point review"])


@router.get("", response_model=RallyList)
def list_rallies(match: MatchDep, session: SessionDep):
    """Every rally with its score, the clip to watch, the model's call and the review."""
    return rallies(session, match.id)


@router.put("/{rally_id}/decision", response_model=RallyList)
def set_decision(rally_id: UUID, body: Decision, match: MatchDep, session: SessionDep):
    """Store how the point was won (stored on the followed team's touches); a null
    decision restores what the model said and marks the rally unreviewed."""
    decide(session, match.id, rally_id, body.decision)
    session.commit()
    return rallies(session, match.id)
