"""Touch checking: the followed team's touches, their players, skills and grades."""

from uuid import UUID

from fastapi import APIRouter, Request, status

from volleyanalytics.api.deps import MatchDep, SessionDep
from volleyanalytics.api.schemas import (
    JerseyChange,
    NewTouch,
    PlayerBoxes,
    PlayerChange,
    SetCheck,
    TouchChange,
    TouchList,
)
from volleyanalytics.details import renumber
from volleyanalytics.jerseys import (
    add_touch,
    assign,
    check_set,
    correct,
    player_boxes,
    remove_touch,
    touches,
    update_player,
)

router = APIRouter(prefix="/matches/{match_id}", tags=["touch checking"])


@router.get("/touches", response_model=TouchList)
def list_touches(match: MatchDep, session: SessionDep):
    """The followed team's touches in rally order, with clips, numbers and suggestions."""
    return touches(session, match.id)


@router.get("/touches/boxes", response_model=dict[str, PlayerBoxes])
def touch_boxes(match: MatchDep, session: SessionDep, request: Request):
    """Each touch's player box by frame, from the action detections the app was started
    with (`app --detections`); files of other matches' videos are left out."""
    cache = request.app.state.boxes
    if match.id not in cache:
        cache[match.id] = player_boxes(
            session, match.id, request.app.state.detections, skip_other_videos=True
        )
    return cache[match.id]


@router.post("/touches", response_model=TouchList, status_code=status.HTTP_201_CREATED)
def create_touch(body: NewTouch, match: MatchDep, session: SessionDep):
    """Add a touch of the followed team that the model missed."""
    add_touch(session, match.id, body.rally_id, body.skill, body.video_sec)
    session.commit()
    return touches(session, match.id)


@router.patch("/touches/{touch_id}", response_model=TouchList)
def change_touch(touch_id: UUID, body: TouchChange, match: MatchDep, session: SessionDep):
    """Reject a touch the model saw or bring it back, correct its skill, or grade it."""
    correct(session, match.id, touch_id, rejected=body.rejected, skill=body.skill, grade=body.grade)
    session.commit()
    return touches(session, match.id)


@router.delete("/touches/{touch_id}", response_model=TouchList)
def delete_touch(touch_id: UUID, match: MatchDep, session: SessionDep):
    """Remove a touch a person added (the model's touches are rejected instead)."""
    remove_touch(session, match.id, touch_id)
    session.commit()
    return touches(session, match.id)


@router.put("/touches/{touch_id}/jersey", response_model=TouchList)
def set_jersey(touch_id: UUID, body: JerseyChange, match: MatchDep, session: SessionDep):
    """Give the touch to the player wearing this number; null takes it away."""
    assign(session, match.id, touch_id, body.jersey_number)
    session.commit()
    return touches(session, match.id)


@router.put("/sets/{set_number}/checked", response_model=TouchList)
def set_checked(set_number: int, body: SetCheck, match: MatchDep, session: SessionDep):
    """Record that a person checked every touch of the set, or clear it."""
    check_set(session, match.id, set_number, body.checked)
    session.commit()
    return touches(session, match.id)


@router.patch("/roster/{jersey_number}", response_model=TouchList)
def change_player(jersey_number: int, body: PlayerChange, match: MatchDep, session: SessionDep):
    """Name the followed team's player wearing this number, mark a libero, or give the
    player another number (their touches stay theirs)."""
    if body.number is not None:
        renumber(session, match.id, jersey_number, body.number)
        jersey_number = body.number
    update_player(session, match.id, jersey_number, body.name, body.libero)
    session.commit()
    return touches(session, match.id)
