"""Shared request dependencies: a database session, the organization, an owned match."""

from collections.abc import Iterator
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from volleyanalytics.models import LOCAL_ORGANIZATION_ID, Match
from volleyanalytics.storage import LocalStorage, StorageBackend


def get_session(request: Request) -> Iterator[Session]:
    """One session per request. Routes that change records open a transaction on it."""
    with Session(request.app.state.engine) as session:
        yield session


def current_organization() -> UUID:
    """The organization a request acts for. Until sign-in exists the app runs on this
    computer only, for the local organization; then this reads the signed-in account."""
    return LOCAL_ORGANIZATION_ID


def get_storage(request: Request) -> StorageBackend:
    storage = request.app.state.storage
    if storage is None:
        storage = request.app.state.storage = LocalStorage.from_environment()
    return storage


SessionDep = Annotated[Session, Depends(get_session)]
OrganizationDep = Annotated[UUID, Depends(current_organization)]
StorageDep = Annotated[StorageBackend, Depends(get_storage)]


def owned_match(match_id: UUID, session: SessionDep, organization: OrganizationDep) -> Match:
    """The match, if it belongs to the organization; another club's match is not found."""
    match = session.get(Match, match_id)
    if match is None or match.organization_id != organization:
        raise HTTPException(status_code=404, detail="No such match.")
    return match


MatchDep = Annotated[Match, Depends(owned_match)]
