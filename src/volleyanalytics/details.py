"""Match details, team names and jersey numbers, as a person corrects them.

The scoresheet import fills these in; here they are fixed by hand. A team's name is shared
by all its matches, so renaming it renames it everywhere in the organization. A jersey
number belongs to the followed team's roster entry: changing it keeps the entry, so its
touches and set lineups stay with the same player.
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from volleyanalytics.jerseys import _entry, _jersey, placeholder
from volleyanalytics.models import Match, Player, Team
from volleyanalytics.review import _followed

TEXT_FIELDS = ("competition", "venue", "city", "first_referee", "second_referee")
MAX_TEXT = 200


def _text(value: object, what: str) -> str | None:
    """Text with its spaces tidied; blank becomes None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"The {what} must be text.")
    tidy = " ".join(value.split())
    if len(tidy) > MAX_TEXT:
        raise ValueError(f"The {what} is at most {MAX_TEXT} characters.")
    return tidy or None


def update_match(session: Session, match_id: UUID, changes: dict) -> None:
    """Change the given details of a match; None clears one. Unknown fields are refused."""
    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"No match {match_id}.")
    unknown = set(changes) - {*TEXT_FIELDS, "starts_at", "spectators"}
    if unknown:
        raise ValueError(f"These match details cannot be changed: {', '.join(sorted(unknown))}.")
    for field in TEXT_FIELDS:
        if field in changes:
            setattr(match, field, _text(changes[field], field.replace("_", " ")))
    if "starts_at" in changes:
        starts = changes["starts_at"]
        if starts is not None and (not isinstance(starts, datetime) or starts.tzinfo is None):
            raise ValueError("The start time needs a date, a time and a time zone.")
        match.starts_at = starts
    if "spectators" in changes:
        spectators = changes["spectators"]
        if spectators is not None and (
            not isinstance(spectators, int) or isinstance(spectators, bool) or spectators < 0
        ):
            raise ValueError("Spectators must be a whole number, 0 or more.")
        match.spectators = spectators
    session.flush()


def rename_team(session: Session, match_id: UUID, side: str, name: object) -> None:
    """Rename the match's home or away team, in every match of the organization."""
    match = session.get(Match, match_id)
    if match is None:
        raise ValueError(f"No match {match_id}.")
    if side not in ("home", "away"):
        raise ValueError("The side is home or away.")
    new = _text(name, "team name")
    if new is None:
        raise ValueError("A team needs a name.")
    team = session.get(Team, match.home_team_id if side == "home" else match.away_team_id)
    taken = session.scalar(
        select(Team.id).where(
            Team.organization_id == team.organization_id, Team.name == new, Team.id != team.id
        )
    )
    if taken is not None:
        raise ValueError(f"Another team is already called {new}.")
    team.name = new
    session.flush()


def renumber(session: Session, match_id: UUID, number: int, new: int) -> None:
    """Give the followed team's player wearing `number` the jersey `new` instead."""
    followed = _followed(session, match_id)
    entry = _entry(session, match_id, followed, _jersey(number))
    if entry is None:
        raise ValueError(f"No #{number} on the roster.")
    new = _jersey(new)
    if new == number:
        return
    if _entry(session, match_id, followed, new) is not None:
        raise ValueError(f"#{new} is already on the roster.")
    entry.jersey_number = new
    player = session.get(Player, entry.player_id)
    if player.display_name == placeholder(number):
        player.display_name = placeholder(new)
    session.flush()
