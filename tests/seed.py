"""A small match for API and end-to-end tests: the away team is followed, #7 attacks."""

import hashlib
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from volleyanalytics.models import Match, MatchRoster, Player, Rally, Team, Touch, Video


def seed_match(
    session: Session, prefix: str, organization=None, video: dict | None = None
) -> Match:
    """A match that follows the away team: two rallies in set 1, one in set 2, each with
    an attack by #7. `video` gives the match video's fields (at least its storage key)."""
    owner = {"organization_id": organization} if organization else {}
    home, away = Team(name=f"{prefix} Home", **owner), Team(name=f"{prefix} Away", **owner)
    session.add_all([home, away])
    session.flush()
    match = Match(
        home_team_id=home.id,
        away_team_id=away.id,
        followed_side="away",
        competition="U20",
        starts_at=datetime(2026, 11, 1, 17, tzinfo=UTC),
        venue="Hall",
        first_referee="A. Referee",
        **owner,
    )
    session.add(match)
    session.flush()
    player = Player(display_name=f"{prefix} Hitter", **owner)
    session.add(player)
    session.flush()
    entry = MatchRoster(match_id=match.id, player_id=player.id, side="away", jersey_number=7)
    session.add(entry)
    session.flush()
    for set_number, number, winner, grade in (
        (1, 1, "away", "kill"),
        (1, 2, "home", "error"),
        (2, 1, "away", "kill"),
    ):
        start = 100.0 * (set_number - 1) + 20.0 * number
        rally = Rally(
            match_id=match.id,
            set_number=set_number,
            rally_number=number,
            serving_side="away",
            winning_side=winner,
            start_sec=start,
            end_sec=start + 10,
            source="scoreboard",
        )
        session.add(rally)
        session.flush()
        session.add(
            Touch(
                match_id=match.id,
                rally_id=rally.id,
                sequence=1,
                side="away",
                roster_id=entry.id,
                skill="attack",
                grade=grade,
                video_sec=start + 8,
                source="model",
                confidence=0.9,
            )
        )
    if video is not None:
        fields = {
            "original_filename": video["storage_key"],
            "sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frame_count": 300,
            "duration_sec": 10.0,
            "duration_source": "container",
            **video,
        }
        session.add(Video(match_id=match.id, **fields, **owner))
    session.flush()
    return match
