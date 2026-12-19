import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, text

import volleyanalytics.models  # noqa: F401  (registers feature tables)
from volleyanalytics.db import Base, database_url


@pytest.mark.integration
def test_migration_roundtrip_and_persistence(monkeypatch):
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("Set TEST_DATABASE_URL to a dedicated disposable PostgreSQL database")
    url = database_url("TEST_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", url)
    engine = create_engine(url, connect_args={"connect_timeout": 5})
    schema = "vv_test_" + uuid4().hex
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    try:
        with engine.connect() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            connection.execute(text(f'SET search_path TO "{schema}"'))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0008_organizations"
            )
            # The ORM models and the migrations must describe the same schema.
            assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
            other = "00000000-0000-0000-0000-000000000002"
            connection.execute(text(f"INSERT INTO organizations VALUES ('{other}', 'Other')"))
            with pytest.raises(RuntimeError, match="Other organizations exist"):
                command.downgrade(config, "0007_touch_checked")
            connection.execute(text(f"DELETE FROM organizations WHERE id = '{other}'"))
            command.downgrade(config, "0007_touch_checked")
            assert connection.scalar(text("SELECT to_regclass('organizations')")) is None
            assert "organization_id" not in {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = 'teams'"
                    )
                )
            }
            command.downgrade(config, "0004_point_review")
            assert {"model_skill", "checked_grade", "checked_at"}.isdisjoint(
                {
                    row[0]
                    for row in connection.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_schema = current_schema() AND table_name = 'touches'"
                        )
                    )
                }
            )
            command.downgrade(config, "0003_match_stats")
            assert "followed_side" not in {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = 'matches'"
                    )
                )
            }
            command.downgrade(config, "0002_videos")
            assert connection.scalar(text("SELECT to_regclass('touches')")) is None
            assert "match_id" not in {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = 'videos'"
                    )
                )
            }
            command.downgrade(config, "base")
            assert connection.scalar(text("SELECT to_regclass('videos')")) is None
            assert connection.scalar(text("SELECT count(*) FROM alembic_version")) == 0
            command.upgrade(config, "head")
            command.upgrade(config, "head")  # Rerun is harmless.
            connection.commit()
        with engine.connect() as connection:
            assert (
                connection.scalar(text(f'SELECT version_num FROM "{schema}".alembic_version'))
                == "0008_organizations"
            )
    finally:
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


@pytest.mark.integration
def test_records_of_two_organizations_cannot_be_linked(database):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    from volleyanalytics.models import LOCAL_ORGANIZATION_ID, Match, Organization, Team

    with Session(database) as session, session.begin():
        other = Organization(name="Other club")
        session.add(other)
        session.flush()
        ours, theirs = Team(name="Same name"), Team(name="Same name", organization_id=other.id)
        session.add_all([ours, theirs])
        session.flush()  # the same team name is fine in two organizations
        assert ours.organization_id == LOCAL_ORGANIZATION_ID
        other_id, ours_id, theirs_id = other.id, ours.id, theirs.id
    with Session(database) as session, pytest.raises(IntegrityError):
        with session.begin():
            spare = Team(name="Visitors", organization_id=other_id)
            session.add(spare)
            session.flush()
            # A local match cannot use another club's team.
            session.add(Match(home_team_id=ours_id, away_team_id=spare.id))
    with Session(database) as session, pytest.raises(IntegrityError):
        with session.begin():
            session.add(Team(name="Same name", organization_id=other_id))
    with Session(database) as session, session.begin():
        spare = Team(name="Visitors", organization_id=other_id)
        session.add(spare)
        session.flush()
        session.add(
            Match(home_team_id=theirs_id, away_team_id=spare.id, organization_id=other_id)
        )
