from pathlib import Path

import pytest

from volleyanalytics.cli import main
from volleyanalytics.db import database_url


def test_missing_input_has_clear_nonzero_exit(tmp_path, capsys):
    assert main(["inspect", "--input", str(tmp_path / "missing.mp4")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_database_url_is_explicit_and_errors_do_not_echo_credentials(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="Set DATABASE_URL"):
        database_url()
    monkeypatch.setenv("DATABASE_URL", "sqlite:///secret-password")
    with pytest.raises(ValueError, match="postgresql") as exc:
        database_url()
    assert "secret-password" not in str(exc.value)


def test_database_driver_exception_is_redacted(monkeypatch, capsys):
    def fail():
        raise RuntimeError("postgresql://user:secret-password@server/db")

    monkeypatch.setattr("volleyanalytics.db.check_database", fail)
    assert main(["db-check"]) == 1
    error = capsys.readouterr().err
    assert "RuntimeError" in error
    assert "secret-password" not in error


def test_far_rules_override_the_near_rules():
    from volleyanalytics.actions import EventRules
    from volleyanalytics.cli import _side_rules

    base = EventRules(min_frames=3, ball_margin=0.25)
    rules = _side_rules(base, ["min_frames=1", "ball_margin=none", "min_confidence=0.4"])
    assert rules["near"] is base
    assert (rules["far"].min_frames, rules["far"].ball_margin) == (1, None)
    assert rules["far"].min_confidence == 0.4
    with pytest.raises(ValueError, match="NAME=VALUE"):
        _side_rules(base, ["frames=1"])


def test_review_and_jerseys_open_the_app_on_the_match_screen(database, monkeypatch, capsys):
    from contextlib import contextmanager
    from uuid import uuid4

    from seed import seed_match
    from sqlalchemy.orm import Session

    @contextmanager
    def scope():
        with Session(database) as session:
            yield session
            session.commit()

    with Session(database) as session:
        match_id = seed_match(session, "Cli").id
        session.commit()
    served = []
    monkeypatch.setattr("volleyanalytics.db.session_scope", scope)
    monkeypatch.setattr("volleyanalytics.api.app.serve", lambda *args: served.append(args) or 0)

    assert main(["review", "--match-id", str(match_id)]) == 0
    assert main(["jerseys", "--match-id", str(match_id), "--detections", "near.json"]) == 0
    assert served == [
        (8765, None, (), f"/matches/{match_id}/review"),
        (8766, None, [Path("near.json")], f"/matches/{match_id}/touches"),
    ]
    # The summaries still print, and start nothing.
    assert main(["review", "--match-id", str(match_id), "--summary"]) == 0
    assert '"reviewed": 0' in capsys.readouterr().out
    assert len(served) == 2
    # An unknown match is refused before anything starts.
    assert main(["review", "--match-id", str(uuid4())]) == 1
    assert "No match with ID" in capsys.readouterr().err
    assert len(served) == 2
