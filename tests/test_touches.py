import pytest

from volleyanalytics.touches import near_team, order_touches, rallies_from_scoreboard

FPS = 30.0
# The test report has guest near in both sets (only the touch naming is under test).
BOTH_SETS = {1: "guest", 2: "guest"}


def _report():
    """Set 1 ends 25:23 (home wins at frame 3000, cleared at once); set 2 starts."""
    points = [
        {"frame": 1000, "set": 1, "winner": "home"},
        {"frame": 2000, "set": 1, "winner": "guest"},
        {"frame": 3000, "set": 1, "winner": "home", "inferred": True},
        {"frame": 4000, "set": 2, "winner": "guest"},
        {"frame": 5000, "set": 2, "winner": "guest"},
    ]
    other = [
        {"frame": 3000, "set": 1, "kind": "reset"},
        {"frame": 4500, "set": 2, "kind": "correction"},
    ]
    return {"points": points, "other_changes": other}


def _event(cls, frame):
    return {"class": cls, "start_frame": frame, "end_frame": frame + 5, "peak_score": 0.9}


def test_rallies_lie_between_score_changes_and_the_last_winner_serves():
    rallies = rallies_from_scoreboard(_report())
    assert [(r["start_frame"], r["end_frame"], r["server"], r["winner"]) for r in rallies] == [
        (1000, 2000, "home", "guest"),
        (2000, 3000, "guest", "home"),
        (3000, 4000, None, "guest"),  # a new set: who serves first is unknown
        (4000, 4500, "guest", None),
        (4500, 5000, None, "guest"),  # after a correction the server is unknown
    ]


def test_the_near_team_is_the_one_serving_when_near_serves_are_seen_in_each_set():
    rallies = rallies_from_scoreboard(_report())
    # Set 1: two of three near serves fall where guest serves; set 2 has none of its
    # own, and teams change ends after a set, so home plays near there.
    assert near_team(rallies, [2100, 1100, 2900]) == {
        "by_set": {1: "guest", 2: "home"},
        "votes": {1: {"serves": 3, "agreeing": 2}},
    }
    assert near_team(rallies, [4100])["by_set"] == {1: "home", 2: "guest"}
    # A far-side serve votes for the other team on the near side.
    assert near_team(rallies, [], [2100])["by_set"] == {1: "home", 2: "guest"}
    with pytest.raises(ValueError, match="known server"):
        near_team(rallies, [3500, 9000])


def test_touches_are_named_by_their_place_in_the_rally():
    rallies = rallies_from_scoreboard(_report())
    events = [
        # Home serves (frames 1000-2000), so the near guest team receives. The model
        # took the forearm reception for a set; another set follows quickly.
        _event("serve", 1050),  # a false near serve: the opponent served
        _event("set", 1300),
        _event("set", 1345),
        _event("spike", 1380),
        _event("defense", 1500),  # a later defensive touch is a dig
        # Guest (near) serves in 2000-3000: bounces before the serve are dropped.
        _event("serve", 2100),
        _event("serve", 2400),
        _event("block", 2500),
        _event("defense", 2530),
        # Guest serves in 4000-4500 ... and home in 4500-5000 is unknown with no near
        # serve, so the first set (straight into an attack) had a missed reception.
        _event("set", 4700),
        _event("spike", 4730),
        _event("set", 9000),  # outside every rally
    ]
    named = order_touches(events, rallies, BOTH_SETS, FPS)
    assert [(e["start_frame"], e["skill"]) for e in named] == [
        (1300, "reception"),
        (1345, "set"),
        (1380, "attack"),
        (1500, "dig"),
        (2400, "serve"),
        (2500, "block"),
        (2530, "dig"),
        (4655, "reception"),
        (4700, "set"),
        (4730, "attack"),
        (9000, "set"),
    ]
    inferred = [e for e in named if e.get("inferred")]
    assert [e["start_frame"] for e in inferred] == [4655]
    with pytest.raises(ValueError, match="near teams must be"):
        order_touches(events, rallies, {1: "near"}, FPS)


def test_a_false_touch_before_the_serve_does_not_remove_the_serve():
    rallies = rallies_from_scoreboard(_report())
    events = [_event("set", 2050), _event("serve", 2100), _event("serve", 2400)]
    named = order_touches(events, rallies, BOTH_SETS, FPS)
    assert [(e["start_frame"], e["skill"]) for e in named] == [(2050, "set"), (2400, "serve")]


def test_a_spike_or_set_at_the_end_line_is_the_serve_and_early_serves_are_dropped():
    rallies = rallies_from_scoreboard(_report())

    def at_end_line(cls, frame):
        return {**_event(cls, frame), "serve_zone": True}

    # Guest (near) serves in 2000-3000.
    events = [
        _event("serve", 2060),  # 2 s after the score change: the server is handed the ball
        _event("serve", 2300),  # waiting with the ball
        at_end_line("set", 2600),  # the toss, seen as a set
        at_end_line("spike", 2620),  # the jump serve, seen as an attack
        _event("block", 2800),
        at_end_line("spike", 2900),  # after the next touch it is no serve
    ]
    named = order_touches(events, rallies, BOTH_SETS, FPS)
    assert [(e["start_frame"], e["skill"]) for e in named] == [
        (2620, "serve"),
        (2800, "block"),
        (2900, "attack"),
    ]
    # Home serves in 1000-2000: the rule is only for the serving team.
    named = order_touches(
        [at_end_line("set", 1300), _event("spike", 1380)], rallies, BOTH_SETS, FPS
    )
    assert [(e["start_frame"], e["skill"]) for e in named] == [
        (1255, "reception"),
        (1300, "set"),
        (1380, "attack"),
    ]
    # Only an early serve: no serve is seen (the scoreboard gives one).
    assert order_touches([_event("serve", 2060)], rallies, BOTH_SETS, FPS) == []
