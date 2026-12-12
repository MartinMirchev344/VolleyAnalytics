"""Name each touch by its place in the rally (reception, dig) using the scoreboard.

The action models see reception, dig and freeball all as "defense" and often take a
forearm reception for a set. The rally gives the order: the team that won the last
point serves, so in a rally the other team serves, the near team's first touch is a
reception, and later defensive touches are digs.

The scoreboard changes a few seconds after each rally, so the time between two
changes holds exactly one rally; its server is the winner of the earlier point.
Teams change ends after every set, so the near team is found per set.
"""

from collections import Counter

TEAMS = ("home", "guest")
CLASS_TO_SKILL = {"serve": "serve", "set": "set", "spike": "attack", "block": "block"}
# A reception comes this long before the set that follows it (median of marked rallies).
RECEPTION_LEAD_SEC = 1.5
# A set this soon after the first touch shows that first touch was the reception.
RECEPTION_TO_SET_SEC = 2.5
# A serve seen this soon after the score changed is the server being handed the ball:
# marked serves come 9-28 s after the change.
EARLY_SERVE_SEC = 5.0


def rallies_from_scoreboard(report: dict) -> list[dict]:
    """Rally windows between score changes, with server and winner where known.

    A window's server is the winner of the point that opened it. After a correction or
    a new set the server is unknown. Frames are match frames.
    """
    changes = [
        {"frame": p["frame"], "winner": p["winner"], "set": p["set"]} for p in report["points"]
    ]
    changes += [
        {"frame": o["frame"], "winner": None, "set": o["set"]} for o in report["other_changes"]
    ]
    changes.sort(key=lambda c: c["frame"])
    rallies = []
    for before, after in zip(changes, changes[1:], strict=False):
        if after["frame"] == before["frame"]:
            continue  # a set's last point and the reset can share a frame
        server = before["winner"] if before["set"] == after["set"] else None
        rallies.append(
            {
                "start_frame": before["frame"],
                "end_frame": after["frame"],
                "set": after["set"],
                "server": server,
                "winner": after["winner"],
            }
        )
    return rallies


def _window(rallies: list[dict], frame: int) -> dict | None:
    for rally in rallies:
        if rally["start_frame"] <= frame < rally["end_frame"]:
            return rally
    return None


def other_team(team: str) -> str:
    return TEAMS[1 - TEAMS.index(team)]


def near_team(
    rallies: list[dict], serve_frames: list[int], far_serve_frames: list[int] = ()
) -> dict:
    """Which team plays on the near side in each set.

    In a set it is the team serving where near serves were seen, and the team not
    serving where far serves were seen. Teams change ends after every set, so a set
    with no such serve gets the team opposite the nearest set that has one (two sets
    away, the same team). Returns `by_set` (set number to team) and per-set `votes`.
    """
    votes: dict[int, Counter] = {}
    for frames, far in ((serve_frames, False), (far_serve_frames, True)):
        for frame in frames:
            if (rally := _window(rallies, frame)) and rally["server"]:
                team = other_team(rally["server"]) if far else rally["server"]
                votes.setdefault(rally["set"], Counter())[team] += 1
    if not votes:
        raise ValueError("No serve falls in a rally with a known server.")
    seen = {s: count.most_common(1)[0][0] for s, count in votes.items()}
    by_set = {}
    for number in sorted({r["set"] for r in rallies} | set(seen)):
        nearest = min(seen, key=lambda s: (abs(s - number), s))
        team = seen[nearest]
        by_set[number] = team if (number - nearest) % 2 == 0 else other_team(team)
    return {
        "by_set": by_set,
        "votes": {
            s: {"serves": sum(c.values()), "agreeing": c[seen[s]]} for s, c in sorted(votes.items())
        },
    }


def order_touches(
    events: list[dict], rallies: list[dict], near: dict[int, str], fps: float
) -> list[dict]:
    """One side's events with a `skill` each; a few are dropped and a few added.

    `near` names the team on the events' side in each set (for near-side events,
    `near_team`'s `by_set`; for far-side events, the other team); rallies of a set
    it does not name keep their class skills.

    In a rally the opponent serves: near "serves" are dropped; the first defensive
    touch or set is the reception, unless it is a set that goes straight into an
    attack, in which case the missed reception is added (`inferred`) before it.
    In a rally the near team serves: only the last serve before the next touch is
    kept (players bounce the ball before serving), and a spike or set marked
    `serve_zone` (seen at the team's end line) is a serve too: a jump serve looks like
    an attack, a toss like a set. Other defensive touches are digs. A serve seen in the
    first EARLY_SERVE_SEC of a rally window is dropped. Events outside every rally
    window keep the skill of their class.
    """
    if any(team not in TEAMS for team in near.values()):
        raise ValueError(f"near teams must be one of {TEAMS}.")
    lead, follow = round(RECEPTION_LEAD_SEC * fps), round(RECEPTION_TO_SET_SEC * fps)
    by_rally: dict[int, list[dict]] = {}
    outside = []
    for event in sorted(events, key=lambda e: e["start_frame"]):
        rally = _window(rallies, event["start_frame"])
        if rally is None or rally["set"] not in near:
            outside.append({**event, "skill": CLASS_TO_SKILL.get(event["class"], "dig")})
        else:
            by_rally.setdefault(id(rally), []).append(event)
    ordered = list(outside)
    for rally in rallies:
        early = rally["start_frame"] + round(EARLY_SERVE_SEC * fps)
        touches = [
            e
            for e in by_rally.get(id(rally), [])
            if e["class"] != "serve" or e["start_frame"] >= early
        ]
        if not touches:
            continue
        team = near[rally["set"]]
        serving = rally["server"]
        if serving is None:
            serving = team if any(e["class"] == "serve" for e in touches) else "other"
        if serving == team:
            touches = _last_serve(touches)
        else:
            touches = [e for e in touches if e["class"] != "serve"]
        labelled = [{**e, "skill": CLASS_TO_SKILL.get(e["class"], "dig")} for e in touches]
        if serving != team:
            labelled = _reception_first(labelled, lead, follow)
        ordered += [{**e, "rally_server": rally["server"]} for e in labelled]
    return sorted(ordered, key=lambda e: e["start_frame"])


def _serving(event: dict) -> bool:
    return event["class"] == "serve" or (
        event["class"] in ("spike", "set") and bool(event.get("serve_zone"))
    )


def _last_serve(touches: list[dict]) -> list[dict]:
    """Keep the last of the serves that come before any touch following the first serve;
    a spike or set at the end line before that touch is the serve's own motion."""
    serves = [e for e in touches if _serving(e)]
    if not serves:
        return touches
    first = serves[0]["start_frame"]
    after = next(
        (e["start_frame"] for e in touches if not _serving(e) and e["start_frame"] > first),
        None,
    )
    keep = [e for e in serves if after is None or e["start_frame"] < after][-1]
    kept = []
    for event in touches:
        if event is keep:
            kept.append({**event, "class": "serve"})
        elif event["class"] != "serve" and not (
            _serving(event) and (after is None or event["start_frame"] < after)
        ):
            kept.append(event)
    return kept


def _reception_first(touches: list[dict], lead: int, follow: int) -> list[dict]:
    first = next((e for e in touches if e["class"] in ("defense", "set")), None)
    if first is None:
        return touches
    if first["class"] == "defense":
        first["skill"] = "reception"
        return touches
    later = [e for e in touches if e["start_frame"] > first["start_frame"]]
    next_set = next((e for e in later if e["class"] == "set"), None)
    next_attack = next((e for e in later if e["class"] == "spike"), None)
    if (
        next_set is not None
        and next_set["start_frame"] - first["start_frame"] <= follow
        and (next_attack is None or next_set["start_frame"] < next_attack["start_frame"])
    ):
        first["skill"] = "reception"  # a forearm pass the model took for a set
        return touches
    start = first["start_frame"] - lead
    inferred = {
        "class": "defense",
        "skill": "reception",
        "inferred": True,
        "start_frame": start,
        "end_frame": start,
        "peak_frame": start,
        "peak_score": 0.0,
        "frames": 0,
    }
    return sorted([*touches, inferred], key=lambda e: e["start_frame"])
