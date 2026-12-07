import json
from dataclasses import asdict

import cv2
import numpy as np
import pytest

from volleyanalytics.scoreboard import (
    MAX_POINTS,
    ScoreboardLayout,
    _pin,
    _unlabelled_scores,
    create_layout,
    decode_points,
    export_score_labels,
    load_samples,
    load_score_labels,
    parse_box,
    read_scoreboard,
    sample_scoreboard,
    score_timeline,
    suspect_frames,
)
from volleyanalytics.video import file_sha256

PANELS = {"home": [4, 10, 16, 14], "guest": [44, 10, 16, 14], "sets": [24, 22, 16, 12]}


def _board(rng):
    board = np.full((40, 64, 3), 30, np.uint8)
    board[2:6, 4:60] = 200  # a label strip
    board[10:24, 6:18] = rng.integers(60, 255, (14, 12, 3))  # "digits"
    board[10:24, 46:58] = rng.integers(60, 255, (14, 12, 3))
    return board


def _match(tmp_path, frames=80, fps=10):
    """Light wall with a board that shifts by a pixel or two and is hidden in frames 30-31."""
    rng = np.random.default_rng(0)
    board = _board(rng)
    video = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for index in range(frames):
        frame = np.full((240, 320, 3), 210, np.uint8)
        if index not in (30, 31):
            dx, dy = index % 3, index % 2
            frame[50 + dy : 90 + dy, 100 + dx : 164 + dx] = board
        writer.write(frame)
    writer.release()
    permission = tmp_path / "permission.json"
    permission.write_text(
        json.dumps(
            {
                "recording_id": "match",
                "sha256": file_sha256(video),
                "owner": "test",
                "permission_evidence": "fixture",
                "allowed_uses": "tests",
                "split": "development",
                "processing_permitted": True,
            }
        )
    )
    return video, permission


def test_layout_checks_its_boxes(tmp_path):
    assert parse_box("622, 186,94,58") == [622, 186, 94, 58]
    with pytest.raises(ValueError, match="look like"):
        parse_box("1,2,3")
    layout = ScoreboardLayout("a" * 64, 0, [100, 50, 64, 40], PANELS, "tester")
    layout.save(tmp_path / "layout.json")
    assert ScoreboardLayout.load(tmp_path / "layout.json") == layout
    with pytest.raises(ValueError, match="inside the board"):
        ScoreboardLayout("a" * 64, 0, [100, 50, 64, 40], {**PANELS, "sets": [60, 0, 9, 9]}, "t")
    with pytest.raises(ValueError, match="exactly these panels"):
        ScoreboardLayout("a" * 64, 0, [100, 50, 64, 40], {"home": [0, 0, 4, 4]}, "t")


def test_board_is_found_as_it_shifts_and_labels_avoid_gaps(tmp_path):
    video, permission = _match(tmp_path)
    layout = tmp_path / "scoreboard.json"
    created = create_layout(
        video=video,
        permission=permission,
        frame_index=0,
        board=[100, 50, 64, 40],
        panels=PANELS,
        author="tester",
        output=layout,
    )
    assert (tmp_path / "scoreboard.png").is_file() and created["saved"] == str(layout)
    with pytest.raises(ValueError, match="outside the frame"):
        create_layout(
            video=video,
            permission=permission,
            frame_index=0,
            board=[300, 50, 64, 40],
            panels=PANELS,
            author="tester",
            output=tmp_path / "other.json",
        )
    samples = tmp_path / "samples.npz"
    summary = sample_scoreboard(
        video=video, permission=permission, layout_path=layout, output=samples, every_sec=0.1
    )
    assert summary["samples"] == 80 and summary["missing_sec"] == pytest.approx(0.2)
    arrays, meta = load_samples(samples)
    found = arrays["match"] >= 0.8
    assert list(np.where(~found)[0]) == [30, 31]
    # The board is found where it moved to, so every crop shows the same board.
    assert [tuple(p) for p in arrays["positions"][:4]] == [
        (100, 50),
        (101, 51),
        (102, 50),
        (100, 51),
    ]
    assert not arrays["boards"][30].any() and meta["every_frames"] == 1
    export = export_score_labels(samples=samples, output=tmp_path / "score-01", count=4, seed=2)
    tasks = json.loads((tmp_path / "score-01" / "tasks.json").read_text(encoding="utf-8"))
    assert export["moments"] == len(tasks) == 4
    for task in tasks:
        frame = task["data"]["frame_index"]
        assert abs(frame - 30) > 20 and abs(frame - 31) > 20  # two seconds clear of the gap
        image = cv2.imread(str(tmp_path / "score-01" / "images" / f"board-{frame:07d}.png"))
        assert image.shape == (240, 384, 3)
    with pytest.raises(ValueError, match="usable moments"):
        export_score_labels(samples=samples, output=tmp_path / "score-02", count=40)


SYN_PANELS = {"home": [2, 8, 20, 12], "guest": [38, 8, 20, 12], "sets": [20, 26, 20, 12]}


def _text(board, text, x, y):
    cv2.putText(board, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 0.8, (70, 70, 230), 1)


def _draw(home, guest, sets_home, sets_guest):
    board = np.full((40, 60, 3), 30, np.uint8)
    for value, (px, py, _, _) in ((home, SYN_PANELS["home"]), (guest, SYN_PANELS["guest"])):
        if value < 10:
            _text(board, str(value), px + 6, py + 10)
        else:
            _text(board, str(value // 10), px + 1, py + 10)
            _text(board, str(value % 10), px + 11, py + 10)
    sx, sy = SYN_PANELS["sets"][:2]
    _text(board, str(sets_home), sx + 1, sy + 10)
    _text(board, str(sets_guest), sx + 13, sy + 10)
    return board


def _rallies(rng):
    """Two full sets and part of a third, as (home, guest, sets_home, sets_guest)."""
    states, sets = [], [0, 0]
    for _ in range(2):
        home = guest = 0
        states.append((0, 0, *sets))
        while max(home, guest) < 25 or abs(home - guest) < 2:
            if rng.random() < 0.55:
                home += 1
            else:
                guest += 1
            states.append((home, guest, *sets))
        sets[0 if home > guest else 1] += 1
        states.append((home, guest, *sets))  # the sets panel updates first
    states += [(0, 0, *sets), (1, 0, *sets), (1, 1, *sets), (2, 1, *sets)]
    return states


def test_reader_recovers_every_point_from_a_few_labels(tmp_path):
    rng = np.random.default_rng(3)
    truth = _rallies(rng)
    per_state = rng.integers(14, 25, len(truth))  # a score stays up 7-12 s
    sequence = [s for s, n in zip(truth, per_state, strict=True) for _ in range(n)]
    boards = np.stack(
        [
            np.clip(_draw(*s) + rng.normal(0, 12, (40, 60, 3)), 0, 255).astype(np.uint8)
            for s in sequence
        ]
    )
    match = np.full(len(sequence), 0.95, np.float32)
    hidden = slice(400, 412)  # the board is out of view here
    match[hidden], boards[hidden] = 0.1, 0
    layout = ScoreboardLayout("b" * 64, 0, [0, 0, 60, 40], SYN_PANELS, "tester")
    meta = {"video_sha256": "b" * 64, "fps": 30.0, "layout": asdict(layout), "every_frames": 15}
    samples = tmp_path / "samples.npz"
    np.savez_compressed(
        samples,
        frames=np.arange(len(sequence)) * 15,
        match=match,
        positions=np.zeros((len(sequence), 2), int),
        boards=boards,
        meta=np.array(json.dumps(meta)),
    )
    picked = sorted(rng.choice(np.where(match > 0.5)[0], 40, replace=False).tolist())
    tasks = []
    for i in picked:
        values = dict(zip(("home", "guest", "sets_home", "sets_guest"), sequence[i], strict=True))
        result = [
            {"from_name": k, "type": "number", "value": {"number": v}} for k, v in values.items()
        ]
        tasks.append({"data": {"sample": i}, "annotations": [{"id": 1, "result": result}]})
    unreadable = {
        "from_name": "unreadable",
        "type": "choices",
        "value": {"choices": ["cannot read"]},
    }
    tasks.append({"data": {"sample": 5}, "annotations": [{"id": 1, "result": [unreadable]}]})
    export = tmp_path / "export.json"
    export.write_text(json.dumps(tasks))
    assert len(load_score_labels(export)) == 40  # the unreadable moment is left out

    summary = read_scoreboard(samples=samples, labels=[export], output=tmp_path / "r.json", folds=4)
    # Points held out of training are read correctly. (The sets panel can only show
    # digits some fold has seen; with this few labels one fold never saw a home set.)
    fields = summary["cross_validation"]["per_field"]
    assert fields["home"] >= 0.95 and fields["guest"] >= 0.95
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["fit_to_labels"]["accuracy"] == 1.0
    expected = [
        (b[0], b[1])
        for a, b in zip(truth, truth[1:], strict=False)
        if b[:2] != a[:2] and b[:2] != (0, 0)
    ]
    assert [tuple(p["score"]) for p in report["points"]] == expected
    assert [(s["set"], s["complete"]) for s in report["sets"]] == [(1, True), (2, True), (3, False)]
    assert report["sets"][0]["final"] == list(
        truth[[i for i, s in enumerate(truth) if s[2:] != (0, 0)][0]][:2]
    )
    # A second batch goes to scores without a label, one moment in each.
    batch = export_score_labels(
        samples=samples, output=tmp_path / "score-02", count=10, reading=tmp_path / "r.json"
    )
    assert batch["reading"] == str(tmp_path / "r.json")
    tasks = json.loads((tmp_path / "score-02" / "tasks.json").read_text(encoding="utf-8"))
    chosen = [t["data"]["sample"] for t in tasks]
    assert len({sequence[i] for i in chosen}) == 10
    assert not {sequence[i] for i in chosen} & {sequence[i] for i in picked}
    with pytest.raises(ValueError, match="new report"):
        read_scoreboard(samples=samples, labels=[export], output=tmp_path / "r.json")


def test_labels_go_first_where_the_reading_may_be_wrong(tmp_path):
    # 2-1 comes 6 s after 2-0: too quick for a rally, so the reading may be wrong there.
    scores = [(0, 0, 0), (1000, 1, 0), (6000, 2, 0), (6180, 2, 1), (12000, 3, 1), (22000, 3, 2)]
    states = [
        {"frame": f, "home": h, "guest": g, "sets_home": 0, "sets_guest": 0} for f, h, g in scores
    ]
    points = [{"frame": f, "set": 1, "score": [h, g], "winner": "home"} for f, h, g in scores[1:]]
    correction = {"frame": 25000, "set": 1, "kind": "correction", "score": [3, 2]}
    report = {"points": points, "other_changes": [correction], "states": states}
    assert suspect_frames(report, 30.0) == [6180, 25000]

    export = tmp_path / "export.json"
    export.write_text("[]")
    reading = tmp_path / "read.json"
    reading.write_text(json.dumps({**report, "labels": [str(export)]}))
    frames = np.arange(0, 26000, 15)
    order = _unlabelled_scores(reading, frames, list(range(len(frames))), 30.0)

    def score(i):
        return max((s for s in scores if s[0] <= frames[i]), key=lambda s: s[0])[1:]

    # Scores within a minute of a suspect spot come first, the longest-shown first.
    assert [score(i) for i in order] == [(2, 1), (1, 0), (3, 2), (2, 0), (3, 1), (0, 0)]


def test_a_winning_point_the_board_never_showed_is_inferred():
    # Set 1 is cleared at 24:15 as the sets panel gives it to home; set 2 is cleared
    # at 10:3 with no change of sets, so nothing is inferred there.
    states = [
        (23, 15, 0, 0),
        (24, 15, 0, 0),
        (0, 0, 1, 0),
        (10, 3, 1, 0),
        (0, 0, 1, 0),
        (1, 0, 1, 0),
    ]
    timeline = score_timeline(states, np.arange(len(states)) * 15, 30.0)
    inferred = [p for p in timeline["points"] if p.get("inferred")]
    assert inferred == [
        {
            "frame": 30,
            "time": "0:01.0",
            "set": 1,
            "score": [25, 15],
            "winner": "home",
            "inferred": True,
        }
    ]
    first, second, third = timeline["sets"]
    assert first == {
        "set": 1,
        "final": [25, 15],
        "ended_frame": 30,
        "last_shown": [24, 15],
        "complete": True,
    }
    assert second["final"] == [10, 3] and not second["complete"]
    assert third == {"set": 3, "final": [1, 0], "ended_frame": None, "complete": False}


def test_labels_steer_the_reading_but_one_frame_cannot_add_two_changes():
    samples = 100
    never = np.zeros(samples, bool)

    def steady(values):
        scores = np.full((samples, MAX_POINTS + 1), -10.0)
        scores[np.arange(samples), values] = 0.0
        return scores

    # The board goes 3:2 -> 4:2, but its guest 2 reads a little more like a 3 for 30 s.
    home = steady(np.where(np.arange(samples) < 50, 3, 4))
    guest = steady(np.full(samples, 2))
    guest[10:70, 3], guest[10:70, 2] = 0.0, -0.5
    misread = decode_points(home, guest, never, dwell=12)
    assert (3, 3) in misread and (4, 3) in misread
    # Two labels in that stretch outweigh it, and the reading follows the board.
    pinned = decode_points(_pin(home, {30: 3, 60: 4}), _pin(guest, {30: 2, 60: 2}), never, dwell=12)
    assert set(pinned) == {(3, 2), (4, 2)}
    # On one frame a 6 that loses a segment looks like a 5. A lone label of that frame
    # does not make a steady reading drop a point and win it back.
    home = steady(np.full(samples, 16))
    home[:, 15] = -2.0
    guest = steady(np.full(samples, 15))
    path = decode_points(_pin(home, {50: 15}), _pin(guest, {50: 15}), never, dwell=12)
    assert set(path) == {(16, 15)}


def test_a_finished_set_takes_no_more_points():
    # The board shows 24:23 a long while, but every sample favours 28 for the guest a
    # little (a blurred 3 looks like an 8). A set is over at 24:26, so the reading
    # cannot climb to 24:28 and stays at 24:23.
    samples = 60
    never = np.zeros(samples, bool)

    def evidence(value, misread=None):
        scores = np.full((samples, MAX_POINTS + 1), -10.0)
        scores[:, value] = 0.0 if misread is None else -1.0
        if misread is not None:
            scores[:, misread] = 0.0
        return scores

    assert set(decode_points(evidence(24), evidence(23, 28), never, dwell=4)) == {(24, 23)}
    # 14:18 can be reached in a set played to 25, but a fifth set is over at 14:16.
    home, guest = evidence(14), evidence(13, 18)
    assert decode_points(home, guest, never, dwell=4)[-1] == (14, 18)
    fifth = np.ones(samples, bool)
    assert set(decode_points(home, guest, never, dwell=4, deciding=fifth)) == {(14, 13)}
