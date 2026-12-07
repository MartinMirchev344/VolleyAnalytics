"""Read the match score from the arena scoreboard in a fixed-camera recording.

At 720p a scoreboard digit is only about 11 pixels tall, too small for general OCR. The
reader therefore works from this board's own appearance: the board is found on every
sampled frame by template matching (so small camera shifts and a moved camera are
handled), a person types the score shown at a few dozen sampled moments, and the
reader learns the digit shapes from those labels.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from volleyanalytics.provenance import require_video_permission
from volleyanalytics.video import inspect_video, open_video, reference_frame

PANELS = ("home", "guest", "sets")
BOARD_MATCH = 0.8  # template match score below which the board counts as not visible
# A point this soon after the previous one is likely a misread (a serve, a rally and the
# scorer's update take longer); labels go first to scores this close to such a spot.
QUICK_POINT_SEC = 10.0
SUSPECT_SEC = 60.0

SCORE_LABEL_CONFIG = """<View>
  <Header value="Type the score shown on the board. Tick the box if it cannot be read."/>
  <Image name="board" value="$image" zoom="true"/>
  <Number name="home" toName="board" min="0" max="60" placeholder="home points (left)"/>
  <Number name="guest" toName="board" min="0" max="60" placeholder="guest points (right)"/>
  <Number name="sets_home" toName="board" min="0" max="5" placeholder="sets won, home"/>
  <Number name="sets_guest" toName="board" min="0" max="5" placeholder="sets won, guest"/>
  <Choices name="unreadable" toName="board">
    <Choice value="cannot read"/>
  </Choices>
</View>
"""


@dataclass(frozen=True)
class ScoreboardLayout:
    """Where the board and its panels are, from one reference frame.

    `board` is [x, y, width, height] in pixels of the reference frame; each panel box
    is relative to the board's top-left corner. `home` and `guest` hold the points,
    `sets` the sets won (home on the left).
    """

    source_sha256: str
    reference_frame: int
    board: list[int]
    panels: dict[str, list[int]]
    author: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("Unsupported scoreboard layout version.")
        if self.reference_frame < 0 or not self.author.strip():
            raise ValueError("Layout needs a nonnegative reference frame and an author.")
        x, y, width, height = self.board
        if x < 0 or y < 0 or width < 8 or height < 8:
            raise ValueError("The board box must lie in the frame and be at least 8 px.")
        if set(self.panels) != set(PANELS):
            raise ValueError(f"Layout needs exactly these panels: {list(PANELS)}.")
        for name, (px, py, pw, ph) in self.panels.items():
            if px < 0 or py < 0 or pw < 2 or ph < 2 or px + pw > width or py + ph > height:
                raise ValueError(f"Panel {name} must lie inside the board box.")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ScoreboardLayout":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def parse_box(text: str) -> list[int]:
    """'x,y,w,h' in pixels."""
    parts = text.split(",")
    if len(parts) != 4 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"Box {text!r} must look like 622,186,94,58.")
    return [int(p) for p in parts]


def create_layout(
    *,
    video: Path,
    permission: Path,
    frame_index: int,
    board: list[int],
    panels: dict[str, list[int]],
    author: str,
    output: Path,
) -> dict:
    """Record the board's position and write a preview image to check it."""
    require_video_permission(video, permission)
    if output.exists():
        raise ValueError("Layout output exists; choose a new versioned filename.")
    info = inspect_video(video)
    layout = ScoreboardLayout(info.sha256, frame_index, board, panels, author)
    x, y, width, height = board
    if x + width > info.width or y + height > info.height:
        raise ValueError("The board box reaches outside the frame.")
    image = reference_frame(video, frame_index)
    crop = image[y : y + height, x : x + width].copy()
    for px, py, pw, ph in panels.values():
        cv2.rectangle(crop, (px, py), (px + pw - 1, py + ph - 1), (0, 255, 0), 1)
    layout.save(output)
    preview = output.with_suffix(".png")
    cv2.imwrite(str(preview), cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    return {"saved": str(output), "preview": str(preview)}


def locate_board(gray: np.ndarray, template: np.ndarray) -> tuple[float, int, int]:
    """(match score, x, y) of the best template position in a grayscale frame."""
    result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(result)
    return float(best), int(x), int(y)


def sample_scoreboard(
    *, video: Path, permission: Path, layout_path: Path, output: Path, every_sec: float = 0.5
) -> dict:
    """Find the board on a frame every `every_sec` and save the board crops (.npz).

    Frames are decoded in order, so sample indices are exact. Where the board is not
    found (camera moving, something in front of it) the crop is left black.
    """
    require_video_permission(video, permission)
    if output.exists():
        raise ValueError("Use a new samples file; earlier ones stay unchanged.")
    layout = ScoreboardLayout.load(layout_path)
    info = inspect_video(video)
    if layout.source_sha256 != info.sha256:
        raise ValueError("The scoreboard layout belongs to a different video.")
    step = max(1, round(every_sec * info.fps))
    x, y, width, height = layout.board
    reference = reference_frame(video, layout.reference_frame)
    template = cv2.cvtColor(reference[y : y + height, x : x + width], cv2.COLOR_BGR2GRAY)
    frames, scores, positions, boards = [], [], [], []
    capture = open_video(video)
    try:
        index = 0
        while capture.grab():
            if index % step == 0:
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode frame {index}.")
                score, bx, by = locate_board(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), template)
                crop = np.zeros((height, width, 3), np.uint8)
                if score >= BOARD_MATCH:
                    crop = image[by : by + height, bx : bx + width]
                frames.append(index)
                scores.append(score)
                positions.append((bx, by))
                boards.append(crop)
            index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError("No frames decoded.")
    found = np.array(scores) >= BOARD_MATCH
    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        "video_sha256": info.sha256,
        "fps": info.fps,
        "layout": asdict(layout),
        "every_frames": step,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        frames=np.array(frames),
        match=np.array(scores, dtype=np.float32),
        positions=np.array(positions),
        boards=np.stack(boards),
        meta=np.array(json.dumps(meta)),
    )
    return {
        "samples": len(frames),
        "board_found": round(float(found.mean()), 4),
        "missing_sec": round(float((~found).sum()) * step / info.fps, 1),
        "saved": str(output),
    }


def load_samples(path: Path) -> tuple[dict, dict]:
    """(arrays, metadata) from a samples file."""
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files if key != "meta"}
        meta = json.loads(str(data["meta"]))
    return arrays, meta


def suspect_frames(report: dict, fps: float) -> list[int]:
    """Where a reading may have misread the board: each correction, and each point that
    came sooner after the previous one than a serve, a rally and the update can take."""
    quick = round(QUICK_POINT_SEC * fps)
    points = report["points"]
    spots = [c["frame"] for c in report["other_changes"] if c["kind"] == "correction"]
    spots += [
        b["frame"]
        for a, b in zip(points, points[1:], strict=False)
        if a["set"] == b["set"] and b["frame"] - a["frame"] < quick
    ]
    return sorted(spots)


def _unlabelled_scores(
    reading: Path, frames: np.ndarray, usable: list[int], fps: float
) -> list[int]:
    """One moment in each score of a reading that has no label yet: scores near a spot
    where the reading may be wrong first (`suspect_frames`), then rarest digits first.

    Digit shapes are learned from labels, so a label where the reader went wrong, or on
    digits seldom labelled, teaches it most.
    """
    report = json.loads(reading.read_text(encoding="utf-8"))
    labelled = load_score_labels(*(Path(p) for p in report["labels"]))
    seen: dict[tuple, int] = {}
    for values in labelled.values():
        for name in FIELDS:
            for digit in str(values[name]):
                seen[(name, digit)] = seen.get((name, digit), 0) + 1
    spots = suspect_frames(report, fps)
    near = round(SUSPECT_SEC * fps)
    starts = [int(np.searchsorted(frames, s["frame"])) for s in report["states"]]
    open_set = set(usable)
    candidates = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(frames)
        inside = [i for i in range(start, end) if i in open_set]
        if not inside or any(start <= i < end for i in labelled):
            continue
        state = report["states"][k]
        rarity = min(seen.get((f, d), 0) for f in POINT_FIELDS for d in str(state[f]))
        first, last = int(frames[start]), int(frames[end - 1])
        suspect = any(first - near <= spot <= last + near for spot in spots)
        candidates.append((not suspect, rarity, -(end - start), inside[len(inside) // 2]))
    # Suspect scores first; then rarest digits; among equals, scores that stayed up
    # longest (surest reading).
    candidates.sort(key=lambda c: c[:3])
    return [c[3] for c in candidates]


def export_score_labels(
    *,
    samples: Path,
    output: Path,
    count: int = 60,
    seed: int = 1,
    scale: int = 6,
    reading: Path | None = None,
) -> dict:
    """Enlarged board images at `count` moments, for Label Studio.

    Without `reading` the moments are spread over the match. With a `scoreboard-read`
    report, each moment is in a different score that has no label yet, preferring
    scores near a correction or a too-quick point (where the reading may be wrong), then
    scores whose digits are seldom labelled. Moments are only taken where the board is
    visible for two seconds either side, so the labelled score is the one the board
    shows around that frame.
    """
    if output.exists():
        raise ValueError("Use a new batch directory; earlier batches stay unchanged.")
    arrays, meta = load_samples(samples)
    found = arrays["match"] >= BOARD_MATCH
    margin = max(1, round(2 * meta["fps"] / meta["every_frames"]))
    usable = [
        i for i in range(margin, len(found) - margin) if found[i - margin : i + margin + 1].all()
    ]
    if reading is not None:
        usable = _unlabelled_scores(reading, arrays["frames"], usable, meta["fps"])
    if count < 1 or len(usable) < count:
        raise ValueError(f"Only {len(usable)} usable moments for {count} labels.")
    if reading is not None:
        picks = sorted(usable[:count])
    else:
        rng = np.random.default_rng(seed)
        edges = np.linspace(0, len(usable), count + 1).round().astype(int)
        picks = [usable[int(rng.integers(edges[k], edges[k + 1]))] for k in range(count)]
    images = output / "images"
    images.mkdir(parents=True)
    tasks = []
    for i in picks:
        frame = int(arrays["frames"][i])
        name = f"board-{frame:07d}.png"
        board = arrays["boards"][i]
        cv2.imwrite(
            str(images / name),
            cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
        )
        tasks.append(
            {
                "data": {
                    "image": f"/data/local-files/?d={output.name}/images/{name}",
                    "frame_index": frame,
                    "sample": i,
                    "timestamp_sec": round(frame / meta["fps"], 3),
                }
            }
        )
    (output / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n", encoding="utf-8")
    (output / "label-config.xml").write_text(SCORE_LABEL_CONFIG, encoding="utf-8")
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "samples": str(samples),
        "video_sha256": meta["video_sha256"],
        "moments": len(tasks),
        **({"reading": str(reading)} if reading else {"seed": seed}),
    }
    (output / "batch.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# Reading: digit shapes are learned from the labelled moments, every possible score is
# drawn from them, and the most likely score sequence over the whole match is chosen.
# A volleyball score changes by one point for one side at a time and resets only at a
# new set, so a digit misread on a few frames cannot survive the sequence.

SCALE = 3  # panels are enlarged this much before comparing shapes
MAX_POINTS = 45
MAX_SETS = 3
POINT_FIELDS = ("home", "guest")
SET_FIELDS = ("sets_home", "sets_guest")
RESET_WINDOW_SEC = 90.0  # points may reset to 0:0 this close to a change of sets
UNSEEN = -1e6  # log-likelihood of a value whose digits were never labelled
MIN_SCORE_SEC = 6.0  # a score stays on the board at least this long
FRAME_EVIDENCE = 4.0  # most one sample can favour one value over another (log scale)
LABEL_EVIDENCE = 30.0  # how much a labelled moment counts against other values (log scale)
SHIFT_PX = 1  # how far a panel may sit from where the board was found
BLANK_CONTRAST = 0.4  # an unlit panel has under this share of a lit one's contrast


def load_score_labels(*exports: Path) -> dict[int, dict]:
    """Labelled score per sample index from one or more Label Studio exports.

    Moments marked "cannot read", or missing any of the four numbers, are left out.
    """
    tasks = []
    for export_path in exports:
        batch = json.loads(export_path.read_text(encoding="utf-8"))
        if not isinstance(batch, list):
            raise ValueError("Expected a Label Studio JSON export (a list of tasks).")
        tasks += batch
    labels: dict[int, dict] = {}
    for task in tasks:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        latest = max(annotations, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0))
        values, unreadable = {}, False
        for item in latest.get("result", []):
            if item.get("type") == "number":
                values[item["from_name"]] = int(item["value"]["number"])
            elif item.get("type") == "choices" and item["value"].get("choices"):
                unreadable = True
        if unreadable or set(values) != {*POINT_FIELDS, *SET_FIELDS}:
            continue
        if not all(0 <= values[f] <= MAX_POINTS for f in POINT_FIELDS) or not all(
            0 <= values[f] <= MAX_SETS for f in SET_FIELDS
        ):
            raise ValueError(f"Implausible score {values} in the export.")
        sample = int(task["data"]["sample"])
        if labels.get(sample, values) != values:
            raise ValueError(f"Sample {sample} is labelled {labels[sample]} and {values}.")
        labels[sample] = values
    return labels


def panel_images(boards: np.ndarray, box: list[int], size: tuple[int, int]) -> np.ndarray:
    """Brightest colour channel of each panel, enlarged to `size` (width, height)."""
    x, y, width, height = box
    out = np.empty((len(boards), size[1], size[0]), np.float32)
    for i, board in enumerate(boards):
        crop = board[y : y + height, x : x + width].max(axis=2)
        out[i] = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    return out


@dataclass
class DigitModel:
    """Digit shapes and cell positions for one kind of panel (points or sets)."""

    background: np.ndarray
    width: int
    cells: dict[str, int]
    digits: dict[int, np.ndarray]

    def render(self, layout: tuple[tuple[str, int], ...]) -> np.ndarray | None:
        """The panel showing these digits, or None if a digit was never labelled."""
        image = self.background.copy()
        for cell, digit in layout:
            if digit not in self.digits:
                return None
            x = self.cells[cell]
            image[:, x : x + self.width] = self.digits[digit]
        return image

    def describe(self) -> dict:
        return {"cells": self.cells, "cell_width": self.width, "digits": sorted(self.digits)}


def points_layout(value: int) -> tuple[tuple[str, int], ...]:
    """A points panel centres a single digit and shows two digits side by side."""
    return (("single", value),) if value < 10 else (("tens", value // 10), ("units", value % 10))


def sets_layout(value: tuple[int, int]) -> tuple[tuple[str, int], ...]:
    return (("left", value[0]), ("right", value[1]))


def learn_model(
    images: np.ndarray, layouts: list, background: np.ndarray, width: int
) -> DigitModel:
    """Digit shapes from labelled panels; `layouts` gives the (cell, digit) pairs shown.

    The cells (a centred digit, tens, units) share one set of digit shapes, so their
    positions are aligned with each other: each cell in turn moves to where its crops
    best match the digit shapes learned from the other cells.
    """
    examples: dict[str, list] = {}
    for image, layout in zip(images, layouts, strict=True):
        for cell, digit in layout:
            examples.setdefault(cell, []).append((image, digit))
    span = images.shape[2] - width
    defaults = {"single": span // 2, "tens": 0, "units": span, "left": 0, "right": span}
    # Two digits sit against the panel's edges, so their cells start there; a single
    # digit starts centred on where its lit pixels are (boards centre it or align it
    # right).
    cells = {c: defaults[c] for c in examples}
    if "single" in examples:
        lit = np.clip(
            np.mean([image for image, _ in examples["single"]], axis=0) - background, 0, None
        )
        column = lit.sum(axis=0)
        centre = float((column * np.arange(len(column))).sum() / max(column.sum(), 1e-6))
        cells["single"] = int(np.clip(round(centre - width / 2), 0, span))

    def shapes(skip: str | None = None) -> dict[int, np.ndarray]:
        patches: dict[int, list] = {}
        for cell, pairs in examples.items():
            if cell != skip:
                for image, digit in pairs:
                    patches.setdefault(digit, []).append(
                        image[:, cells[cell] : cells[cell] + width]
                    )
        return {d: np.mean(p, axis=0) for d, p in patches.items()}

    start, reach = dict(cells), max(1, width // 4)
    for _ in range(3):
        for cell, pairs in examples.items():
            others = shapes(skip=cell)
            usable = [(image, d) for image, d in pairs if d in others]
            if not usable:
                continue
            near = [
                x for x in range(start[cell] - reach, start[cell] + reach + 1) if 0 <= x <= span
            ]
            errors = [
                sum(((image[:, x : x + width] - others[d]) ** 2).sum() for image, d in usable)
                for x in near
            ]
            # Each cell only moves a little: a cell could otherwise slide onto another
            # cell's digit (the guest sets digit is "0" all match, for example).
            cells[cell] = near[int(np.argmin(errors))]
    digits = shapes()
    for cell, default in defaults.items():
        cells.setdefault(cell, default)
    return DigitModel(background, width, cells, digits)


def _distances(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    flat = images.reshape(len(images), -1).astype(np.float64)
    return (flat**2).sum(1)[:, None] - 2 * flat @ templates.T + (templates**2).sum(1)[None]


def log_likelihoods(
    images: np.ndarray, renders: list[np.ndarray | None], noise: float, valid: np.ndarray
) -> np.ndarray:
    """(samples x values) log-likelihood of each rendered value; 0 where the board is unseen.

    The board is located to the nearest pixel, so each value is scored at the best
    shift of the panel within SHIFT_PX. Pixels of the enlarged panel are not
    independent, so squared errors are divided by SCALE**2 (one term per original pixel).
    """
    scores = np.full((len(images), len(renders)), UNSEEN)
    known = [i for i, r in enumerate(renders) if r is not None]
    templates = np.stack([renders[i].reshape(-1) for i in known]).astype(np.float64)
    reach = SHIFT_PX * SCALE
    height, width = images.shape[1:]
    padded = np.pad(images, ((0, 0), (reach, reach), (reach, reach)), mode="edge")
    distance = np.full((len(images), len(known)), np.inf)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            moved = padded[:, dy : dy + height, dx : dx + width]
            distance = np.minimum(distance, _distances(moved, templates))
    scores[:, known] = -distance / (2 * noise**2 * SCALE**2)
    scores[~valid] = 0.0
    return scores


def _contrast(images: np.ndarray) -> np.ndarray:
    flat = images.reshape(len(images), -1)
    return np.percentile(flat, 95, axis=1) - np.percentile(flat, 30, axis=1)


def blank(images: np.ndarray, valid: np.ndarray, lit: list[int]) -> np.ndarray:
    """Samples where the panel looks unlit (the board switched off after the match).

    An unlit panel has almost no contrast; a lit one, as on the labelled moments
    `lit`, has several times more.
    """
    contrast = _contrast(images)
    return valid & (contrast < BLANK_CONTRAST * np.median(contrast[lit]))


def calibrate(scores: np.ndarray, truth: list[int]) -> float:
    """Temperature that makes per-frame scores honest probabilities on labelled frames.

    Neighbouring pixels and the learned digit shapes share errors, so raw likelihoods
    are far too confident; one misread frame would then outvote the score rules.
    """
    best, best_t = -np.inf, 1.0
    for temperature in np.geomspace(1, 1000, 31):
        z = scores / temperature
        z = z - z.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        fit = log_p[np.arange(len(truth)), truth].mean()
        if fit > best:
            best, best_t = fit, float(temperature)
    return best_t


def noise_level(images: np.ndarray, renders: list[np.ndarray]) -> float:
    """Typical pixel difference between labelled panels and their rendered values."""
    residual = np.concatenate([(i - r).reshape(-1) for i, r in zip(images, renders, strict=True)])
    return max(float(residual.std()), 1.0)


def decode_sets(scores: np.ndarray, keys: list[tuple[int, int]], change: float = 1e-4) -> list:
    """Most likely sets-won sequence: each step stays or one side gains a set."""
    index = {k: i for i, k in enumerate(keys)}
    stay, step = np.log(1 - 2 * change), np.log(change)
    sources = [[index[p] for p in ((a - 1, b), (a, b - 1)) if p in index] for a, b in keys]
    value = scores[0].copy()
    back = np.zeros(scores.shape, np.int32)
    for t in range(1, len(scores)):
        new = value + stay
        source = np.arange(len(keys))
        for i, options in enumerate(sources):
            for j in options:
                if value[j] + step > new[i]:
                    new[i], source[i] = value[j] + step, j
        value, back[t] = new + scores[t], source
    path = [int(np.argmax(value))]
    for t in range(len(scores) - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return [keys[i] for i in reversed(path)]


def set_rules(size: int, number: int) -> tuple[np.ndarray, np.ndarray]:
    """(finished, possible) over (home, guest) points for set `number`.

    A set is finished once one side has 25 (15 in a fifth set) and leads by two. A
    score is possible if points one at a time reach it from 0:0 without passing a
    finished score: 24:26 ends a set, so 24:28 is never shown.
    """
    finished = np.array([[_complete(h, g, number) for g in range(size)] for h in range(size)])
    possible = np.zeros((size, size), bool)
    possible[0, 0] = True
    for h in range(size):
        for g in range(size):
            from_home = h > 0 and possible[h - 1, g] and not finished[h - 1, g]
            from_guest = g > 0 and possible[h, g - 1] and not finished[h, g - 1]
            possible[h, g] |= from_home or from_guest
    return finished, possible


def decode_points(
    home: np.ndarray,
    guest: np.ndarray,
    reset_allowed: np.ndarray,
    dwell: int = 1,
    deciding: np.ndarray | None = None,
    point: float = 1 / 40,
    correction: float = 1e-7,
    reset: float = 1e-2,
    stray_reset: float = 1e-12,
) -> list[tuple[int, int]]:
    """Most likely (home, guest) points sequence.

    A score stays up for at least `dwell` samples (a rally and the scorer's update take
    longer than that), so flicker between similar digits cannot pass as points. Then
    the score stays, one side gains a point, rarely one side loses a point (the scorer
    correcting a mistake), or it resets to 0:0, which is likely only where
    `reset_allowed` (around a change of sets). A finished set takes no more points and
    a score no set can reach is never read (see `set_rules`; a fifth set where
    `deciding`), so a digit misread for a while cannot climb past the end of a set.
    """
    size, last = home.shape[1], max(1, dwell) - 1
    rules = {number: set_rules(size, number) for number in (1, 5)}

    def rule(t: int) -> tuple[np.ndarray, np.ndarray]:
        return rules[5 if deciding is not None and deciding[t] else 1]

    stay = np.log(1 - point - 2 * correction)
    gain, undo = np.log(point / 2), np.log(correction)
    # value[c]: best path ending in each (home, guest) whose score has been up c+1 samples
    # (the last slot also holds longer ones). Only the last slot may change score.
    value = np.full((last + 1, size, size), -np.inf)
    value[last] = np.where(rule(0)[1], home[0][:, None] + guest[0][None, :], -np.inf)
    # Moves into a new score: 1 home+1, 2 guest+1, 3 home-1, 4 guest-1, 5 reset.
    moved = np.zeros((len(home), size, size), np.int8)
    from_last = np.zeros((len(home), size, size), bool)  # last slot came from the last slot
    reset_from = np.zeros(len(home), np.int64)
    options = np.empty((6, size, size))
    for t in range(1, len(home)):
        settled = value[last]
        finished, possible = rule(t)
        options.fill(-np.inf)
        options[1, 1:, :] = np.where(finished[:-1, :], -np.inf, settled[:-1, :] + gain)
        options[2, :, 1:] = np.where(finished[:, :-1], -np.inf, settled[:, :-1] + gain)
        options[3, :-1, :] = settled[1:, :] + undo
        options[4, :, :-1] = settled[:, 1:] + undo
        reset_from[t] = int(np.argmax(settled))
        options[5, 0, 0] = settled.flat[reset_from[t]] + np.log(
            reset if reset_allowed[t] else stray_reset
        )
        choice = options[1:].argmax(axis=0) + 1
        fresh = np.take_along_axis(options, choice[None], 0)[0]
        new = np.empty_like(value)
        if last == 0:
            keep = settled + stay
            from_last[t] = keep >= fresh
            new[0] = np.where(from_last[t], keep, fresh)
            moved[t] = np.where(from_last[t], 0, choice)
        else:
            new[0] = fresh
            moved[t] = choice
            new[1:last] = value[: last - 1]
            older = np.maximum(value[last - 1], settled + stay)
            from_last[t] = settled + stay >= value[last - 1]
            new[last] = older
        value = new + home[t][None, :, None] + guest[t][None, None, :]
        value[:, ~possible] = -np.inf
    slot, h, g = (int(v) for v in np.unravel_index(int(np.argmax(value)), value.shape))
    path = [(h, g)]
    steps = {1: (-1, 0), 2: (0, -1), 3: (1, 0), 4: (0, 1)}
    for t in range(len(home) - 1, 0, -1):
        if last == 0:
            move = int(moved[t][h, g])
        elif slot == 0:
            move, slot = int(moved[t][h, g]), last
        elif slot == last and from_last[t][h, g]:
            move = 0
        else:
            move, slot = 0, slot - 1
        if move == 5:
            h, g = (int(v) for v in np.unravel_index(int(reset_from[t]), (size, size)))
        elif move:
            h, g = h + steps[move][0], g + steps[move][1]
        path.append((h, g))
    return list(reversed(path))


def _cap(scores: np.ndarray, limit: float = FRAME_EVIDENCE) -> np.ndarray:
    """Limit how strongly one sample can prefer a value (a ball in front of the board)."""
    return np.maximum(scores, scores.max(axis=1, keepdims=True) - limit)


def _pin(scores: np.ndarray, known: dict[int, int]) -> np.ndarray:
    """A labelled moment shows a known value; every other value there loses
    LABEL_EVIDENCE. Two labels outweigh a long stretch of misread digits, but a lone
    label cannot make a steady reading drop a point and win it back: on one frame a 6
    can lose a segment and look like a 5."""
    pinned = scores.copy()
    for sample, value in known.items():
        pinned[sample] = -LABEL_EVIDENCE
        pinned[sample, value] = 0.0
    return pinned


def _fit_and_decode(
    panels: dict, valid: np.ndarray, labels: dict[int, dict], window: int, sample_sec: float
):
    ids = sorted(labels)
    models: dict[str, DigitModel] = {}
    for name in POINT_FIELDS:
        stack = panels[name][valid]
        models[name] = learn_model(
            panels[name][ids],
            [points_layout(labels[i][name]) for i in ids],
            np.percentile(stack[:: max(1, len(stack) // 2000)], 20, axis=0),
            round(panels[name].shape[2] * 0.5),
        )
    # A digit never labelled on one panel borrows its shape from the other (same font).
    for name, other in (POINT_FIELDS, POINT_FIELDS[::-1]):
        for digit, shape in models[other].digits.items():
            models[name].digits.setdefault(digit, shape)
    sets_values = [(labels[i]["sets_home"], labels[i]["sets_guest"]) for i in ids]
    stack = panels["sets"][valid]
    models["sets"] = learn_model(
        panels["sets"][ids],
        [sets_layout(v) for v in sets_values],
        np.percentile(stack[:: max(1, len(stack) // 2000)], 20, axis=0),
        round(panels["sets"].shape[2] * 0.4),
    )
    set_keys = [(a, b) for a in range(MAX_SETS + 1) for b in range(MAX_SETS + 1)]
    set_renders = [models["sets"].render(sets_layout(k)) for k in set_keys]
    set_noise = noise_level(
        panels["sets"][ids], [set_renders[set_keys.index(v)] for v in sets_values]
    )
    set_scores = log_likelihoods(panels["sets"], set_renders, set_noise, valid)
    set_blank = blank(panels["sets"], valid, ids)
    set_scores[set_blank] = 0.0
    set_temperature = calibrate(set_scores[ids], [set_keys.index(v) for v in sets_values])
    set_known = {i: set_keys.index(v) for i, v in zip(ids, sets_values, strict=True)}
    set_path = decode_sets(_pin(_cap(set_scores / set_temperature), set_known), set_keys)
    changes = [t for t in range(1, len(set_path)) if set_path[t] != set_path[t - 1]]
    reset_allowed = np.zeros(len(set_path), bool)
    for t in changes:
        reset_allowed[max(0, t - window) : t + window] = True
    scores, blanks, calibration = {}, [], {}
    for name in POINT_FIELDS:
        renders = [models[name].render(points_layout(v)) for v in range(MAX_POINTS + 1)]
        truth = [labels[i][name] for i in ids]
        noise = noise_level(panels[name][ids], [renders[v] for v in truth])
        raw = log_likelihoods(panels[name], renders, noise, valid)
        blanks.append(blank(panels[name], valid, ids))
        temperature = calibrate(raw[ids], truth)
        scores[name] = _cap(raw / temperature)
        calibration[name] = {"noise": noise, "temperature": temperature}
    points_blank = blanks[0] & blanks[1]
    for name in POINT_FIELDS:
        scores[name][points_blank] = 0.0
        scores[name] = _pin(scores[name], {i: labels[i][name] for i in ids})
    dwell = max(1, round(MIN_SCORE_SEC / sample_sec))
    # Sets won + 1 is the set played; the sets panel often changes before the last point
    # of a set shows, so a fifth set is only assumed away from a change of sets.
    deciding = np.array([sum(s) + 1 >= 5 for s in set_path]) & ~reset_allowed
    point_path = decode_points(scores["home"], scores["guest"], reset_allowed, dwell, deciding)
    states = [(*p, *s) for p, s in zip(point_path, set_path, strict=True)]
    calibration["sets"] = {"noise": set_noise, "temperature": set_temperature}
    calibration["blank_samples"] = {"points": int(points_blank.sum()), "sets": int(set_blank.sum())}
    return states, {k: m.describe() for k, m in models.items()}, calibration


FIELDS = (*POINT_FIELDS, *SET_FIELDS)


def _agreement(states: list[tuple], labels: dict[int, dict], ids: list[int]) -> dict:
    fields = {f: sum(states[i][k] == labels[i][f] for i in ids) for k, f in enumerate(FIELDS)}
    exact = sum(all(states[i][k] == labels[i][f] for k, f in enumerate(FIELDS)) for i in ids)
    wrong = [
        {"sample": i, "labelled": labels[i], "read": dict(zip(FIELDS, states[i], strict=True))}
        for i in ids
        if any(states[i][k] != labels[i][f] for k, f in enumerate(FIELDS))
    ]
    return {
        "moments": len(ids),
        "exact": exact,
        "accuracy": exact / len(ids) if ids else None,
        "per_field": {f: n / len(ids) for f, n in fields.items()} if ids else {},
        "wrong": wrong,
    }


def _complete(home: int, guest: int, number: int) -> bool:
    target = 15 if number == 5 else 25
    return max(home, guest) >= target and abs(home - guest) >= 2


def score_timeline(states: list[tuple], frames: np.ndarray, fps: float) -> dict:
    """Points won, score changes the rules cannot explain, and set results.

    Scorers often clear the board straight after the last rally, so the winning
    score never shows. When the sets panel gives that set to one side and one more
    point for it completes the set, that point is counted and marked as inferred.
    """

    def clock(frame: int) -> str:
        seconds = frame / fps
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}"

    points, other, sets = [], [], []
    current = states[0][2] + states[0][3] + 1  # set being played (sets won + 1)
    sets_at_start = states[0][2:]
    for t in range(1, len(states)):
        (h0, g0), (h1, g1) = states[t - 1][:2], states[t][:2]
        if (h0, g0) == (h1, g1):
            continue
        frame = int(frames[t])
        event = {"frame": frame, "time": clock(frame), "set": current, "score": [h1, g1]}
        if (h1, g1) == (h0 + 1, g0) or (h1, g1) == (h0, g0 + 1):
            points.append({**event, "winner": "home" if h1 > h0 else "guest"})
        elif (h1, g1) == (0, 0):
            entry = {"set": current, "final": [h0, g0], "ended_frame": frame}
            gained = [b - a for a, b in zip(sets_at_start, states[t][2:], strict=True)]
            if gained in ([1, 0], [0, 1]) and not _complete(h0, g0, current):
                home_won = gained[0] == 1
                final = [h0 + home_won, g0 + (not home_won)]
                if _complete(*final, current):
                    winner = "home" if home_won else "guest"
                    points.append({**event, "score": final, "winner": winner, "inferred": True})
                    entry = {**entry, "final": final, "last_shown": [h0, g0]}
            sets.append(entry)
            other.append({**event, "kind": "reset"})
            current += 1
            sets_at_start = states[t][2:]
        else:
            other.append({**event, "kind": "correction", "from": [h0, g0]})
    h, g = states[-1][:2]
    if (h, g) != (0, 0):
        sets.append({"set": current, "final": [h, g], "ended_frame": None})
    for entry in sets:
        entry["complete"] = _complete(*entry["final"], entry["set"])
    return {"points": points, "other_changes": other, "sets": sets}


def read_scoreboard(*, samples: Path, labels: list[Path], output: Path, folds: int = 5) -> dict:
    """Read the score through the match; writes a JSON report to `output`.

    Accuracy is measured first by cross-validation: the labelled moments are split into
    `folds` groups, and each group is read by a model learned without it. The final
    reading then uses every label.
    """
    if output.exists():
        raise ValueError("Use a new report path; earlier reports stay unchanged.")
    arrays, meta = load_samples(samples)
    layout = ScoreboardLayout(**meta["layout"])
    labelled = load_score_labels(*labels)
    if len(labelled) < 10:
        raise ValueError(f"Only {len(labelled)} readable labelled moments; label at least 10.")
    valid = arrays["match"] >= BOARD_MATCH
    _, _, pw, ph = layout.panels["home"]
    _, _, sw, sh = layout.panels["sets"]
    panels = {
        name: panel_images(
            arrays["boards"],
            layout.panels[name],
            (sw * SCALE, sh * SCALE) if name == "sets" else (pw * SCALE, ph * SCALE),
        )
        for name in PANELS
    }
    sample_sec = meta["every_frames"] / meta["fps"]
    window = round(RESET_WINDOW_SEC / sample_sec)
    ids = sorted(labelled)
    held_out: dict[int, tuple] = {}
    for k in range(folds):
        test = ids[k::folds]
        train = {i: labelled[i] for i in ids if i not in test}
        states, _, _ = _fit_and_decode(panels, valid, train, window, sample_sec)
        held_out.update({i: states[i] for i in test})
    cross = _agreement(held_out, labelled, ids)
    states, models, calibration = _fit_and_decode(panels, valid, labelled, window, sample_sec)
    timeline = score_timeline(states, arrays["frames"], meta["fps"])
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "samples": str(samples),
        "labels": [str(path) for path in labels],
        "video_sha256": meta["video_sha256"],
        "cross_validation": {"folds": folds, **cross},
        "fit_to_labels": _agreement(states, labelled, ids),
        "models": models,
        "calibration": calibration,
        **timeline,
        "states": [
            {"frame": int(arrays["frames"][t]), **dict(zip(FIELDS, states[t], strict=True))}
            for t in range(len(states))
            if t == 0 or states[t] != states[t - 1]
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {
        "cross_validation": {k: v for k, v in report["cross_validation"].items() if k != "wrong"},
        "points": len(timeline["points"]),
        "other_changes": len(timeline["other_changes"]),
        "sets": timeline["sets"],
    }
