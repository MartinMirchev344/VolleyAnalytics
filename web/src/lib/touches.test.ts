import { describe, expect, it } from "vitest";

import { boxAt, cropRegion, enterAction, nextWithout, prepareBoxes, type Touch } from "./touches";

const touch = (fields: Partial<Touch> = {}): Touch => ({
  id: crypto.randomUUID(),
  rally_id: "r",
  set: 1,
  rally: 1,
  score: { home: 0, away: 1 },
  rally_start_sec: 20,
  rally_end_sec: 30,
  sequence: 1,
  skill: "attack",
  model_skill: null,
  grade: "kill",
  model_grade: null,
  checked_grade: null,
  source: "model",
  confidence: 0.9,
  video_sec: 28,
  rejected: false,
  checked_by_person: false,
  jersey: null,
  clip: { start: 27, end: 29, at: 28 },
  suggestion: null,
  why: null,
  ...fields,
});

describe("touch helpers", () => {
  it("turns what was typed into a decision", () => {
    expect(enterAction(touch(), "7")).toEqual({ kind: "assign", jersey: 7, then: "next" });
    expect(enterAction(touch(), " ")).toEqual({ kind: "next" });
    expect(enterAction(touch({ jersey: 7 }), "")).toEqual({ kind: "assign", jersey: null, then: "stay" });
    expect(enterAction(touch({ jersey: 7 }), "7")).toEqual({ kind: "next" });
    expect(enterAction(touch({ rejected: true }), "7")).toEqual({ kind: "next" });
    expect(enterAction(touch(), "100").kind).toBe("error");
    expect(enterAction(touch(), "a").kind).toBe("error");
  });

  it("finds the next touch without a number", () => {
    const list = [touch({ jersey: 1 }), touch({ rejected: true }), touch({ jersey: 2 }), touch()];
    expect(nextWithout(list, 0)).toBe(3);
    expect(nextWithout(list, 3)).toBe(3);
  });

  it("holds the player box at the ends of its frames, within the clip only", () => {
    const boxes = prepareBoxes({ t: { half: "near", boxes: { "280": [1, 2, 3, 4], "281": [2, 3, 4, 5] } } })["t"];
    const t = touch();
    expect(boxAt(t, boxes, 281, 28.1)).toEqual([2, 3, 4, 5]);
    expect(boxAt(t, boxes, 290, 28.9)).toEqual([2, 3, 4, 5]);
    expect(boxAt(t, boxes, 270, 27.0)).toEqual([1, 2, 3, 4]);
    expect(boxAt(t, boxes, 400, 40)).toBeNull();
  });

  it("zooms around the box or a clicked point, inside the picture", () => {
    const [x, y, w, h] = cropRegion([600, 300, 660, 420], null, 1280, 720, 0.75) ?? [];
    expect(h).toBeCloseTo(180);
    expect(w).toBeCloseTo(135);
    expect(x).toBeCloseTo(630 - 135 / 2);
    expect(y).toBeCloseTo(360 - 90);
    // A click in the corner keeps the region inside the picture.
    expect(cropRegion(null, { x: 0, y: 0 }, 1280, 720, 0.75)).toEqual([0, 0, 180, 240]);
    expect(cropRegion(null, null, 1280, 720, 0.75)).toBeNull();
  });
});
