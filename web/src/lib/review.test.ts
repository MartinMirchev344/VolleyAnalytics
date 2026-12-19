import { describe, expect, it } from "vitest";

import { mixUps, nextAfterDecision, rallyStatus, step, type RallyEntry } from "./review";

const rally = (fields: Partial<RallyEntry>): RallyEntry => ({
  id: crypto.randomUUID(),
  set: 1,
  number: 1,
  score: { home: 0, away: 1 },
  serving_side: "away",
  winning_side: "away",
  start_sec: 0,
  end_sec: 10,
  clip_start_sec: 5,
  options: ["ace", "kill", "block", "their_error"],
  model_call: "kill",
  call: null,
  reviewed: false,
  ...fields,
});

const list = [
  rally({ reviewed: true, call: "kill" }),
  rally({ options: [], winning_side: null, model_call: null }),
  rally({ reviewed: true, call: "ace" }),
  rally({}),
  rally({}),
];

describe("review helpers", () => {
  it("tells reviewed, changed and unreviewable rallies apart", () => {
    expect(list.map(rallyStatus)).toEqual(["agreed", "unreviewable", "changed", "to-review", "to-review"]);
  });

  it("moves on to the next rally that needs a review", () => {
    expect(nextAfterDecision(list, 0)).toBe(3);
    expect(nextAfterDecision(list, 3)).toBe(4);
    expect(nextAfterDecision(list, 4)).toBe(4);
  });

  it("steps through the rallies a filter shows", () => {
    expect(step(list, 0, 1, "all")).toBe(1);
    expect(step(list, 0, 1, "todo")).toBe(3);
    expect(step(list, 4, -1, "changed")).toBe(2);
    expect(step(list, 2, -1, "changed")).toBe(2);
  });

  it("lists the model's mistakes, most frequent first", () => {
    const agreement = {
      reviewed: 6,
      total: 9,
      agreed: 3,
      model_call_to_reviewed_call: { kill: { kill: 3, their_error: 1 }, ace: { their_error: 2 } },
    };
    expect(mixUps(agreement)).toEqual([
      ["ace", "their_error", 2],
      ["kill", "their_error", 1],
    ]);
  });
});
