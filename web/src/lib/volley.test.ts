import { describe, expect, it } from "vitest";

import { formatClock, formatPct, fromLocalInput, setComplete, setsWon, toLocalInput } from "./volley";

describe("volley helpers", () => {
  it("knows when a set is over", () => {
    expect(setComplete(1, 25, 23)).toBe(true);
    expect(setComplete(1, 25, 24)).toBe(false);
    expect(setComplete(3, 24, 23)).toBe(false);
    expect(setComplete(5, 15, 13)).toBe(true);
    expect(setComplete(1, 15, 13)).toBe(false);
  });

  it("counts only finished sets", () => {
    const sets = [
      { set_number: 1, home: 25, away: 15 },
      { set_number: 2, home: 20, away: 25 },
      { set_number: 3, home: 24, away: 23 },
    ];
    expect(setsWon(sets)).toEqual({ home: 1, away: 1 });
  });

  it("formats percentages and video times", () => {
    expect(formatPct(null)).toBe("–");
    expect(formatPct(66.7)).toBe("67%");
    expect(formatClock(83.42)).toBe("1:23.4");
    expect(formatClock(5)).toBe("0:05.0");
  });

  it("turns API times into local date fields and back", () => {
    const iso = "2026-11-01T17:30:00.000Z";
    expect(toLocalInput(iso)).toMatch(/^2026-11-0[12]T\d\d:30$/);
    expect(fromLocalInput(toLocalInput(iso))).toBe(iso);
    expect(toLocalInput(null)).toBe("");
    expect(fromLocalInput("")).toBeNull();
  });
});
