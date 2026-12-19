import type { Schemas } from "../api/client";

export type Touch = Schemas["TouchEntry"];
export type TouchList = Schemas["TouchList"];

export const SKILLS: Record<string, string> = {
  serve: "Serve",
  reception: "Reception",
  set: "Set",
  attack: "Attack",
  block: "Block",
  dig: "Dig",
  freeball: "Free ball",
  fault: "Fault",
};
export const skillLabel = (skill: string | null | undefined) => (skill ? (SKILLS[skill] ?? skill) : "–");

/** Skills a touch the model saw can be corrected to, and that a missed touch can have. */
export const CHECK_SKILLS = ["reception", "dig", "set", "attack", "block", "freeball"];

/** Grades given here; a touch that decided the point is graded in point review. */
export const GRADES: Record<string, string[]> = {
  reception: ["perfect", "positive", "ok", "poor"],
  set: ["good", "poor"],
  dig: ["good", "poor"],
  freeball: ["good", "poor"],
};
const GRADE_NAMES: Record<string, string> = {
  perfect: "Perfect",
  positive: "Positive",
  ok: "OK",
  poor: "Poor",
  good: "Good",
};
export const gradeLabel = (grade: string) => GRADE_NAMES[grade] ?? grade;
export const DECIDING = ["ace", "kill", "point", "error", "blocked"];

/** A touch a person added on this screen (point review adds touches without a time). */
export const added = (touch: Touch) => touch.source === "human" && touch.video_sec !== null;
export const needsNumber = (touch: Touch) => touch.jersey === null && !touch.rejected;

export function sourceText(touch: Touch): string {
  if (added(touch)) return "added on this screen";
  if (touch.source === "model") return "seen by the model";
  if (touch.source === "scoreboard") return "known from the scoreboard only: watch for the serve";
  return "added in point review: watch the end of the rally";
}

export function hint(touch: Touch): string {
  if (touch.rejected) return "Rejected: no touch of ours. X brings it back; Enter goes on.";
  if (touch.jersey !== null) return `#${touch.jersey} given. Enter keeps it; Delete takes it away.`;
  if (touch.suggestion !== null) return `Enter for #${touch.suggestion} (${touch.why}).`;
  return "Type the number, or Enter to skip.";
}

export const FILTERS = {
  all: { label: "All", test: () => true },
  unnamed: { label: "No number", test: needsNumber },
  rejected: { label: "Rejected", test: (touch: Touch) => touch.rejected },
} satisfies Record<string, { label: string; test: (touch: Touch) => boolean }>;
export type Filter = keyof typeof FILTERS;
export const isFilter = (value: string | null): value is Filter =>
  value !== null && Object.hasOwn(FILTERS, value);

/** The next touch after `index` without a number, or the one right after if none is left. */
export function nextWithout(touches: Touch[], index: number): number {
  const next = touches.findIndex((touch, k) => k > index && needsNumber(touch));
  return next >= 0 ? next : Math.min(index + 1, touches.length - 1);
}

export function stepTouch(touches: Touch[], index: number, by: 1 | -1, filter: Filter): number {
  for (let k = index + by; k >= 0 && k < touches.length; k += by) {
    const touch = touches[k];
    if (touch && FILTERS[filter].test(touch)) return k;
  }
  return index;
}

/** What Enter in the jersey field does with `text` for `touch`. */
export type EnterAction =
  | { kind: "next" }
  | { kind: "assign"; jersey: number | null; then: "next" | "stay" }
  | { kind: "error"; message: string };

export function enterAction(touch: Touch, text: string): EnterAction {
  const value = text.trim();
  if (touch.rejected) return { kind: "next" };
  if (value === "") {
    return touch.jersey !== null ? { kind: "assign", jersey: null, then: "stay" } : { kind: "next" };
  }
  if (!/^\d{1,2}$/.test(value)) return { kind: "error", message: "Type a number from 0 to 99." };
  const jersey = Number(value);
  if (jersey === touch.jersey) return { kind: "next" };
  return { kind: "assign", jersey, then: "next" };
}

export type Boxes = Schemas["PlayerBoxes"] & { first: number; last: number };

/** The boxes by touch, with each touch's first and last boxed frame. */
export function prepareBoxes(found: Record<string, Schemas["PlayerBoxes"]>): Record<string, Boxes> {
  const ready: Record<string, Boxes> = {};
  for (const [id, entry] of Object.entries(found)) {
    const frames = Object.keys(entry.boxes).map(Number);
    if (frames.length) ready[id] = { ...entry, first: Math.min(...frames), last: Math.max(...frames) };
  }
  return ready;
}

type Box = [number, number, number, number];

/** The touch's player box at `frame`, held at the ends; none outside the touch's clip. */
export function boxAt(touch: Touch, boxes: Boxes | undefined, frame: number, time: number): Box | null {
  if (!boxes || time < touch.clip.start - 0.1 || time > touch.clip.end + 0.1) return null;
  const held = Math.min(Math.max(frame, boxes.first), boxes.last);
  const box = boxes.boxes[String(held)];
  return box && box.length === 4 ? (box as Box) : null;
}

export type Point = { x: number; y: number };

/**
 * The part of the picture to zoom into, `aspect` wide per unit high: around the player
 * box with some room, or around a point that was clicked. Kept inside the picture.
 */
export function cropRegion(
  box: Box | null,
  point: Point | null,
  width: number,
  height: number,
  aspect: number,
): Box | null {
  let cx: number, cy: number, h: number;
  if (point) {
    [cx, cy, h] = [point.x, point.y, height / 3];
  } else if (box) {
    [cx, cy] = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
    h = Math.max((box[3] - box[1]) * 1.5, ((box[2] - box[0]) * 1.5) / aspect, height / 6);
  } else {
    return null;
  }
  h = Math.min(h, height);
  const w = Math.min(h * aspect, width);
  h = w / aspect;
  const x = Math.min(Math.max(cx - w / 2, 0), width - w);
  const y = Math.min(Math.max(cy - h / 2, 0), height - h);
  return [x, y, w, h];
}
