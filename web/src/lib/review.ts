import type { Schemas } from "../api/client";

export type RallyEntry = Schemas["RallyEntry"];
export type RallyList = Schemas["RallyList"];

/** How the followed team won or lost a point (the keys come from `review.py`). */
export const CALL_LABELS: Record<string, string> = {
  ace: "Ace",
  kill: "Kill",
  block: "Block point",
  their_error: "Their error",
  serve_error: "Serve error",
  reception_error: "Reception error",
  attack_error: "Attack error",
  blocked: "Attack blocked",
  other_error: "Other error",
  their_play: "Their play",
};

/** What the shorter calls cover. */
export const CALL_HINTS: Record<string, string> = {
  other_error: "A set, dig, net, rotation or other fault",
  their_play: "The other team's kill, ace or block",
  their_error: "The other team's error",
};

export const callLabel = (call: string | null | undefined) =>
  call ? (CALL_LABELS[call] ?? call) : "–";

/** A rally can be reviewed when it has a winner, so there are calls to pick from. */
export const reviewable = (rally: RallyEntry) => rally.options.length > 0;
export const toReview = (rally: RallyEntry) => reviewable(rally) && !rally.reviewed;
/** Reviewed, and the reviewer picked another call than the model. */
export const changed = (rally: RallyEntry) => rally.reviewed && rally.call !== rally.model_call;

export type RallyStatus = "unreviewable" | "to-review" | "agreed" | "changed";

export function rallyStatus(rally: RallyEntry): RallyStatus {
  if (!reviewable(rally)) return "unreviewable";
  if (!rally.reviewed) return "to-review";
  return changed(rally) ? "changed" : "agreed";
}

export const FILTERS = {
  all: { label: "All", test: () => true },
  todo: { label: "To review", test: toReview },
  changed: { label: "Changed", test: changed },
} satisfies Record<string, { label: string; test: (rally: RallyEntry) => boolean }>;

export type Filter = keyof typeof FILTERS;
export const isFilter = (value: string | null): value is Filter =>
  value !== null && Object.hasOwn(FILTERS, value);

/** The next rally after `index` that needs a review, or the one right after if none does. */
export function nextAfterDecision(rallies: RallyEntry[], index: number): number {
  const next = rallies.findIndex((rally, k) => k > index && toReview(rally));
  return next >= 0 ? next : Math.min(index + 1, rallies.length - 1);
}

/** The neighbour of `index` in `step` direction among the rallies that pass `filter`. */
export function step(rallies: RallyEntry[], index: number, by: 1 | -1, filter: Filter): number {
  for (let k = index + by; k >= 0 && k < rallies.length; k += by) {
    const rally = rallies[k];
    if (rally && FILTERS[filter].test(rally)) return k;
  }
  return index;
}

/** Where the model was wrong: [model's call, reviewed call, count], most often first. */
export function mixUps(agreement: Schemas["Agreement"]): [string, string, number][] {
  const rows: [string, string, number][] = [];
  for (const [model, reviewed] of Object.entries(agreement.model_call_to_reviewed_call)) {
    for (const [call, count] of Object.entries(reviewed)) {
      if (call !== model) rows.push([model, call, count]);
    }
  }
  return rows.sort((a, b) => b[2] - a[2]);
}
