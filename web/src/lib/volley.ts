import type { Schemas } from "../api/client";

export type Side = "home" | "away";

/** A set is over at 25 points (15 in a fifth set) with a two-point lead. */
export function setComplete(setNumber: number, home: number, away: number): boolean {
  const target = setNumber === 5 ? 15 : 25;
  return Math.max(home, away) >= target && Math.abs(home - away) >= 2;
}

export function setsWon(sets: Schemas["SetScore"][]): Record<Side, number> {
  const won = { home: 0, away: 0 };
  for (const set of sets) {
    if (setComplete(set.set_number, set.home, set.away)) {
      won[set.home > set.away ? "home" : "away"] += 1;
    }
  }
  return won;
}

export function formatPct(value: number | null | undefined): string {
  return value === null || value === undefined ? "–" : `${Math.round(value)}%`;
}

export function formatDuration(seconds: number | null | undefined): string {
  return seconds === null || seconds === undefined ? "–" : `${Math.round(seconds / 60)} min`;
}

export function formatDate(iso: string | null | undefined): string | null {
  if (!iso) return null;
  return new Date(iso).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

/** "1:23.4" from seconds, for times in the match video. */
export function formatClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "–";
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return `${minutes}:${rest.toFixed(1).padStart(4, "0")}`;
}

export const ROMAN = ["I", "II", "III", "IV", "V"];
