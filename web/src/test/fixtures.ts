import type { Schemas } from "../api/client";

export const MATCH_ID = "6f0c1a52-0000-4000-8000-000000000001";

export const summary: Schemas["MatchSummary"] = {
  id: MATCH_ID,
  home_team: "Pirin Razlog",
  away_team: "Metalurg Pernik",
  competition: "U20",
  starts_at: "2026-11-01T17:00:00Z",
  venue: null,
  city: "Razlog",
  followed_side: "away",
  sets: [
    { set_number: 1, home: 25, away: 15 },
    { set_number: 2, home: 25, away: 16 },
    { set_number: 3, home: 24, away: 23 },
  ],
  has_video: true,
};

export const detail: Schemas["MatchDetail"] = {
  ...summary,
  spectators: null,
  referees: ["A. Referee"],
  first_referee: "A. Referee",
  second_referee: null,
  video: { width: 1280, height: 720, fps: 30, frame_count: 141099, duration_sec: 4703.3 },
};

const line = (kills: number, attacks: number): Schemas["SkillLine"] => ({
  points: { total: kills + 1, break_points: 1, won_minus_lost: kills - 1 },
  serve: { total: 4, errors: 1, aces: 1 },
  reception: { total: 5, errors: 1, positive_pct: 60, perfect_pct: 20 },
  attack: { total: attacks, errors: 2, blocked: 0, kills, kill_pct: (100 * kills) / attacks },
  block: { points: 0 },
  unreviewed_touches: 3,
});

export const boxScore: Schemas["BoxScore"] = {
  match: {
    match_id: MATCH_ID,
    home_team: "Pirin Razlog",
    away_team: "Metalurg Pernik",
    competition: "U20",
    starts_at: null,
    venue: null,
    city: null,
    spectators: null,
    referees: [],
    followed_side: "away",
  },
  reviewed_only: false,
  records: { rallies: 128, unreviewed_rallies: 12, touches: 234, unreviewed_touches: 30 },
  result: { home: 2, away: 0 },
  sets: [
    { set_number: 1, home_points: 25, away_points: 15, complete: true, duration_sec: 1500, partials: { "8": "8-4", "16": "16-9", "21": "21-12" } },
    { set_number: 2, home_points: 25, away_points: 16, complete: true, duration_sec: 1440, partials: { "8": "8-5", "16": "16-10", "21": "21-13" } },
    { set_number: 3, home_points: 24, away_points: 23, complete: false, duration_sec: 1600, partials: { "8": "8-6", "16": "16-14", "21": "21-19" } },
  ],
  points_won: [
    { set_number: 1, side: "away", serve: 2, attack: 8, block: 1, opponent_error: 4, unclassified: 0 },
  ],
  players: [
    { ...line(6, 14), side: "away", jersey_number: 7, name: "Ivan Petrov", libero: false, sets: ["1", "1", "*", "", ""] },
    { ...line(0, 1), side: "away", jersey_number: 11, name: "Georgi, \"Gosho\"", libero: true, sets: ["*", "", "", "", ""] },
  ],
  team_totals: { home: line(0, 1), away: line(6, 15) },
};

const rally = (
  number: number,
  fields: Partial<Schemas["RallyEntry"]> = {},
): Schemas["RallyEntry"] => ({
  id: `00000000-0000-4000-8000-0000000000${String(number).padStart(2, "0")}`,
  set: 1,
  number,
  score: { home: number - 1, away: 1 },
  serving_side: "away",
  winning_side: "away",
  start_sec: 20 * number,
  end_sec: 20 * number + 10,
  clip_start_sec: 20 * number + 6,
  options: ["ace", "kill", "block", "their_error"],
  model_call: "kill",
  call: null,
  reviewed: false,
  ...fields,
});

export const rallyList: Schemas["RallyList"] = {
  match_id: MATCH_ID,
  teams: { home: "Pirin Razlog", away: "Metalurg Pernik" },
  followed_side: "away",
  rallies: [
    rally(1, { reviewed: true, call: "kill" }),
    rally(2, {
      winning_side: "home",
      options: ["serve_error", "attack_error", "blocked", "other_error", "their_play"],
      model_call: "attack_error",
    }),
    rally(3),
  ],
  agreement: { reviewed: 1, total: 3, agreed: 1, model_call_to_reviewed_call: { kill: { kill: 1 } } },
};

/** The rally list after deciding `rallyId` as `call` (null: not reviewed). */
export function withDecision(list: Schemas["RallyList"], rallyId: string, call: string | null) {
  const rallies = list.rallies.map((entry) =>
    entry.id === rallyId ? { ...entry, call, reviewed: call !== null } : entry,
  );
  const reviewed = rallies.filter((entry) => entry.reviewed);
  return {
    ...list,
    rallies,
    agreement: {
      ...list.agreement,
      reviewed: reviewed.length,
      agreed: reviewed.filter((entry) => entry.call === entry.model_call).length,
    },
  };
}

const touchEntry = (
  id: number,
  fields: Partial<Schemas["TouchEntry"]> = {},
): Schemas["TouchEntry"] => ({
  id: `00000000-0000-4000-9000-0000000000${String(id).padStart(2, "0")}`,
  rally_id: "00000000-0000-4000-8000-000000000001",
  set: 1,
  rally: 1,
  score: { home: 0, away: 1 },
  rally_start_sec: 20,
  rally_end_sec: 30,
  sequence: id,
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

export const touchList: Schemas["TouchList"] = {
  match_id: MATCH_ID,
  teams: { home: "Pirin Razlog", away: "Metalurg Pernik" },
  followed_side: "away",
  fps: 30,
  touches: [
    touchEntry(1, { jersey: 7 }),
    touchEntry(2, {
      rally: 2,
      skill: "reception",
      grade: "ok",
      video_sec: 42,
      clip: { start: 41, end: 43, at: 42 },
      suggestion: 11,
      why: "received the last serve",
    }),
    touchEntry(3, {
      rally: 2,
      skill: "dig",
      grade: "good",
      source: "human",
      confidence: null,
      video_sec: 45,
      clip: { start: 44, end: 46, at: 45 },
    }),
  ],
  checked: 3,
  named: 1,
  sets: [{ set: 1, checked: false }],
  roster: [{ jersey_number: 7, name: "Ivan Petrov", libero: false, touches: 1 }],
};
