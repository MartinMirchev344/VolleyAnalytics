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
