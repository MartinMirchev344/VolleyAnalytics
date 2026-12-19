import type { Schemas } from "../api/client";

const HEADER = [
  "Team",
  "Number",
  "Player",
  "Libero",
  "Sets",
  "Points",
  "Break points",
  "Won minus lost",
  "Serves",
  "Serve errors",
  "Aces",
  "Receptions",
  "Reception errors",
  "Positive %",
  "Perfect %",
  "Attacks",
  "Attack errors",
  "Attacks blocked",
  "Kills",
  "Kill %",
  "Block points",
];

function cell(value: string | number | boolean | null): string {
  const text = value === null ? "" : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function skills(line: Schemas["SkillLine"]): (number | null)[] {
  return [
    line.points.total,
    line.points.break_points,
    line.points.won_minus_lost,
    line.serve.total,
    line.serve.errors,
    line.serve.aces,
    line.reception.total,
    line.reception.errors,
    line.reception.positive_pct,
    line.reception.perfect_pct,
    line.attack.total,
    line.attack.errors,
    line.attack.blocked,
    line.attack.kills,
    line.attack.kill_pct,
    line.block.points,
  ];
}

/** The box score as CSV: every player, then each team's totals. */
export function boxScoreCsv(box: Schemas["BoxScore"]): string {
  const team = { home: box.match.home_team, away: box.match.away_team };
  const rows: (string | number | boolean | null)[][] = [HEADER];
  for (const player of box.players) {
    const sets = player.sets.map((mark) => mark || "-").join(" ");
    rows.push([team[player.side], player.jersey_number, player.name, player.libero, sets, ...skills(player)]);
  }
  for (const side of ["home", "away"] as const) {
    const totals = box.team_totals[side];
    if (totals) rows.push([team[side], null, "Team total", null, null, ...skills(totals)]);
  }
  return rows.map((row) => row.map(cell).join(",")).join("\r\n") + "\r\n";
}
