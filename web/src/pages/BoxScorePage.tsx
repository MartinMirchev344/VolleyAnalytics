import { Alert, Badge, Button, Group, Skeleton, Stack, Switch, Table, Text, Title } from "@mantine/core";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useParams } from "react-router";

import { api, type Schemas } from "../api/client";
import { boxScoreCsv } from "../lib/csv";
import { formatDuration, formatPct, ROMAN, type Side } from "../lib/volley";

type BoxScore = Schemas["BoxScore"];

function SkillCells({ line }: { line: Schemas["SkillLine"] }) {
  const values = [
    line.points.total,
    line.points.break_points,
    line.points.won_minus_lost,
    line.serve.total,
    line.serve.errors,
    line.serve.aces,
    line.reception.total,
    line.reception.errors,
    formatPct(line.reception.positive_pct),
    formatPct(line.reception.perfect_pct),
    line.attack.total,
    line.attack.errors,
    line.attack.blocked,
    line.attack.kills,
    formatPct(line.attack.kill_pct),
    line.block.points,
  ];
  return values.map((value, index) => (
    <Table.Td key={index} ta="right" ff="monospace">
      {value}
    </Table.Td>
  ));
}

const GROUPS: [string, string[]][] = [
  ["Points", ["Tot", "BP", "W–L"]],
  ["Serve", ["Tot", "Err", "Ace"]],
  ["Reception", ["Tot", "Err", "Pos%", "Exc%"]],
  ["Attack", ["Tot", "Err", "Blo", "Pts", "Pts%"]],
  ["Block", ["Pts"]],
];

function PlayersTable({ box, side, sets }: { box: BoxScore; side: Side; sets: number }) {
  const team = side === "home" ? box.match.home_team : box.match.away_team;
  const players = box.players.filter((player) => player.side === side);
  const totals = box.team_totals[side];
  return (
    <Table.ScrollContainer minWidth={820}>
      <Table
        striped
        highlightOnHover
        withTableBorder
        withColumnBorders
        fz="sm"
        horizontalSpacing={6}
        verticalSpacing={4}
        aria-label={`${team} players`}
      >
        <Table.Thead>
          <Table.Tr>
            <Table.Th rowSpan={2}>#</Table.Th>
            <Table.Th rowSpan={2}>Player</Table.Th>
            <Table.Th colSpan={sets} ta="center">
              Sets
            </Table.Th>
            {GROUPS.map(([group, columns]) => (
              <Table.Th key={group} colSpan={columns.length} ta="center">
                {group}
              </Table.Th>
            ))}
          </Table.Tr>
          <Table.Tr>
            {ROMAN.slice(0, sets).map((label) => (
              <Table.Th key={label} ta="center">
                {label}
              </Table.Th>
            ))}
            {GROUPS.flatMap(([group, columns]) =>
              columns.map((column) => (
                <Table.Th key={`${group}-${column}`} ta="right">
                  {column}
                </Table.Th>
              )),
            )}
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {players.map((player) => (
            <Table.Tr key={player.jersey_number}>
              <Table.Td ff="monospace">{player.jersey_number}</Table.Td>
              <Table.Td>
                <Group gap={6} wrap="nowrap">
                  <span>{player.name}</span>
                  {player.libero && (
                    <Badge size="xs" variant="outline" title="Libero">
                      L
                    </Badge>
                  )}
                </Group>
              </Table.Td>
              {player.sets.slice(0, sets).map((mark, index) => (
                <Table.Td key={index} ta="center" ff="monospace">
                  {mark || "·"}
                </Table.Td>
              ))}
              <SkillCells line={player} />
            </Table.Tr>
          ))}
        </Table.Tbody>
        {totals && (
          <Table.Tfoot>
            <Table.Tr fw={700}>
              <Table.Td colSpan={2 + sets}>Team total</Table.Td>
              <SkillCells line={totals} />
            </Table.Tr>
          </Table.Tfoot>
        )}
      </Table>
    </Table.ScrollContainer>
  );
}

function SetsTable({ box }: { box: BoxScore }) {
  return (
    <Table withTableBorder fz="sm" verticalSpacing={4} aria-label="Sets" maw={640}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Set</Table.Th>
          <Table.Th ta="right">{box.match.home_team}</Table.Th>
          <Table.Th ta="right">{box.match.away_team}</Table.Th>
          <Table.Th ta="right">Duration</Table.Th>
          <Table.Th ta="right">At 8</Table.Th>
          <Table.Th ta="right">At 16</Table.Th>
          <Table.Th ta="right">At 21</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {box.sets.map((set) => (
          <Table.Tr key={set.set_number}>
            <Table.Td>
              {ROMAN[set.set_number - 1]}
              {!set.complete && (
                <Text span size="xs" c="dimmed" ml={6}>
                  unfinished
                </Text>
              )}
            </Table.Td>
            <Table.Td ta="right" ff="monospace" fw={set.home_points > set.away_points ? 700 : undefined}>
              {set.home_points}
            </Table.Td>
            <Table.Td ta="right" ff="monospace" fw={set.away_points > set.home_points ? 700 : undefined}>
              {set.away_points}
            </Table.Td>
            <Table.Td ta="right">{formatDuration(set.duration_sec)}</Table.Td>
            {["8", "16", "21"].map((at) => (
              <Table.Td key={at} ta="right" ff="monospace">
                {set.partials[at] ?? "–"}
              </Table.Td>
            ))}
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

const POINT_KINDS: [keyof Schemas["PointsWon"], string][] = [
  ["serve", "Serve"],
  ["attack", "Attack"],
  ["block", "Block"],
  ["opponent_error", "Opponent error"],
  ["unclassified", "Other"],
];

function PointsWonTable({ box }: { box: BoxScore }) {
  const team = { home: box.match.home_team, away: box.match.away_team };
  return (
    <Table withTableBorder fz="sm" verticalSpacing={4} aria-label="How points were won" maw={760}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Set</Table.Th>
          <Table.Th>Team</Table.Th>
          {POINT_KINDS.map(([, label]) => (
            <Table.Th key={label} ta="right">
              {label}
            </Table.Th>
          ))}
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {box.points_won.map((row) => (
          <Table.Tr key={`${row.set_number}-${row.side}`}>
            <Table.Td>{ROMAN[row.set_number - 1]}</Table.Td>
            <Table.Td>{team[row.side]}</Table.Td>
            {POINT_KINDS.map(([key]) => (
              <Table.Td key={key} ta="right" ff="monospace">
                {row[key]}
              </Table.Td>
            ))}
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

function download(box: BoxScore) {
  const name = `${box.match.home_team}-${box.match.away_team}-box-score`.replace(/[^\w-]+/g, "-");
  const url = URL.createObjectURL(new Blob([boxScoreCsv(box)], { type: "text/csv;charset=utf-8" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: `${name}.csv` });
  link.click();
  URL.revokeObjectURL(url);
}

export function BoxScorePage() {
  const { matchId = "" } = useParams();
  const [reviewedOnly, setReviewedOnly] = useState(false);
  const query = useQuery({
    queryKey: ["boxscore", matchId, reviewedOnly],
    queryFn: () => api.boxScore(matchId, reviewedOnly),
    placeholderData: keepPreviousData,
  });
  if (query.isError) {
    return (
      <Alert color="red" title="The box score could not be loaded">
        {query.error.message}
      </Alert>
    );
  }
  const box = query.data;
  if (!box) return <Skeleton h={400} />;

  const { records } = box;
  const unreviewed = records.unreviewed_rallies + records.unreviewed_touches;
  const sets = Math.max(1, ...box.sets.map((set) => set.set_number));
  const followed = box.match.followed_side;
  const sides: Side[] = followed === "home" ? ["home", "away"] : ["away", "home"];
  return (
    <Stack gap="lg">
      <Group justify="space-between">
        <Switch
          label="Reviewed records only"
          checked={reviewedOnly}
          onChange={(event) => setReviewedOnly(event.currentTarget.checked)}
        />
        <Button variant="default" onClick={() => download(box)}>
          Download CSV
        </Button>
      </Group>
      {!box.reviewed_only && unreviewed > 0 && (
        <Alert color="yellow" title="Estimates">
          {records.unreviewed_rallies} of {records.rallies} rallies and {records.unreviewed_touches} of{" "}
          {records.touches} touches come from the models and are not reviewed yet.
        </Alert>
      )}
      {box.reviewed_only && (
        <Text c="dimmed" size="sm">
          Counting the {records.rallies} reviewed rallies and {records.touches} reviewed touches only.
        </Text>
      )}
      <section>
        <Title order={2} size="h3" mb="sm">
          Sets
        </Title>
        <SetsTable box={box} />
      </section>
      {sides.map((side) => {
        const team = side === "home" ? box.match.home_team : box.match.away_team;
        const hasPlayers = box.players.some((player) => player.side === side);
        if (!hasPlayers && followed && followed !== side) {
          return (
            <Text key={side} c="dimmed">
              Only {side === "home" ? box.match.away_team : box.match.home_team}&apos;s touches are recorded in
              this match, so {team} has no player lines.
            </Text>
          );
        }
        return (
          <section key={side}>
            <Title order={2} size="h3" mb="sm">
              {team}
            </Title>
            <PlayersTable box={box} side={side} sets={sets} />
          </section>
        );
      })}
      <section>
        <Title order={2} size="h3" mb="sm">
          How points were won
        </Title>
        <PointsWonTable box={box} />
      </section>
      <Text size="xs" c="dimmed">
        BP: points scored while the team served. W–L: points minus errors. Pos%: perfect and
        positive receptions. Exc%: perfect receptions. Sets: starting zone, or * for a substitute.
      </Text>
    </Stack>
  );
}
