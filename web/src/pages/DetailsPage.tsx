import { Alert, Button, Grid, Group, NumberInput, Paper, Skeleton, Stack, Text, TextInput, Title } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { useParams } from "react-router";

import { api, type Schemas } from "../api/client";
import { RosterTable } from "../components/RosterTable";
import { fromLocalInput, toLocalInput } from "../lib/volley";

type Detail = Schemas["MatchDetail"];
type Values = {
  home_team: string;
  away_team: string;
  competition: string;
  starts_at: string;
  venue: string;
  city: string;
  spectators: number | "";
  first_referee: string;
  second_referee: string;
};
const TEXT = ["competition", "venue", "city", "first_referee", "second_referee"] as const;

function valuesOf(match: Detail): Values {
  return {
    home_team: match.home_team,
    away_team: match.away_team,
    competition: match.competition ?? "",
    starts_at: toLocalInput(match.starts_at),
    venue: match.venue ?? "",
    city: match.city ?? "",
    spectators: match.spectators ?? "",
    first_referee: match.first_referee ?? "",
    second_referee: match.second_referee ?? "",
  };
}

/** The match fields that differ from what is saved, as the API takes them. */
function changesOf(saved: Values, values: Values): Schemas["MatchChange"] {
  const changes: Schemas["MatchChange"] = {};
  for (const field of TEXT) {
    if (values[field].trim() !== saved[field]) changes[field] = values[field].trim() || null;
  }
  if (values.starts_at !== saved.starts_at) changes.starts_at = fromLocalInput(values.starts_at);
  if (values.spectators !== saved.spectators) {
    changes.spectators = values.spectators === "" ? null : values.spectators;
  }
  return changes;
}

function MatchForm({ match, matchId }: { match: Detail; matchId: string }) {
  const queryClient = useQueryClient();
  const saved = valuesOf(match);
  const [values, setValues] = useState(saved);
  const set = <K extends keyof Values>(field: K, value: Values[K]) =>
    setValues((current) => ({ ...current, [field]: value }));
  const changes = changesOf(saved, values);
  const teams = (["home", "away"] as const).filter((side) => values[`${side}_team`].trim() !== saved[`${side}_team`]);
  const dirty = Object.keys(changes).length > 0 || teams.length > 0;
  const blankTeam = !values.home_team.trim() || !values.away_team.trim();

  const save = useMutation({
    mutationFn: async () => {
      let latest: Detail | null = null;
      if (Object.keys(changes).length) latest = await api.changeMatch(matchId, changes);
      for (const side of teams) latest = await api.renameTeam(matchId, side, values[`${side}_team`].trim());
      return latest;
    },
    onSuccess: (latest) => {
      if (latest) queryClient.setQueryData(["match", matchId], latest);
      notifications.show({ color: "green", title: "Saved", message: "The match details are updated." });
    },
    onError: (failure) =>
      notifications.show({ color: "red", title: "Not everything was saved", message: failure.message }),
    onSettled: () => {
      // Names and dates show on other screens too.
      for (const key of [["match", matchId], ["matches"], ["boxscore", matchId], ["rallies", matchId], ["touches", matchId]]) {
        void queryClient.invalidateQueries({ queryKey: key });
      }
    },
  });

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (dirty && !blankTeam) save.mutate();
  };

  return (
    <Paper withBorder p="md" component="form" onSubmit={submit} aria-label="Match details">
      <Stack gap="sm">
        <Title order={2} size="h4">
          Match
        </Title>
        <Grid gap="sm">
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="Home team"
              required
              maxLength={200}
              value={values.home_team}
              onChange={(event) => set("home_team", event.currentTarget.value)}
              error={!values.home_team.trim() ? "A team needs a name" : undefined}
              description="Renames the team in all its matches"
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="Away team"
              required
              maxLength={200}
              value={values.away_team}
              onChange={(event) => set("away_team", event.currentTarget.value)}
              error={!values.away_team.trim() ? "A team needs a name" : undefined}
              description="Renames the team in all its matches"
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="Competition"
              maxLength={200}
              value={values.competition}
              onChange={(event) => set("competition", event.currentTarget.value)}
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="Starts at"
              type="datetime-local"
              value={values.starts_at}
              onChange={(event) => set("starts_at", event.currentTarget.value)}
              description="In this computer's time zone"
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 4 }}>
            <TextInput label="Venue" maxLength={200} value={values.venue} onChange={(event) => set("venue", event.currentTarget.value)} />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 4 }}>
            <TextInput label="City" maxLength={200} value={values.city} onChange={(event) => set("city", event.currentTarget.value)} />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 4 }}>
            <NumberInput
              label="Spectators"
              min={0}
              allowDecimal={false}
              allowNegative={false}
              value={values.spectators}
              onChange={(value) => set("spectators", typeof value === "number" ? value : "")}
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="First referee"
              maxLength={200}
              value={values.first_referee}
              onChange={(event) => set("first_referee", event.currentTarget.value)}
            />
          </Grid.Col>
          <Grid.Col span={{ base: 12, sm: 6 }}>
            <TextInput
              label="Second referee"
              maxLength={200}
              value={values.second_referee}
              onChange={(event) => set("second_referee", event.currentTarget.value)}
            />
          </Grid.Col>
        </Grid>
        <Group gap="xs">
          <Button type="submit" disabled={!dirty || blankTeam} loading={save.isPending}>
            Save changes
          </Button>
          <Button variant="default" disabled={!dirty || save.isPending} onClick={() => setValues(saved)}>
            Undo changes
          </Button>
        </Group>
      </Stack>
    </Paper>
  );
}

function Roster({ matchId }: { matchId: string }) {
  const queryClient = useQueryClient();
  const touches = useQuery({ queryKey: ["touches", matchId], queryFn: () => api.touches(matchId), retry: false });
  const change = useMutation({
    mutationFn: ({ jersey, update }: { jersey: number; update: Schemas["PlayerChange"] }) =>
      api.changePlayer(matchId, jersey, update),
    onSuccess: (answer) => {
      queryClient.setQueryData(["touches", matchId], answer);
      void queryClient.invalidateQueries({ queryKey: ["boxscore", matchId] });
    },
    onError: (failure) => {
      notifications.show({ color: "red", title: "The player was not changed", message: failure.message });
      // Put the fields back to what is saved.
      void queryClient.invalidateQueries({ queryKey: ["touches", matchId] });
    },
  });
  if (touches.isError) {
    return <Text c="dimmed">{touches.error.message}</Text>;
  }
  const data = touches.data;
  if (!data) return <Skeleton h={160} />;
  const team = data.teams[data.followed_side];
  return (
    <Stack gap="xs">
      <Title order={2} size="h4">
        {team} roster
      </Title>
      <Text size="sm" c="dimmed">
        Players join the roster when a touch gets their number (Touch checking). A new number
        here moves all the player&apos;s touches with them.
      </Text>
      {data.roster.length ? (
        <RosterTable
          roster={data.roster}
          editNumbers
          label={`${team} roster`}
          onChange={(jersey, update) => change.mutate({ jersey, update })}
        />
      ) : (
        <Text size="sm">No players yet.</Text>
      )}
    </Stack>
  );
}

export function DetailsPage() {
  const { matchId = "" } = useParams();
  const match = useQuery({ queryKey: ["match", matchId], queryFn: () => api.match(matchId) });
  if (match.isError) {
    return (
      <Alert color="red" title="The match could not be loaded">
        {match.error.message}
      </Alert>
    );
  }
  if (!match.data) return <Skeleton h={400} />;
  return (
    <Grid gap="lg">
      <Grid.Col span={{ base: 12, lg: 7 }}>
        {/* The key starts the form over whenever the saved details change. */}
        <MatchForm key={JSON.stringify(valuesOf(match.data))} match={match.data} matchId={matchId} />
      </Grid.Col>
      <Grid.Col span={{ base: 12, lg: 5 }}>
        {match.data.followed_side ? (
          <Roster matchId={matchId} />
        ) : (
          <Text c="dimmed">This match follows no single team, so it has no roster to edit here.</Text>
        )}
      </Grid.Col>
    </Grid>
  );
}
