import { Alert, Badge, Card, Container, Group, SimpleGrid, Skeleton, Stack, Text, Title } from "@mantine/core";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";

import { api, type Schemas } from "../api/client";
import { formatDate, setsWon } from "../lib/volley";

function MatchCard({ match }: { match: Schemas["MatchSummary"] }) {
  const won = setsWon(match.sets);
  const followed = match.followed_side === "home" ? match.home_team : match.followed_side === "away" ? match.away_team : null;
  const details = [match.competition, formatDate(match.starts_at), match.venue ?? match.city].filter(Boolean);
  return (
    <Card withBorder padding="lg" component={Link} to={`/matches/${match.id}`} aria-label={`${match.home_team} against ${match.away_team}`}>
      <Group justify="space-between" align="flex-start" wrap="nowrap">
        <Stack gap={2}>
          <Text fw={600}>{match.home_team}</Text>
          <Text fw={600}>{match.away_team}</Text>
        </Stack>
        <Stack gap={2} align="flex-end">
          <Text fw={700} size="xl" ff="monospace" aria-label={`Sets ${won.home} to ${won.away}`}>
            {won.home}–{won.away}
          </Text>
        </Stack>
      </Group>
      <Text size="sm" c="dimmed" mt="xs" ff="monospace">
        {match.sets.length ? match.sets.map((set) => `${set.home}–${set.away}`).join(", ") : "No rallies yet"}
      </Text>
      {details.length > 0 && (
        <Text size="sm" c="dimmed" mt={4}>
          {details.join(" · ")}
        </Text>
      )}
      <Group gap="xs" mt="md">
        {followed && <Badge variant="light">Follows {followed}</Badge>}
        {!match.has_video && (
          <Badge variant="light" color="gray">
            No video
          </Badge>
        )}
      </Group>
    </Card>
  );
}

export function MatchesPage() {
  const matches = useQuery({ queryKey: ["matches"], queryFn: api.matches });
  return (
    <Container size="lg">
      <Title order={1} my="md">
        Matches
      </Title>
      {matches.isPending && (
        <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }}>
          <Skeleton h={150} />
          <Skeleton h={150} />
        </SimpleGrid>
      )}
      {matches.isError && (
        <Alert color="red" title="The matches could not be loaded">
          {matches.error.message}
        </Alert>
      )}
      {matches.data?.length === 0 && (
        <Text c="dimmed">No matches yet. Import one with `volleyanalytics match-import`.</Text>
      )}
      {matches.data && matches.data.length > 0 && (
        <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }}>
          {matches.data.map((match) => (
            <MatchCard key={match.id} match={match} />
          ))}
        </SimpleGrid>
      )}
    </Container>
  );
}
