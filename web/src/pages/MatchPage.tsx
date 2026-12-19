import { Alert, Anchor, Badge, Breadcrumbs, Container, Group, Skeleton, Tabs, Text, Title } from "@mantine/core";
import { useQuery } from "@tanstack/react-query";
import { Link, Outlet, useLocation, useNavigate, useParams } from "react-router";

import { api } from "../api/client";
import { formatDate, setsWon } from "../lib/volley";

// Each tab is a page under the match's address; the box score is the match's own page.
const TABS = [
  { value: "boxscore", path: "", label: "Box score" },
  { value: "review", path: "review", label: "Point review" },
  { value: "touches", path: "touches", label: "Touch checking" },
  { value: "details", path: "details", label: "Details" },
];

/** A match's header and its tabs; the open tab's page shows below. */
export function MatchPage() {
  const { matchId = "" } = useParams();
  const navigate = useNavigate();
  const location = useLocation();
  const match = useQuery({ queryKey: ["match", matchId], queryFn: () => api.match(matchId) });
  const base = `/matches/${matchId}`;
  const path = location.pathname.slice(base.length).replace(/^\//, "").split("/")[0] ?? "";
  const current = TABS.find((tab) => tab.path === path)?.value ?? null;
  // The review screens need the height for the video.
  const compact = current === "review" || current === "touches";

  if (match.isError) {
    return (
      <Container size="lg">
        <Alert color="red" title="The match could not be loaded" mt="md">
          {match.error.message}
        </Alert>
      </Container>
    );
  }
  const data = match.data;
  const won = data ? setsWon(data.sets) : null;
  const details = data
    ? [data.competition, formatDate(data.starts_at), data.venue, data.city].filter(Boolean)
    : [];
  return (
    <Container size={compact ? "100%" : "xl"} px={compact ? "md" : undefined}>
      <Breadcrumbs my={compact ? 4 : "sm"}>
        <Anchor component={Link} to="/">
          Matches
        </Anchor>
        <Text>{data ? `${data.home_team} – ${data.away_team}` : "…"}</Text>
      </Breadcrumbs>
      {data && won ? (
        <Group justify="space-between" align="flex-end" mb={compact ? "xs" : "md"}>
          <div>
            <Title order={1} size={compact ? "h3" : undefined}>
              {data.home_team} – {data.away_team}
            </Title>
            {details.length > 0 && !compact && <Text c="dimmed">{details.join(" · ")}</Text>}
          </div>
          <Group gap="sm">
            {data.followed_side && (
              <Badge variant="light" size={compact ? "md" : "lg"}>
                Follows {data.followed_side === "home" ? data.home_team : data.away_team}
              </Badge>
            )}
            <Text fw={700} size="xl" ff="monospace" aria-label={`Sets ${won.home} to ${won.away}`}>
              {won.home}–{won.away}
            </Text>
          </Group>
        </Group>
      ) : (
        <Skeleton h={60} mb="md" />
      )}
      <Tabs
        value={current}
        onChange={(value) => {
          const tab = TABS.find((candidate) => candidate.value === value);
          if (tab) navigate(tab.path ? `${base}/${tab.path}` : base);
        }}
        mb={compact ? "sm" : "md"}
      >
        <Tabs.List>
          {TABS.map((tab) => (
            <Tabs.Tab key={tab.value} value={tab.value}>
              {tab.label}
            </Tabs.Tab>
          ))}
        </Tabs.List>
      </Tabs>
      <Outlet />
    </Container>
  );
}
