import {
  ActionIcon,
  Alert,
  AppShell,
  Group,
  Text,
  Tooltip,
  useComputedColorScheme,
  useMantineColorScheme,
} from "@mantine/core";
import { useQuery } from "@tanstack/react-query";
import { Link, Outlet } from "react-router";

import { api } from "../api/client";

function ColorSchemeToggle() {
  const { setColorScheme } = useMantineColorScheme();
  // The scheme on screen: with "auto" it follows the system's setting.
  const shown = useComputedColorScheme("light");
  const next = shown === "dark" ? "light" : "dark";
  return (
    <Tooltip label={`Switch to ${next} mode`}>
      <ActionIcon
        variant="default"
        size="lg"
        aria-label={`Switch to ${next} mode`}
        onClick={() => setColorScheme(next)}
      >
        <span aria-hidden>{shown === "dark" ? "☀" : "☾"}</span>
      </ActionIcon>
    </Tooltip>
  );
}

function ServerStatus() {
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 30_000 });
  if (health.isError) {
    return (
      <Alert color="red" title="The server does not answer" mb="md">
        Is `volleyanalytics app` still running? {health.error.message}
      </Alert>
    );
  }
  if (health.data && !health.data.database) {
    return (
      <Alert color="red" title="The database is unreachable" mb="md">
        Start PostgreSQL and check DATABASE_URL, then reload.
      </Alert>
    );
  }
  return null;
}

export function Layout() {
  return (
    <AppShell header={{ height: 56 }} padding="md">
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Text component={Link} to="/" fw={700} size="lg" c="inherit" td="none">
            VolleyAnalytics
          </Text>
          <ColorSchemeToggle />
        </Group>
      </AppShell.Header>
      <AppShell.Main>
        <ServerStatus />
        <Outlet />
      </AppShell.Main>
    </AppShell>
  );
}
