import { Alert, Badge, Container, Group, Loader, Title } from "@mantine/core";
import { useQuery } from "@tanstack/react-query";

import { api } from "../api/client";

export function HomePage() {
  const health = useQuery({ queryKey: ["health"], queryFn: api.health });
  return (
    <Container size="lg">
      <Group justify="space-between" my="md">
        <Title order={1}>Matches</Title>
        {health.isPending && <Loader size="sm" aria-label="Checking the server" />}
        {health.data && (
          <Badge color={health.data.database ? "green" : "red"} variant="light">
            {health.data.database ? "Database connected" : "Database unreachable"}
          </Badge>
        )}
      </Group>
      {health.isError && (
        <Alert color="red" title="The server did not answer">
          {health.error.message}
        </Alert>
      )}
    </Container>
  );
}
