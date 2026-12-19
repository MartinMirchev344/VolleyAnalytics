import { Anchor, Container, Text, Title } from "@mantine/core";
import { Link } from "react-router";

export function NotFoundPage() {
  return (
    <Container size="sm" py="xl">
      <Title order={1}>Page not found</Title>
      <Text my="md">There is no page at this address.</Text>
      <Anchor component={Link} to="/">
        Back to the matches
      </Anchor>
    </Container>
  );
}
