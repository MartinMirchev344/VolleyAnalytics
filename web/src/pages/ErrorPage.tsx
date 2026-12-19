import { Alert, Anchor, Code, Container, Text, Title } from "@mantine/core";
import { isRouteErrorResponse, Link, useRouteError } from "react-router";

/** Shown instead of a page that failed while drawing, so the app never goes blank. */
export function ErrorPage() {
  const error = useRouteError();
  const message = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : String(error);
  return (
    <Container size="sm" py="xl">
      <Title order={1}>Something went wrong</Title>
      <Text my="md">This page failed to show. Reloading may help; the data is not affected.</Text>
      <Alert color="red" mb="md">
        <Code>{message}</Code>
      </Alert>
      <Anchor component={Link} to="/" reloadDocument>
        Back to the matches
      </Anchor>
    </Container>
  );
}
