import { MantineProvider } from "@mantine/core";
import { Notifications, notifications } from "@mantine/notifications";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { createMemoryRouter, type RouteObject } from "react-router";
import { RouterProvider } from "react-router/dom";
import { vi } from "vitest";

import { theme } from "../theme";

/** Render routes at `path` with the app's providers and a fresh query cache. */
export function renderRoutes(routes: RouteObject[], path = "/") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  notifications.clean();
  return render(
    <MantineProvider theme={theme}>
      <Notifications />
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </MantineProvider>,
  );
}

export function renderPage(element: ReactElement, path = "/", pattern = "/") {
  return renderRoutes([{ path: pattern, element }], path);
}

type Reply = { status?: number; body: unknown };

/** Answer fetch calls by "METHOD /path" (the query string included), recording them. */
export function stubApi(replies: Record<string, Reply | ((body: unknown) => Reply)>) {
  const calls: { key: string; body: unknown }[] = [];
  const fetchStub = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const key = `${init?.method ?? "GET"} ${String(input)}`;
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ key, body });
    const found = replies[key];
    if (!found) return new Response(JSON.stringify({ detail: `No stub for ${key}` }), { status: 404 });
    const reply = typeof found === "function" ? found(body) : found;
    return new Response(JSON.stringify(reply.body), {
      status: reply.status ?? 200,
      headers: { "Content-Type": "application/json" },
    });
  });
  vi.stubGlobal("fetch", fetchStub);
  return calls;
}
