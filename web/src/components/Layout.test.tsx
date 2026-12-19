import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { renderRoutes, stubApi } from "../test/render";
import { Layout } from "./Layout";

describe("Layout", () => {
  it("switches between light and dark mode", async () => {
    stubApi({ "GET /api/health": { body: { status: "ok", database: true } } });
    renderRoutes([{ path: "/", element: <Layout />, children: [{ index: true, element: <p>Page</p> }] }]);
    expect(screen.getByText("Page")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Switch to dark mode" }));
    expect(screen.getByRole("button", { name: "Switch to light mode" })).toBeInTheDocument();
  });

  it("warns when the database is unreachable", async () => {
    stubApi({ "GET /api/health": { body: { status: "ok", database: false } } });
    renderRoutes([{ path: "/", element: <Layout /> }]);
    expect(await screen.findByText("The database is unreachable")).toBeInTheDocument();
  });
});
