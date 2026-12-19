import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { renderPage, stubApi } from "../test/render";
import { HomePage } from "./HomePage";

describe("HomePage", () => {
  it("shows that the database is connected", async () => {
    stubApi({ "GET /api/health": { body: { status: "ok", database: true } } });
    renderPage(<HomePage />);
    expect(await screen.findByText("Database connected")).toBeInTheDocument();
  });

  it("says when the server does not answer", async () => {
    stubApi({ "GET /api/health": { status: 500, body: { detail: "Broken" } } });
    renderPage(<HomePage />);
    expect(await screen.findByText("The server did not answer")).toBeInTheDocument();
    expect(screen.getByText("Broken")).toBeInTheDocument();
  });
});
