import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { routes } from "../routes";
import { boxScore, detail, MATCH_ID } from "../test/fixtures";
import { renderRoutes, stubApi } from "../test/render";

const match = `/api/matches/${MATCH_ID}`;

describe("MatchPage", () => {
  it("shows the match header with the box score tab open", async () => {
    stubApi({
      "GET /api/health": { body: { status: "ok", database: true } },
      [`GET ${match}`]: { body: detail },
      [`GET ${match}/boxscore?reviewed_only=false`]: { body: boxScore },
    });
    renderRoutes(routes, `/matches/${MATCH_ID}`);
    expect(await screen.findByRole("heading", { name: "Pirin Razlog – Metalurg Pernik" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Box score" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByLabelText("Sets 2 to 0")).toBeInTheDocument();
    expect(await screen.findByRole("table", { name: "Metalurg Pernik players" })).toBeInTheDocument();
  });

  it("says when the match does not exist", async () => {
    stubApi({
      "GET /api/health": { body: { status: "ok", database: true } },
      [`GET ${match}`]: { status: 404, body: { detail: "No such match." } },
      [`GET ${match}/boxscore?reviewed_only=false`]: { status: 404, body: { detail: "No such match." } },
    });
    renderRoutes(routes, `/matches/${MATCH_ID}`);
    expect(await screen.findByText("The match could not be loaded")).toBeInTheDocument();
    expect(screen.getByText("No such match.")).toBeInTheDocument();
  });
});
