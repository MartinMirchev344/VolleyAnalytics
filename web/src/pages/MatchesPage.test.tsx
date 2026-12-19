import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { summary } from "../test/fixtures";
import { renderPage, stubApi } from "../test/render";
import { MatchesPage } from "./MatchesPage";

describe("MatchesPage", () => {
  it("lists each match with its set scores, linking to it", async () => {
    stubApi({ "GET /api/matches": { body: [summary] } });
    renderPage(<MatchesPage />);
    const card = await screen.findByRole("link", { name: "Pirin Razlog against Metalurg Pernik" });
    expect(card).toHaveAttribute("href", `/matches/${summary.id}`);
    // The third set is unfinished, so it does not count.
    expect(screen.getByLabelText("Sets 2 to 0")).toBeInTheDocument();
    expect(screen.getByText("25–15, 25–16, 24–23")).toBeInTheDocument();
    expect(screen.getByText("Follows Metalurg Pernik")).toBeInTheDocument();
  });

  it("says how to add a match when there are none", async () => {
    stubApi({ "GET /api/matches": { body: [] } });
    renderPage(<MatchesPage />);
    expect(await screen.findByText(/No matches yet/)).toBeInTheDocument();
  });
});
