import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { boxScore, MATCH_ID } from "../test/fixtures";
import { renderPage, stubApi } from "../test/render";
import { BoxScorePage } from "./BoxScorePage";

const path = `/matches/${MATCH_ID}`;
const url = (reviewed: boolean) => `GET /api/matches/${MATCH_ID}/boxscore?reviewed_only=${reviewed}`;

describe("BoxScorePage", () => {
  it("shows the players' lines and marks unreviewed figures as estimates", async () => {
    stubApi({ [url(false)]: { body: boxScore } });
    renderPage(<BoxScorePage />, path, "/matches/:matchId");
    const table = await screen.findByRole("table", { name: "Metalurg Pernik players" });
    const row = within(table).getByText("Ivan Petrov").closest("tr");
    expect(row).not.toBeNull();
    // # 7, sets 1 1 *, points 7 1 5, serve 4 1 1, reception 5 1 60% 20%, attack 14 2 0 6 43%
    expect(within(row as HTMLElement).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      "7", "Ivan Petrov", "1", "1", "*", "7", "1", "5", "4", "1", "1", "5", "1", "60%", "20%",
      "14", "2", "0", "6", "43%", "0",
    ]);
    expect(screen.getByText("Estimates")).toBeInTheDocument();
    expect(screen.getByText(/12 of 128 rallies and 30 of 234 touches/)).toBeInTheDocument();
    expect(screen.getByText(/so Pirin Razlog has no player lines/)).toBeInTheDocument();
    expect(screen.getByText("unfinished")).toBeInTheDocument();
  });

  it("counts reviewed records only when asked", async () => {
    const calls = stubApi({
      [url(false)]: { body: boxScore },
      [url(true)]: { body: { ...boxScore, reviewed_only: true, records: { ...boxScore.records, unreviewed_rallies: 0, unreviewed_touches: 0 } } },
    });
    renderPage(<BoxScorePage />, path, "/matches/:matchId");
    await userEvent.click(await screen.findByRole("switch", { name: "Reviewed records only" }));
    expect(await screen.findByText(/Counting the 128 reviewed rallies/)).toBeInTheDocument();
    expect(screen.queryByText("Estimates")).not.toBeInTheDocument();
    expect(calls.map((call) => call.key)).toContain(url(true));
  });
});
