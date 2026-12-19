import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { Schemas } from "../api/client";
import { detail, MATCH_ID, touchList } from "../test/fixtures";
import { renderPage, stubApi } from "../test/render";
import { DetailsPage } from "./DetailsPage";

const base = `/api/matches/${MATCH_ID}`;

function setup() {
  let match: Schemas["MatchDetail"] = detail;
  let touches: Schemas["TouchList"] = touchList;
  const calls = stubApi({
    [`GET ${base}`]: () => ({ body: match }),
    [`GET ${base}/touches`]: () => ({ body: touches }),
    [`PATCH ${base}`]: (body) => {
      match = { ...match, ...(body as object) };
      return { body: match };
    },
    [`PATCH ${base}/teams/away`]: (body) => {
      match = { ...match, away_team: (body as { name: string }).name };
      return { body: match };
    },
    [`PATCH ${base}/roster/7`]: (body) => {
      const number = (body as { number?: number }).number;
      if (number === 11) return { status: 400, body: { detail: "#11 is already on the roster." } };
      touches = { ...touches, roster: [{ ...touches.roster[0]!, jersey_number: number ?? 7 }] };
      return { body: touches };
    },
  });
  renderPage(<DetailsPage />, `/matches/${MATCH_ID}/details`, "/matches/:matchId/details");
  return calls;
}

const sent = (calls: ReturnType<typeof stubApi>, key: string) =>
  calls.filter((call) => call.key === key).map((call) => call.body);

describe("DetailsPage", () => {
  it("saves only the details that changed, and renames a team", async () => {
    const calls = setup();
    const save = await screen.findByRole("button", { name: "Save changes" });
    expect(save).toBeDisabled();
    expect(screen.getByLabelText("City")).toHaveValue("Razlog");

    await userEvent.type(screen.getByLabelText("Venue"), "Sports Hall");
    await userEvent.type(screen.getByLabelText("Spectators"), "250");
    await userEvent.clear(screen.getByLabelText("City"));
    const away = screen.getByRole("textbox", { name: /Away team/ });
    await userEvent.clear(away);
    await userEvent.type(away, "Metalurg");
    await userEvent.click(save);

    await waitFor(() => expect(sent(calls, `PATCH ${base}/teams/away`)).toEqual([{ name: "Metalurg" }]));
    expect(sent(calls, `PATCH ${base}`)).toEqual([{ venue: "Sports Hall", city: null, spectators: 250 }]);
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("refuses a blank team name and can undo the edits", async () => {
    setup();
    const home = await screen.findByRole("textbox", { name: /Home team/ });
    await userEvent.clear(home);
    expect(screen.getAllByText("A team needs a name")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Undo changes" }));
    expect(home).toHaveValue("Pirin Razlog");
  });

  it("gives a player another number, and says when it is taken", async () => {
    const calls = setup();
    const number = await screen.findByLabelText("Number of #7");
    await userEvent.clear(number);
    await userEvent.type(number, "11{Enter}");
    expect(await screen.findByText("#11 is already on the roster.")).toBeInTheDocument();
    const again = await screen.findByLabelText("Number of #7");
    await userEvent.clear(again);
    await userEvent.type(again, "9{Enter}");
    expect(await screen.findByLabelText("Number of #9")).toBeInTheDocument();
    expect(sent(calls, `PATCH ${base}/roster/7`)).toEqual([{ number: 11 }, { number: 9 }]);
  });
});
