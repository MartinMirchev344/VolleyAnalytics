import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { detail, MATCH_ID, rallyList, withDecision } from "../test/fixtures";
import { renderPage, stubApi } from "../test/render";
import { ReviewPage } from "./ReviewPage";

const base = `/api/matches/${MATCH_ID}`;
const [first, second, third] = rallyList.rallies as [
  (typeof rallyList.rallies)[0],
  (typeof rallyList.rallies)[0],
  (typeof rallyList.rallies)[0],
];
const decisionUrl = (id: string) => `PUT ${base}/rallies/${id}/decision`;

function setup() {
  let state = rallyList;
  const decide = (id: string) => (body: unknown) => {
    state = withDecision(state, id, (body as { decision: string | null }).decision);
    return { body: state };
  };
  const calls = stubApi({
    [`GET ${base}`]: { body: detail },
    [`GET ${base}/rallies`]: { body: rallyList },
    [decisionUrl(first.id)]: decide(first.id),
    [decisionUrl(second.id)]: decide(second.id),
    [decisionUrl(third.id)]: decide(third.id),
  });
  renderPage(<ReviewPage />, `/matches/${MATCH_ID}/review`, "/matches/:matchId/review");
  return calls;
}

const current = () => screen.findByRole("heading", { level: 2 });

describe("ReviewPage", () => {
  it("opens on the first rally that needs a review, with the model's call marked", async () => {
    setup();
    expect(await current()).toHaveTextContent("Set 1 · Rally 2");
    expect(screen.getByText("How did Metalurg Pernik lose the point?")).toBeInTheDocument();
    const suggested = screen.getByRole("button", { name: /^2\s*Attack error/ });
    expect(suggested).toHaveTextContent("Model");
    expect(screen.getByLabelText("Model agreement")).toHaveTextContent("Model right 1 of 1 (100%)");
  });

  it("takes a decision by number key and moves on to the next rally", async () => {
    const calls = setup();
    await current();
    await userEvent.keyboard("1");
    await waitFor(() => expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Rally 3"));
    expect(calls.find((call) => call.key === decisionUrl(second.id))?.body).toEqual({ decision: "serve_error" });
    expect(screen.getByLabelText("Model agreement")).toHaveTextContent("Model right 1 of 2 (50%)");
  });

  it("accepts the model's call with Enter, and U undoes it", async () => {
    const calls = setup();
    await current();
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Rally 3"));
    await userEvent.keyboard("u");
    await waitFor(() => expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Rally 2"));
    expect(calls.filter((call) => call.key === decisionUrl(second.id)).map((call) => call.body)).toEqual([
      { decision: "attack_error" },
      { decision: null },
    ]);
    expect(screen.getByText("Not reviewed")).toBeInTheDocument();
  });

  it("filters the list and steps through it with N and P", async () => {
    setup();
    await current();
    await userEvent.click(screen.getByRole("radio", { name: "To review (2)" }));
    expect(screen.queryByRole("button", { name: /rally 1,/ })).not.toBeInTheDocument();
    await userEvent.keyboard("n");
    expect(await current()).toHaveTextContent("Rally 3");
    await userEvent.keyboard("p");
    expect(await current()).toHaveTextContent("Rally 2");
  });

  it("opens a rally from the list and shows its reviewed call", async () => {
    setup();
    await current();
    await userEvent.click(screen.getByRole("button", { name: /Set 1, rally 1,/ }));
    expect(await current()).toHaveTextContent("Rally 1");
    expect(screen.getByText("Reviewed: Kill")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^2\s*Kill/, pressed: true })).toBeInTheDocument();
  });
});
