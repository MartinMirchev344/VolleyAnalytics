import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { Schemas } from "../api/client";
import { detail, MATCH_ID, touchList } from "../test/fixtures";
import { renderPage, stubApi } from "../test/render";
import { TouchesPage } from "./TouchesPage";

type TouchList = Schemas["TouchList"];
const base = `/api/matches/${MATCH_ID}`;
const [first, second, third] = touchList.touches as [
  TouchList["touches"][0],
  TouchList["touches"][0],
  TouchList["touches"][0],
];

function setup() {
  let state: TouchList = touchList;
  const update = (id: string, fields: Partial<TouchList["touches"][0]>) => {
    state = { ...state, touches: state.touches.map((touch) => (touch.id === id ? { ...touch, ...fields } : touch)) };
    return { body: state };
  };
  const replies: Parameters<typeof stubApi>[0] = {
    [`GET ${base}`]: { body: detail },
    [`GET ${base}/touches`]: { body: touchList },
    [`GET ${base}/touches/boxes`]: { body: {} },
    [`DELETE ${base}/touches/${third.id}`]: () => {
      state = { ...state, touches: state.touches.filter((touch) => touch.id !== third.id) };
      return { body: state };
    },
    [`PUT ${base}/sets/1/checked`]: (body) => {
      state = { ...state, sets: [{ set: 1, checked: (body as { checked: boolean }).checked }] };
      return { body: state };
    },
    [`PATCH ${base}/roster/7`]: (body) => {
      state = { ...state, roster: [{ ...state.roster[0]!, ...(body as object) }] };
      return { body: state };
    },
  };
  for (const touch of touchList.touches) {
    replies[`PUT ${base}/touches/${touch.id}/jersey`] = (body) =>
      update(touch.id, { jersey: (body as { jersey_number: number | null }).jersey_number });
    replies[`PATCH ${base}/touches/${touch.id}`] = (body) => update(touch.id, body as object);
  }
  const calls = stubApi(replies);
  renderPage(<TouchesPage />, `/matches/${MATCH_ID}/touches`, "/matches/:matchId/touches");
  return calls;
}

const heading = () => screen.findByRole("heading", { level: 2, name: /^Set/ });
const field = () => screen.getByLabelText("Jersey number");
const sent = (calls: ReturnType<typeof stubApi>, key: string) =>
  calls.filter((call) => call.key === key).map((call) => call.body);

describe("TouchesPage", () => {
  it("opens on the first touch without a number, offering the suggestion", async () => {
    setup();
    expect(await heading()).toHaveTextContent("Set 1 · Rally 2");
    expect(field()).toHaveValue("11");
    expect(field()).toHaveFocus();
    expect(screen.getByText("Enter for #11 (received the last serve).")).toBeInTheDocument();
    expect(screen.getByLabelText("Progress")).toHaveTextContent("1 of 3 touches have a number");
  });

  it("gives a typed number and moves on to the next touch without one", async () => {
    const calls = setup();
    await heading();
    await userEvent.clear(field());
    await userEvent.type(field(), "9{Enter}");
    await waitFor(() => expect(screen.getByRole("heading", { level: 2, name: /^Set/ })).toHaveTextContent("Rally 2"));
    expect(sent(calls, `PUT ${base}/touches/${second.id}/jersey`)).toEqual([{ jersey_number: 9 }]);
    await waitFor(() => expect(screen.getByText("Remove this added touch")).toBeInTheDocument());
  });

  it("keeps letters out of the number and uses them as shortcuts", async () => {
    setup();
    await heading();
    await userEvent.type(field(), "p");
    expect(await heading()).toHaveTextContent("Rally 1");
    expect(field()).toHaveValue("7");
  });

  it("rejects a touch the model saw with X, and corrects skills and grades", async () => {
    const calls = setup();
    await heading();
    await userEvent.click(screen.getByRole("button", { name: "Perfect" }));
    await screen.findByRole("button", { name: "Perfect", pressed: true });
    await userEvent.click(screen.getByRole("button", { name: "Dig", pressed: false }));
    // A dig is graded good or poor.
    expect(await screen.findByRole("button", { name: "Good" })).toBeInTheDocument();
    expect(sent(calls, `PATCH ${base}/touches/${second.id}`)).toEqual([{ grade: "perfect" }, { skill: "dig" }]);
    await userEvent.keyboard("x");
    await waitFor(() =>
      expect(sent(calls, `PATCH ${base}/touches/${second.id}`)).toContainEqual({ rejected: true }),
    );
  });

  it("removes an added touch, checks a set and names a player", async () => {
    const calls = setup();
    await heading();
    await userEvent.click(screen.getByRole("button", { name: /rally 2: Dig/ }));
    await userEvent.click(await screen.findByRole("button", { name: /Remove this added touch/ }));
    await waitFor(() => expect(sent(calls, `DELETE ${base}/touches/${third.id}`)).toHaveLength(1));

    await userEvent.click(screen.getByRole("checkbox", { name: "Set 1 checked" }));
    await waitFor(() => expect(sent(calls, `PUT ${base}/sets/1/checked`)).toEqual([{ checked: true }]));

    const name = screen.getByLabelText("Name of #7");
    await userEvent.clear(name);
    await userEvent.type(name, "Ivan P.{Enter}");
    await waitFor(() => expect(sent(calls, `PATCH ${base}/roster/7`)).toEqual([{ name: "Ivan P." }]));
    expect(first.jersey).toBe(7);
  });
});
