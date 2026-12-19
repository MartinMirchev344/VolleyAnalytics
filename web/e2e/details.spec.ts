import { expect, test, type Page } from "@playwright/test";

async function openDetails(page: Page) {
  await page.goto("/");
  await page.getByRole("link", { name: "E2E Home against E2E Away" }).click();
  await page.getByRole("tab", { name: "Details" }).click();
  await expect(page).toHaveURL(/\/details/);
  return page.url().match(/matches\/([0-9a-f-]{36})/)?.[1] ?? "";
}

async function save(page: Page) {
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(page.getByText("The match details are updated.").last()).toBeVisible();
}

test("match details and a team name are corrected and shown everywhere", async ({ page }) => {
  const matchId = await openDetails(page);
  await page.getByLabel("Venue").fill("E2E Arena");
  await page.getByLabel("Spectators").fill("120");
  await page.getByLabel("Second referee").fill("B. Referee");
  await page.getByRole("textbox", { name: /Away team/ }).fill("E2E Visitors");
  await save(page);

  await expect(page.getByRole("heading", { name: "E2E Home – E2E Visitors" })).toBeVisible();
  await expect(page.getByText(/E2E Arena/).first()).toBeVisible();
  const stored = await (await page.request.get(`/api/matches/${matchId}`)).json();
  expect(stored).toMatchObject({ venue: "E2E Arena", spectators: 120, referees: ["A. Referee", "B. Referee"] });

  // The list and the box score use the new name.
  await page.getByRole("link", { name: "Matches" }).click();
  await expect(page.getByRole("link", { name: "E2E Home against E2E Visitors" })).toBeVisible();

  // Put the seeded values back for the other tests.
  await openDetailsAs(page, "E2E Home against E2E Visitors");
  await page.getByLabel("Venue").fill("Hall");
  await page.getByLabel("Spectators").fill("");
  await page.getByLabel("Second referee").fill("");
  await page.getByRole("textbox", { name: /Away team/ }).fill("E2E Away");
  await page.getByRole("button", { name: "Save changes" }).click();
  // The first save's notice may still show, so wait for the stored values themselves.
  await expect
    .poll(async () => (await page.request.get(`/api/matches/${matchId}`)).json())
    .toMatchObject({ away_team: "E2E Away", venue: "Hall", spectators: null, referees: ["A. Referee"] });
  await expect(page.getByRole("heading", { name: "E2E Home – E2E Away" })).toBeVisible();
});

async function openDetailsAs(page: Page, name: string) {
  await page.getByRole("link", { name }).click();
  await page.getByRole("tab", { name: "Details" }).click();
}

test("a player gets another number and keeps their touches", async ({ page }) => {
  const matchId = await openDetails(page);
  const number = page.getByLabel("Number of #7");
  await number.fill("9");
  await number.press("Enter");
  await expect(page.getByLabel("Number of #9")).toBeVisible();
  let touches = await (await page.request.get(`/api/matches/${matchId}/touches`)).json();
  expect(touches.touches.map((touch: { jersey: number }) => touch.jersey)).toEqual([9, 9, 9]);

  await page.getByLabel("Number of #9").fill("7");
  await page.getByLabel("Number of #9").press("Enter");
  await expect(page.getByLabel("Number of #7")).toBeVisible();
  touches = await (await page.request.get(`/api/matches/${matchId}/touches`)).json();
  expect(touches.touches.map((touch: { jersey: number }) => touch.jersey)).toEqual([7, 7, 7]);
});
