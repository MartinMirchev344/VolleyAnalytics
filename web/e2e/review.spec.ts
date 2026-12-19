import { expect, test, type Page } from "@playwright/test";

const heading = (page: Page) => page.getByRole("heading", { level: 2 });
const counter = (page: Page) => page.getByLabel("Model agreement");

async function openReview(page: Page) {
  await page.goto("/");
  await page.getByRole("link", { name: "E2E Home against E2E Away" }).click();
  await page.getByRole("tab", { name: "Point review" }).click();
  await expect(page).toHaveURL(/\/review/);
  return page.url().match(/matches\/([0-9a-f-]{36})/)?.[1] ?? "";
}

test("points are reviewed from the keyboard and saved", async ({ page }) => {
  const matchId = await openReview(page);
  await expect(heading(page)).toHaveText("Set 1 · Rally 1");

  // The clip starts 2 s before the team's last touch (at 28 s) and the video seeks there.
  const video = page.getByLabel("Match video");
  await expect
    .poll(() => video.evaluate((element: HTMLVideoElement) => element.readyState), { timeout: 15_000 })
    .toBeGreaterThan(0);
  await expect
    .poll(() => video.evaluate((element: HTMLVideoElement) => element.currentTime))
    .toBeGreaterThanOrEqual(25.9);

  await page.keyboard.press("Enter");
  await expect(heading(page)).toHaveText("Set 1 · Rally 2");
  await expect(counter(page)).toHaveText("Model right 1 of 1 (100%)");

  // Undo goes back and removes the review.
  await page.keyboard.press("u");
  await expect(heading(page)).toHaveText("Set 1 · Rally 1");
  await expect(page.getByText("Not reviewed")).toBeVisible();
  await expect(counter(page)).toHaveText("Model right 0 of 0");

  await page.keyboard.press("Enter");
  await expect(heading(page)).toHaveText("Set 1 · Rally 2");
  await page.keyboard.press("1"); // a serve error instead of the model's attack error
  await expect(heading(page)).toHaveText("Set 2 · Rally 1");
  await expect(counter(page)).toHaveText("Model right 1 of 2 (50%)");

  // A reload keeps the place, and the decisions were stored.
  await page.reload();
  await expect(heading(page)).toHaveText("Set 2 · Rally 1");
  await expect(page.getByRole("button", { name: /rally 2, .*Serve error, changed/ })).toBeVisible();
  const stored = await (await page.request.get(`/api/matches/${matchId}/rallies`)).json();
  expect(stored.agreement).toMatchObject({ reviewed: 2, agreed: 1 });

  // The box score now counts them as reviewed.
  await page.getByRole("tab", { name: "Box score" }).click();
  await page.getByRole("switch", { name: "Reviewed records only" }).click();
  await expect(page.getByText(/Counting the 2 reviewed rallies/)).toBeVisible();

  // Clear both reviews so the other tests see the seeded match.
  await page.getByRole("tab", { name: "Point review" }).click();
  for (const name of [/Set 1, rally 1,/, /Set 1, rally 2,/]) {
    await page.getByRole("button", { name }).click();
    await page.getByRole("button", { name: "Clear review" }).click();
    await expect(page.getByText("Not reviewed")).toBeVisible();
  }
  const cleared = await (await page.request.get(`/api/matches/${matchId}/rallies`)).json();
  expect(cleared.agreement.reviewed).toBe(0);
});

test("the filter shows only the rallies still to review", async ({ page }) => {
  await openReview(page);
  // Mantine hides the radio buttons themselves; their labels take the clicks.
  await page.getByText("To review (3)").click();
  await expect(page).toHaveURL(/show=todo/);
  await expect(page.getByRole("navigation", { name: "Rallies" }).getByRole("button")).toHaveCount(3);
  await page.getByText("Changed (0)").click();
  await expect(page.getByText("No rally was changed from the model's call.")).toBeVisible();
});
