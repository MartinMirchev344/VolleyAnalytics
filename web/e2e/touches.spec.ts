import { expect, test, type Page } from "@playwright/test";

const heading = (page: Page) => page.getByRole("heading", { level: 2, name: /^Set/ });
const field = (page: Page) => page.getByLabel("Jersey number");

async function openTouches(page: Page) {
  await page.goto("/");
  await page.getByRole("link", { name: "E2E Home against E2E Away" }).click();
  await page.getByRole("tab", { name: "Touch checking" }).click();
  await expect(page).toHaveURL(/\/touches/);
  return page.url().match(/matches\/([0-9a-f-]{36})/)?.[1] ?? "";
}

async function touchesOf(page: Page, matchId: string) {
  return (await page.request.get(`/api/matches/${matchId}/touches`)).json();
}

test("the touch's player box is drawn over the video", async ({ page }) => {
  await openTouches(page);
  await expect(heading(page)).toHaveText("Set 1 · Rally 1 · 0–1");
  const video = page.getByLabel("Match video");
  // The clip stops on the touch's frame (28 s).
  await expect
    .poll(
      () => video.evaluate((element: HTMLVideoElement) => (element.paused ? element.currentTime : -1)),
      { timeout: 15_000 },
    )
    .toBeCloseTo(28, 0);
  // The box (x 100–160, y 40–150 in video pixels) is drawn in yellow on its left edge.
  const pixel = await page
    .getByLabel("Click a player to zoom there")
    .evaluate((canvas: HTMLCanvasElement) => Array.from(canvas.getContext("2d")!.getImageData(100, 95, 1, 1).data));
  expect(pixel[0]).toBeGreaterThan(200);
  expect(pixel[1]).toBeGreaterThan(150);
  expect(pixel[2]).toBeLessThan(90);
});

test("numbers, rejections and added touches are saved from the keyboard", async ({ page }) => {
  const matchId = await openTouches(page);
  await expect(heading(page)).toHaveText("Set 1 · Rally 1 · 0–1");
  await expect(field(page)).toHaveValue("7");
  await expect(field(page)).toBeFocused();

  // A new number, then on to the next touch.
  await page.keyboard.press("Control+A");
  await page.keyboard.type("12");
  await page.keyboard.press("Enter");
  await expect(heading(page)).toHaveText("Set 1 · Rally 2 · 1–1");
  await expect(page.getByRole("button", { name: /Set 1, rally 1: Attack #12, numbered/ })).toBeVisible();
  await expect(page.getByLabel("Name of #12")).toBeVisible();

  // Back, take the number away, and give #7 again.
  await page.keyboard.press("p");
  await expect(heading(page)).toHaveText("Set 1 · Rally 1 · 0–1");
  await page.keyboard.press("Delete");
  await expect(page.getByRole("button", { name: /Set 1, rally 1: Attack .*no number/ })).toBeVisible();
  await page.keyboard.press("Control+A");
  await page.keyboard.type("7");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: /Set 1, rally 1: Attack #7, numbered/ })).toBeVisible();

  // Reject and bring back.
  await page.keyboard.press("p");
  await page.keyboard.press("x");
  await expect(page.getByRole("button", { name: /Set 1, rally 1: .*rejected/ })).toBeVisible();
  await page.keyboard.press("p");
  await expect(page.getByRole("button", { name: "X Bring the touch back" })).toBeVisible();
  await page.keyboard.press("x");
  await expect(page.getByRole("button", { name: /Set 1, rally 1: Attack #7, numbered/ })).toBeVisible();

  // Add a missed dig at this moment, then remove it again.
  await page.getByRole("button", { name: "Add" }).click();
  await expect(page.getByRole("button", { name: "X Remove this added touch" })).toBeVisible();
  let stored = await touchesOf(page, matchId);
  expect(stored.touches).toHaveLength(4);
  await page.keyboard.press("x");
  await expect(page.getByRole("button", { name: "X Remove this added touch" })).toBeHidden();

  stored = await touchesOf(page, matchId);
  expect(stored.touches).toHaveLength(3);
  expect(stored.touches.map((touch: { jersey: number | null }) => touch.jersey)).toEqual([7, 7, 7]);
  expect(stored.touches.some((touch: { rejected: boolean }) => touch.rejected)).toBe(false);
});

test("a set is marked checked and a player renamed", async ({ page }) => {
  const matchId = await openTouches(page);
  // Two quick clicks: both are saved, in order, and the box ends unchecked.
  const checked = page.getByRole("checkbox", { name: "Set 1 checked" });
  await checked.click();
  await expect(checked).toBeChecked();
  await checked.click();
  await expect(checked).not.toBeChecked();
  await expect.poll(async () => (await touchesOf(page, matchId)).sets[0].checked).toBe(false);
  await checked.click();
  await expect.poll(async () => (await touchesOf(page, matchId)).sets[0].checked).toBe(true);
  await expect(checked).toBeChecked();
  await checked.click();
  await expect.poll(async () => (await touchesOf(page, matchId)).sets[0].checked).toBe(false);

  const name = page.getByLabel("Name of #7");
  await name.fill("Seven");
  await name.press("Enter");
  await expect.poll(async () => (await touchesOf(page, matchId)).roster[0].name).toBe("Seven");
  await page.getByLabel("Name of #7").fill("E2E Hitter");
  await page.getByLabel("Name of #7").press("Enter");
  await expect.poll(async () => (await touchesOf(page, matchId)).roster[0].name).toBe("E2E Hitter");
});
