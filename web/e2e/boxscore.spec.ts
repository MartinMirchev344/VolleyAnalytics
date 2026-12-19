import { readFileSync } from "node:fs";

import { expect, test } from "@playwright/test";

test("a match opens from the list and shows its box score", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "E2E Home against E2E Away" }).click();
  await expect(page).toHaveURL(/\/matches\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("heading", { name: "E2E Home – E2E Away" })).toBeVisible();

  const players = page.getByRole("table", { name: "E2E Away players" });
  const hitter = players.getByRole("row").filter({ hasText: "E2E Hitter" });
  await expect(hitter).toBeVisible();
  // Three attacks by #7, two of them kills.
  await expect(hitter.getByRole("cell").first()).toHaveText("7");
  await expect(page.getByText("Estimates")).toBeVisible();

  await page.getByRole("switch", { name: "Reviewed records only" }).click();
  await expect(page.getByText(/Counting the \d+ reviewed rallies/)).toBeVisible();
  await expect(page.getByText("Estimates")).toBeHidden();
});

test("the box score downloads as CSV", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "E2E Home against E2E Away" }).click();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download CSV" }).click(),
  ]);
  expect(download.suggestedFilename()).toBe("E2E-Home-E2E-Away-box-score.csv");
  const rows = readFileSync(await download.path(), "utf-8").trimEnd().split("\r\n");
  expect(rows[0]).toMatch(/^Team,Number,Player,/);
  expect(rows.some((row) => row.startsWith("E2E Away,7,E2E Hitter,"))).toBe(true);
});

test("an unknown match says so", async ({ page }) => {
  await page.goto("/matches/00000000-0000-4000-8000-00000000abcd");
  await expect(page.getByText("The match could not be loaded")).toBeVisible();
  await expect(page.getByText("No such match.")).toBeVisible();
});
