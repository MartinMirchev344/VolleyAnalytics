import { expect, test } from "@playwright/test";

test("the app opens on the match list", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Matches" })).toBeVisible();
  await expect(page.getByRole("link", { name: "E2E Home against E2E Away" })).toBeVisible();
  await expect(page.getByText("The database is unreachable")).toBeHidden();
});

test("an unknown page says so and links home", async ({ page }) => {
  await page.goto("/no/such/page");
  await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();
  await page.getByRole("link", { name: "Back to the matches" }).click();
  await expect(page.getByRole("heading", { name: "Matches" })).toBeVisible();
});
