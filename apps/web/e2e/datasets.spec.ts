import { test, expect } from "@playwright/test";

test.describe("Smoke", () => {
  test("dashboard renders", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  });

  test("datasets page offers the create dialog with selectors", async ({ page }) => {
    await page.goto("/datasets");
    await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible();
    await page.getByRole("button", { name: "New dataset" }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await expect(page.getByText("Guidance: 2,000 items")).toBeVisible();
  });

  test("runs and files pages render", async ({ page }) => {
    await page.goto("/runs");
    await expect(page.getByRole("heading", { name: "Runs" })).toBeVisible();
    await page.goto("/files");
    await expect(page).toHaveURL(/files/);
  });
});
