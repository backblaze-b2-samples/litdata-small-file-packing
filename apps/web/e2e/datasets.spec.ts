import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route(/^https?:\/\//, (route) => {
    const host = new URL(route.request().url()).hostname;
    return host === "127.0.0.1" || host === "localhost" ? route.continue() : route.abort();
  });
});

test("imports, inspects, trains and benchmarks BridgeData RLDS steps", async ({ page }) => {
  test.setTimeout(90_000);
  await page.goto("/datasets");
  await page.getByRole("button", { name: "New dataset" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByText(/first three BridgeData V2 RLDS train shards/)).toBeVisible();
  await dialog.getByLabel("Name", { exact: true }).fill("Bridge fixture");
  await dialog.getByRole("button", { name: "Create and pack" }).click();
  await expect(page.getByRole("heading", { name: "Bridge fixture" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Train on v1" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("cell", { name: "510", exact: true }).first()).toBeVisible();

  await page.getByRole("button", { name: "Read item" }).click();
  await expect(page.getByRole("img", { name: /Camera 0 view/ })).toBeVisible();
  await expect(page.getByText("Checksum matches the raw manifest")).toBeVisible();
  await expect(page.getByRole("link", { name: "CC BY 4.0" })).toBeVisible();

  await page.getByRole("button", { name: "Train on v1" }).click();
  await page.getByRole("button", { name: "Start run" }).click();
  await expect(page.getByRole("heading", { name: "Training loss" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Held-out action MSE")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Held-out gripper accuracy", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Download checkpoint.pt" })).toBeEnabled();

  await page.getByRole("link", { name: "bridge-fixture", exact: true }).click();
  await page.getByRole("button", { name: "Benchmark v1" }).click();
  await page.getByRole("combobox", { name: "DataLoader workers" }).click();
  await page.getByRole("option", { name: /^0 / }).click();
  await page.getByRole("button", { name: "Start run" }).click();
  await expect(page.getByText("Packed vs per-object reads", { exact: true })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/510 unique of 510/)).toBeVisible();
});

test("dashboard, runs and generic file browser still render", async ({ page }) => {
  for (const [url, name] of [["/", "Dashboard"], ["/runs", "Runs"], ["/files", "Files"]]) {
    await page.goto(url);
    await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();
  }
});
