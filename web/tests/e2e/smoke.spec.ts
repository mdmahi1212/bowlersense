import path from "node:path";
import { expect, test } from "@playwright/test";

const data = path.resolve(process.cwd(), "test-results", "e2e-stack"); // Playwright runs from web/

test("upload a synthetic delivery and see the results", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Analyse a bowling action" })).toBeVisible();
  await page.getByTestId("video-input").setInputFiles(path.join(data, "delivery.mp4"));
  await page.getByText("Advanced: import keypoints").click();
  await page.getByTestId("pose-input").setInputFiles(path.join(data, "delivery.pose.json"));
  await page.getByRole("button", { name: "Upload and analyse" }).click();

  await page.waitForURL(/\/sessions\/[0-9a-f-]{36}$/);
  await expect(page.getByTestId("technique-score")).toBeVisible({ timeout: 200_000 });
  await expect(page.getByTestId("legality-verdict").first()).toHaveText("NOT LEGAL");
  await expect(page.getByTestId("coach-report")).toContainText("not medical advice");
  await expect(page.getByTestId("quality-card")).toBeVisible();
  await expect(page.getByTestId("view-arm-card")).toBeVisible();
  await page.screenshot({ path: "test-results/screens/session.png", fullPage: true });

  await page.getByRole("link", { name: "Details" }).first().click();
  await expect(page.getByRole("heading", { name: /Delivery 1 of 1/ })).toBeVisible();
  await expect(page.getByText("Release loop")).toBeVisible();
  await expect(page.getByText("Elbow at release").first()).toBeVisible();
  await expect(page.getByRole("button", { name: "Set release here" })).toBeVisible();
  await expect(page.locator("video")).toHaveCount(2); // player + release loop
  await expect(page.getByRole("link", { name: "Export slow-mo MP4" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Side by side" })).toBeVisible();
  await page.getByRole("button", { name: "angle", exact: true }).click();
  await page.getByRole("tab", { name: "Measurements" }).click();
  await expect(page.getByText("No measurements yet.")).toBeVisible();
  await page.getByRole("tab", { name: "Faults" }).click();
  await expect(page.getByText("Front knee collapse").first()).toBeVisible();
  await page.getByRole("tab", { name: "Legality" }).click();
  await expect(page.getByTestId("rules-table")).toBeVisible();
  await expect(page.getByTestId("manual-elbow")).toBeVisible();
  await page.screenshot({ path: "test-results/screens/delivery.png", fullPage: true });

  await page.getByRole("link", { name: "Sessions", exact: true }).first().click();
  await expect(page.getByRole("link", { name: "delivery", exact: true })).toBeVisible();
  for (const name of ["Bowlers", "Compare actions", "Models", "Settings"]) {
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  }
  expect(errors).toEqual([]);
});
