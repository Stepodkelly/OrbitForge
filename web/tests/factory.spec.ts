import { test, expect } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

test("judge launches a factory run, inspects evidence, downloads and reloads", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByText("SYSTEMS NOMINAL")).toBeVisible();
  await page.screenshot({
    path: path.join(root, "test-results/home-desktop.png"),
    fullPage: true,
  });
  await page
    .getByLabel("Mission name", { exact: true })
    .fill("Browser factory mission");
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  await expect(page.getByText("PLAN PREVIEW · NO RUN STARTED")).toBeVisible();
  await page.getByRole("button", { name: /Launch persisted run/ }).click();
  await expect(
    page.getByRole("heading", { name: "Browser factory mission", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 30000 });
  await page.getByRole("button", { name: "Prediction", exact: true }).click();
  await page
    .getByRole("button", { name: /Select cell/ })
    .first()
    .click();
  await expect(
    page.getByRole("heading", { name: "Selected cell" }),
  ).toBeVisible();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download run manifest" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("manifest.json");
  await page.screenshot({
    path: path.join(root, "test-results/run-desktop.png"),
    fullPage: true,
  });
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Browser factory mission", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("generic CSV creates a separate mission through the same factory", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByText("SYSTEMS NOMINAL")).toBeVisible();
  await page.getByLabel("Recipe", { exact: true }).selectOption("custom-csv");
  await page
    .locator('input[type="file"]')
    .setInputFiles(path.join(root, "examples/custom-classifier.csv"));
  await expect(page.getByText(/180 rows received/)).toBeVisible();
  await page
    .getByLabel("Binary target", { exact: true })
    .selectOption("outcome");
  await page
    .getByLabel("Mission name", { exact: true })
    .fill("Generic CSV browser mission");
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  await page.getByRole("button", { name: /Launch persisted run/ }).click();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 30000 });
  await expect(page.getByText(/User supplied dataset/i).first()).toBeVisible();
});

test("mobile catalog remains usable and invalid date does not crash", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Define a mission" }),
  ).toBeVisible();
  await page.getByLabel("Issue time", { exact: true }).fill("");
  await expect(
    page.getByRole("button", { name: /Review mission plan/ }),
  ).toBeDisabled();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: path.join(root, "test-results/home-mobile.png"),
    fullPage: true,
  });
  expect(errors).toEqual([]);
});

test("actual failed training is visible, retry is linked, corrected configuration succeeds", async ({
  page,
}) => {
  // Group 1 belongs to evaluation at seed 42 and training at seed 43.
  // The initial training partition therefore genuinely lacks the positive class.
  const rows = ["signal,context,target"];
  for (let i = 0; i < 120; i++)
    rows.push(`${i % 7},${i % 3},${Math.floor(i / 5) === 1 ? 1 : 0}`);
  const uploaded = await page.request.post("/api/v1/datasets", {
    data: { name: "Class coverage failure fixture", csv: rows.join("\n") },
  });
  expect(uploaded.ok()).toBeTruthy();
  const dataset = await uploaded.json();
  const mission = {
    name: "Training coverage failure",
    brief: "Exercise a real failed stage",
    recipe_id: "custom-csv",
    seed: 42,
    sample_count: 120,
    issue_time: "2026-12-05T00:00:00Z",
    stress: "none",
    dataset_id: dataset.dataset_id,
    target_column: "target",
    feature_columns: ["signal", "context"],
  };
  const planResponse = await page.request.post("/api/v1/plans", {
    data: mission,
  });
  const plan = await planResponse.json();
  const created = await page.request.post("/api/v1/runs", {
    data: { plan_id: plan.plan_id },
  });
  const run = await created.json();
  await page.goto(`/?run=${run.run_id}`);
  await expect(page.getByText("Run failed", { exact: true })).toBeVisible({
    timeout: 20000,
  });
  const retryResponse = page.waitForResponse(
    (r) =>
      r.url().endsWith(`/runs/${run.run_id}/retry`) &&
      r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Retry as new run" }).click();
  const retried = await (await retryResponse).json();
  expect(retried.retry_of).toBe(run.run_id);
  await expect(page.locator(".retry-line")).toContainText("Retry of");
  await expect(page.getByText("Run failed", { exact: true })).toBeVisible({
    timeout: 20000,
  });
  const correctedPlan = await (
    await page.request.post("/api/v1/plans", {
      data: { ...mission, name: "Corrected split configuration", seed: 43 },
    })
  ).json();
  const corrected = await (
    await page.request.post("/api/v1/runs", {
      data: { plan_id: correctedPlan.plan_id },
    })
  ).json();
  await page.goto(`/?run=${corrected.run_id}`);
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 20000 });
});

test("homepage one-click sample is a real time-filtered factory run", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Launch sample mission/ }).click();
  await expect(
    page.getByRole("heading", {
      name: "Surface water · sample factory run",
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 20000 });
  const temporal = page
    .locator(".test-card")
    .filter({ hasText: "Exclude observations after issue time" });
  await expect(temporal).toContainText("pass");
  await expect(temporal).toContainText("326 late fixture rows were excluded");
});
