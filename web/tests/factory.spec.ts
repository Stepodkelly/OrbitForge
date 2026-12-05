import { test, expect, type Page } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";
const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
async function createProject(
  page: Page,
  name: string,
  choice = "surface-water",
) {
  await page.goto("/");
  await expect(
    page.getByRole("button", { name: "Create project", exact: true }),
  ).toBeEnabled();
  await page.getByLabel("Project name", { exact: true }).fill(name);
  await page
    .getByLabel("Project brief", { exact: true })
    .fill("Exercise the reusable factory modules");
  await page
    .getByRole("button", { name: "Create project", exact: true })
    .click();
  await expect(page).toHaveURL(/\/projects\//);
  await page
    .getByRole("radio", {
      name:
        choice === "custom-csv"
          ? /Custom CSV/
          : choice === "canopy-stress"
            ? /Canopy stress/
            : /Surface water/,
    })
    .check();
  await page
    .getByRole("button", { name: "Save decision", exact: true })
    .click();
  await expect(page.getByLabel("Mission name", { exact: true })).toBeVisible();
}
async function launch(page: Page) {
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  await expect(page.getByText("PLAN PREVIEW · NO RUN STARTED")).toBeVisible();
  await page.getByRole("button", { name: /Launch persisted run/ }).click();
}
async function finished(page: Page) {
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 30000 });
}

test("every module opens a large constellation workspace with usable mobile layout", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.goto("/");
  for (const name of [
    "Planning",
    "Evidence",
    "Datasets",
    "Training",
    "Testing",
    "Release",
  ]) {
    await page.getByRole("button", { name: new RegExp(`^${name},`) }).click();
    const dialog = page.getByRole("dialog", { name, exact: true });
    await expect(dialog).toBeVisible();
    const graph = dialog.getByRole("region", {
      name: "Connected runtime graph",
    });
    await expect
      .poll(async () => (await dialog.boundingBox())!.width)
      .toBeGreaterThan(1800);
    expect((await dialog.boundingBox())!.y).toBeLessThan(25);
    const box = (await graph.boundingBox())!;
    expect(box.width).toBeGreaterThan(1300);
    expect(box.height).toBeGreaterThan(600);
    await expect(
      dialog.getByLabel(`${name} records and findings`),
    ).toBeVisible();
    for (const node of await graph.locator(".fm-planet-node").all()) {
      const p = (await node.boundingBox())!;
      expect(p.x).toBeGreaterThanOrEqual(box.x);
      expect(p.x + p.width).toBeLessThanOrEqual(box.x + box.width + 1);
    }
    await dialog
      .getByRole("button", { name: "Pause workspace motion" })
      .click();
    expect(
      await graph
        .locator(".fm-orbit-canvas")
        .evaluate((e) => getComputedStyle(e, "::before").animationPlayState),
    ).toBe("paused");
    await dialog
      .getByRole("button", { name: "Resume workspace motion" })
      .click();
    await page.keyboard.press("Escape");
    await expect(dialog).not.toBeVisible();
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: /^Planning,/ }).click();
  const dialog = page.getByRole("dialog", { name: "Planning", exact: true });
  const graph = dialog.getByRole("region", { name: "Connected runtime graph" });
  await expect(dialog).toBeVisible();
  await expect
    .poll(() => graph.evaluate((e) => e.scrollWidth - e.clientWidth))
    .toBeLessThanOrEqual(1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    390,
  );
  await graph.locator(".fm-planet-node").last().click();
  await expect(graph.locator(".fm-planet-node").last()).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.emulateMedia({ reducedMotion: "reduce" });
  expect(
    await graph
      .locator(".fm-orbit-canvas")
      .evaluate((e) => getComputedStyle(e, "::before").animationName),
  ).toBe("none");
  await page.keyboard.press("Escape");
});

test("factory modules and project journey preserve outputs, navigation and refresh", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await createProject(page, "Browser factory project");
  await launch(page);
  await finished(page);
  const projectPath = new URL(page.url()).pathname;
  await page.getByRole("button", { name: /^Testing,/ }).click();
  await expect(page.getByLabel("Testing branch graph")).toBeVisible();
  await expect(
    page.getByText("Join / recorded outputs", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: /Spatial check/ }).click();
  await expect(page.locator(".fm-orbit-selection")).toBeVisible();
  await page.getByRole("button", { name: "Prediction", exact: true }).click();
  await page
    .getByRole("button", { name: /Select cell/ })
    .first()
    .click();
  await expect(
    page.getByRole("heading", { name: "Selected cell" }),
  ).toBeVisible();
  const downloading = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download run manifest" }).click();
  expect((await downloading).suggestedFilename()).toBe("manifest.json");
  await page.screenshot({
    path: path.join(root, "test-results/project-desktop.png"),
    fullPage: true,
  });
  await page.reload();
  await finished(page);
  await expect(
    page.getByRole("heading", { name: "Browser factory project", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Factory", exact: true }).click();
  await expect(page).toHaveURL(/:\d+\/$/);
  await expect(page.locator(".fm-module")).toHaveCount(6);
  await page
    .getByLabel("Following project", { exact: true })
    .selectOption(projectPath.split("/").at(-1)!);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.getByRole("button", { name: /^Evidence,/ }).click();
  const dialog = page.getByRole("dialog", { name: "Evidence", exact: true });
  await expect(dialog).toBeVisible();
  expect(await dialog.evaluate((e) => getComputedStyle(e).animationName)).toBe(
    "none",
  );
  await page.keyboard.press("Escape");
  await expect(dialog).not.toBeVisible();
  await page.screenshot({
    path: path.join(root, "test-results/home-desktop.png"),
    fullPage: true,
  });
  await page
    .locator(".project-card")
    .filter({ hasText: "Browser factory project" })
    .click();
  await finished(page);
  expect(new URL(page.url()).pathname).toBe(projectPath);
  expect(errors).toEqual([]);
});
test("custom CSV source request stays open until valid configuration", async ({
  page,
}) => {
  await createProject(page, "Generic CSV factory project", "custom-csv");
  await page.getByRole("radio", { name: /Configure dataset/ }).check();
  await page.getByRole("button", { name: "Open dataset setup" }).click();
  await expect(page.locator(".coordinator-card.is-pending")).toHaveCount(1);
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(root, "examples/custom-classifier.csv"));
  await expect(page.getByText(/180 rows received/)).toBeVisible();
  await page
    .getByLabel("Binary target", { exact: true })
    .selectOption("outcome");
  await launch(page);
  await finished(page);
  await expect(
    page.getByText("Uploaded dataset · see label review"),
  ).toBeVisible();
  await expect(page.locator(".coordinator-card.is-pending")).toHaveCount(0);
});
test("mobile home and project forms fit; invalid date remains safe", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: path.join(root, "test-results/home-mobile.png"),
    fullPage: true,
  });
  await createProject(page, "Mobile factory project");
  await page.getByLabel("Issue time", { exact: true }).fill("");
  await expect(
    page.getByRole("button", { name: /Review mission plan/ }),
  ).toBeDisabled();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: path.join(root, "test-results/project-mobile.png"),
    fullPage: true,
  });
  expect(errors).toEqual([]);
});
test("actual failure, linked retry and corrected run stay in one project", async ({
  page,
}) => {
  const rows = ["signal,context,target"];
  for (let i = 0; i < 120; i++)
    rows.push(`${i % 7},${i % 3},${Math.floor(i / 5) === 1 ? 1 : 0}`);
  const uploaded = await page.request.post("/api/v1/datasets", {
    data: { name: "Class coverage failure fixture", csv: rows.join("\n") },
  });
  const dataset = await uploaded.json();
  const spec = {
    name: "Training coverage failure",
    brief: "Exercise actual failure",
    recipe_id: "custom-csv",
    seed: 42,
    sample_count: 120,
    issue_time: "2026-12-05T00:00:00Z",
    stress: "none",
    dataset_id: dataset.dataset_id,
    target_column: "target",
    feature_columns: ["signal", "context"],
  };
  const plan = await (
    await page.request.post("/api/v1/plans", { data: spec })
  ).json();
  const run = await (
    await page.request.post("/api/v1/runs", { data: { plan_id: plan.plan_id } })
  ).json();
  await page.goto("/?run=" + run.run_id);
  await expect(page.getByText("Run failed", { exact: true })).toBeVisible({
    timeout: 20000,
  });
  await page.getByRole("button", { name: /^Training,/ }).click();
  await expect(page.locator(".fm-planet-node.failed")).toBeVisible();
  const retryResponse = page.waitForResponse(
    (r) =>
      r.url().endsWith("/runs/" + run.run_id + "/retry") &&
      r.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Retry as new run" }).click();
  const retried = await (await retryResponse).json();
  expect(retried.retry_of).toBe(run.run_id);
  expect(retried.project_id).toBe(run.project_id);
  await expect(page.locator(".retry-line")).toContainText("Retry of");
  await expect(page.getByText("Run failed", { exact: true })).toBeVisible({
    timeout: 20000,
  });
  const configured = await page.request.post(
    "/api/v1/projects/" + run.project_id + "/configure",
    { data: { ...spec, name: "Corrected split configuration", seed: 43 } },
  );
  expect(configured.ok()).toBeTruthy();
  const corrected = await (
    await page.request.post("/api/v1/runs", {
      data: { project_id: run.project_id },
    })
  ).json();
  await page.goto("/projects/" + run.project_id + "?run=" + corrected.run_id);
  await finished(page);
  await expect(
    page.getByLabel("Viewing run", { exact: true }).locator("option"),
  ).toHaveCount(4);
});
test("one-click sample creates a project and preserves time exclusions", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Launch sample mission/ }).click();
  await finished(page);
  await expect(page).toHaveURL(/\/projects\/.+\?run=/);
  const temporal = page
    .locator(".test-card")
    .filter({ hasText: "Exclude observations after issue time" });
  await expect(temporal).toContainText("326 late fixture rows were excluded");
});
test("required decision really pauses training and resumes after recorded answer", async ({
  page,
}) => {
  await createProject(page, "Coordinator checkpoint project");
  await page.getByRole("button", { name: /Add checkpoint/ }).click();
  await page.getByLabel(/Pause the dependent stage/).check();
  await page
    .getByRole("button", { name: "Create checkpoint", exact: true })
    .click();
  await expect(page.locator(".coordinator-card.is-pending")).toHaveCount(1);
  await launch(page);
  await expect(
    page.getByText("Waiting for your direction", { exact: true }),
  ).toBeVisible({ timeout: 20000 });
  await page.getByRole("button", { name: /^Training,/ }).click();
  await expect(page.locator(".fm-planet-node.waiting_for_input")).toBeVisible();
  await page.screenshot({
    path: path.join(root, "test-results/project-waiting.png"),
    fullPage: true,
  });
  await page.getByRole("radio", { name: /Continue frozen plan/ }).check();
  await page
    .getByRole("button", { name: "Save decision", exact: true })
    .click();
  await finished(page);
  await expect(page.locator(".coordinator-card.is-pending")).toHaveCount(0);
  await page.reload();
  await finished(page);
  await expect(page.locator(".history-list")).toContainText(
    "Continue frozen plan",
  );
});
