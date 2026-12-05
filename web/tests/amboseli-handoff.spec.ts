import { expect, test } from "@playwright/test";

test.skip(process.env.ORBITFORGE_AMBOSELI_E2E !== "1", "Requires both local applications and the March source bundle.");

test("a factory launch releases the exact March assessment used for Best and Strict", async ({ page, context, request }) => {
  const pageErrors: string[] = [];
  context.on("page", tab => tab.on("pageerror", e => pageErrors.push(e.message)));
  page.on("pageerror", e => pageErrors.push(e.message));

  await page.goto("/");
  const launch = page.waitForResponse(r => r.url().endsWith("/workflows/amboseli/runs") && r.request().method() === "POST");
  await page.getByRole("button", { name: "Launch road assessment" }).click();
  const response = await launch;
  expect(response.ok()).toBeTruthy();
  const { run_id, project_id } = await response.json();
  expect(run_id).toMatch(/^[0-9a-f]{32}$/);
  const openApp = page.getByRole("link", { name: /Open Save the Animals/ });
  await expect(openApp).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("button", { name: "Training, Skipped. Open module details." })).toBeVisible();
  const gate = "node:release.road-exposure";
  const edges = page.locator(`path[data-target="${gate}"][data-source^="node:verify."]`);
  await expect(edges).toHaveCount(4);
  await page.getByRole("button", { name: "Replay module" }).click();
  await expect(edges).toHaveCount(0);
  await expect(edges).toHaveCount(4, { timeout: 20_000 });
  await page.getByRole("button", { name: "Exit replay" }).click();

  const artifact = await request.get(`/api/runs/${run_id}/road-exposure`);
  expect(artifact.ok()).toBeTruthy();
  const payload = await artifact.json();
  expect(payload.run_id).toBe(run_id);
  expect(payload.roads).toHaveLength(11);
  expect(payload.source_window).toMatchObject({start: "2026-03-09", end: "2026-03-20"});
  const popup = context.waitForEvent("page");
  await openApp.click();
  const app = await popup;
  await expect(app).toHaveURL(new RegExp(run_id));
  await expect(app.getByText(run_id, { exact: true })).toBeVisible();
  await expect(app.locator("#incident option:checked")).toHaveText("Sinet Delta Incident");
  const metrics = app.getByLabel("Route metrics");
  await expect(metrics).toContainText("9.0 km");
  await expect(app.getByLabel("Current route flood audit")).toContainText(/unsafe.*possible/i);
  await expect(app.locator("path.current-ground-route").first()).toBeAttached();
  await app.getByRole("button", { name: "Strict", exact: true }).click();
  await expect(metrics).toContainText("no ground route");
  await expect(app.locator("path.current-ground-route")).toHaveCount(0);
  await expect(app.getByLabel("Current route flood audit")).toContainText(/direct possible\/probable/i);
  await expect(app.getByRole("link", {name: /Back to factory run/i})).toHaveAttribute("href", new RegExp(run_id));

  const backToRun = app.getByRole("link", {name: /Back to factory run/i});
  // Simulate losing the released file while retaining a valid selected run.
  const downloadPath = `**/api/runs/${run_id}/road-exposure`;
  await app.route(downloadPath, route => route.fulfill({
    status: 500,
    contentType: "application/json",
    headers: { "Access-Control-Allow-Origin": "http://127.0.0.1:5174" },
    body: JSON.stringify({detail: {code: "road_exposure_integrity"}}),
  }));
  await app.reload();
  await expect(app.getByText("Factory assessment unavailable", {exact: true})).toBeVisible();
  await expect(backToRun).toHaveAttribute("href", new RegExp(run_id));
  await expect(app.getByRole("button", { name: "Best", exact: true })).toBeDisabled();
  await expect(app.locator("path.current-ground-route")).toHaveCount(0);
  await app.unroute(downloadPath);

  const missingUrl = new URL(app.url());
  missingUrl.searchParams.set("factoryRun", "00000000000000000000000000000000");
  await app.goto(missingUrl.href);
  await expect(app.getByText("Factory assessment unavailable", {exact: true}).first()).toBeVisible();
  await expect(app.getByRole("button", { name: "Best", exact: true })).toBeDisabled();
  await expect(app.locator("path.current-ground-route")).toHaveCount(0);
  expect(pageErrors).toEqual([]);
  console.log(`Verified factory project ${project_id}, run ${run_id}, roads ${payload.roads.length}.`);
});
