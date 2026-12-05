import { expect, test } from "@playwright/test";

test.skip(process.env.ORBITFORGE_AMBOSELI_E2E !== "1", "Requires the two local applications and the March radar bundle.");

test("one run trains, predicts March water and drives both route policies", async ({page, context, request}) => {
  test.setTimeout(120_000);
  const errors: string[] = [];
  context.on("page", tab => tab.on("pageerror", error => errors.push(error.message)));
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/");
  const launching = page.waitForResponse(response => response.url().endsWith("/workflows/amboseli-trained/runs"));
  await page.getByRole("button", {name: "Train and assess roads"}).click();
  const launched = await launching;
  expect(launched.ok()).toBeTruthy();
  const { run_id } = await launched.json();
  const handoff = page.getByRole("link", {name: "Open Save the Animals"});
  await expect(handoff).toBeVisible({timeout: 75_000});
  const artifactResponse = await request.get(`/api/runs/${run_id}/road-exposure`);
  expect(artifactResponse.ok()).toBeTruthy();
  const artifact = await artifactResponse.json();
  expect(artifact).toMatchObject({schema_version: "orbitforge.road-exposure.v2", run_id});
  expect(artifact.model.sha256).toMatch(/^[a-f0-9]{64}$/);
  expect(artifact.roads).toHaveLength(11);
  expect(artifact.predictions.features.length).toBeGreaterThan(0);
  expect(artifact.coverage.valid_cells).toBeGreaterThan(0);

  const candidate = page.locator('[data-planet-id="node:train.neural-mlp"]');
  await expect(candidate).toBeAttached();
  await page.getByRole("button", {name: "Replay training to map"}).click();
  await expect(page.getByRole("button", {name: "Pause replay"})).toBeVisible();
  // Follow the actual timestamped events to the March inference frame, then to release.
  const seek = page.getByRole("slider", {name: "Recorded event position"});
  const events = (await (await request.get(`/api/v1/runs/${run_id}/events`)).json()).events as {stage_id: string; type: string}[];
  const start = events.findIndex(event => event.stage_id === "train" && event.type === "running");
  const applied = events.findIndex(event => event.stage_id === "node:verify.march-inference" && event.type === "succeeded");
  expect(applied).toBeGreaterThan(start);
  await page.getByRole("button", {name: "Pause replay"}).click();
  await seek.fill(String(applied - start + 1));
  await expect(page.locator('[data-planet-id="node:verify.march-inference"]')).toBeAttached();
  await seek.press("End");
  await expect(page.locator('[data-planet-id="node:release.trained-road-exposure"]')).toBeAttached();
  const opening = context.waitForEvent("page");
  await handoff.click();
  const map = await opening;
  await expect(map.getByText(run_id, {exact: true})).toBeVisible();
  const metrics = map.getByLabel("Route metrics");
  for (const [source, label] of [["model", "Trained predictions"], ["reference", "Observed reference"]] as const) {
    await map.getByRole("button", {name: label, exact: true}).click();
    const overlay = map.locator(".leaflet-factoryModelPredictions-pane canvas");
    if (source === "model") {
      await expect(overlay).toBeVisible();
      await expect.poll(() => overlay.evaluate((canvas: HTMLCanvasElement) => {
        const pixels = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height).data;
        return pixels.some((value, index) => index % 4 === 3 && value > 0);
      })).toBe(true);
    } else {
      await expect(overlay).toHaveCount(0);
    }
    for (const [policy, name] of [["best_available", "Best"], ["strict_clear", "Strict"]] as const) {
      await map.getByRole("button", {name, exact: true}).click();
      const route = artifact.routes[source][policy];
      const found = route.status === "route_found";
      await expect(metrics).toContainText(found ? "route found" : "no ground route");
      if (found) {
        await expect(metrics).toContainText(`${(route.distance_meters / 1000).toFixed(1)} km`);
        await expect(map.locator("path.current-ground-route").first()).toBeAttached();
      } else {
        await expect(map.locator("path.current-ground-route")).toHaveCount(0);
      }
    }
  }
  expect(errors).toEqual([]);
  console.log(`Verified trained-model map handoff for run ${run_id}: ${JSON.stringify(artifact.routes)}`);
});
