import { test, expect, type Page } from "@playwright/test";

const liveBenchmark = process.env.ORBITFORGE_LIVE_BENCHMARK === "1";

async function createProject(page: Page, name: string) {
  await page.goto("/");
  await page.getByLabel("Project name", { exact: true }).fill(name);
  await page
    .getByLabel("Project brief", { exact: true })
    .fill("Explore a supported geospatial evidence recipe.");
  await page
    .getByRole("button", { name: "Create project", exact: true })
    .click();
  await expect(page).toHaveURL(/\/projects\//);
  await page.getByRole("radio", { name: /Surface water/ }).check();
  await page
    .getByRole("button", { name: "Save decision", exact: true })
    .click();
  await expect(page.getByLabel("Recipe", { exact: true })).toBeVisible();
}

test("decorative motion pauses and honors reduced-motion preference", async ({
  page,
}) => {
  await page.goto("/");
  const backdrop = page.locator(".space-backdrop");
  const pause = page.getByRole("button", { name: "Pause decorative motion" });
  await expect(pause).toBeVisible();
  await pause.click();
  await expect(backdrop).toHaveClass(/is-paused/);
  const resume = page.getByRole("button", { name: "Resume decorative motion" });
  await expect(resume).toBeVisible();
  await resume.press("Enter");
  await expect(backdrop).not.toHaveClass(/is-paused/);

  await page.emulateMedia({ reducedMotion: "reduce" });
  const reduced = page.getByRole("button", {
    name: "Motion paused by reduced-motion preference",
  });
  await expect(reduced).toBeDisabled();
  expect(
    await backdrop.evaluate(
      (el) => getComputedStyle(el.querySelector(".space-star")!).animationName,
    ),
  ).toBe("none");
  expect(
    await backdrop
      .locator(".shooting-star")
      .first()
      .evaluate((el) => getComputedStyle(el).display),
  ).toBe("none");
});

test("choosing the public flood benchmark exposes bounded real-data controls", async ({
  page,
}) => {
  await createProject(page, "Benchmark configuration decision");
  await page
    .getByLabel("Recipe", { exact: true })
    .selectOption("flood-benchmark");
  await expect(
    page.getByText("Sen1Floods11 · public radar benchmark", { exact: true }),
  ).toBeVisible();
  const benchmarkConfig = page
    .locator(".csv-config")
    .filter({ hasText: "Sen1Floods11" });
  await expect(benchmarkConfig.locator("select")).toHaveCount(2);
  await expect(benchmarkConfig.locator('input[type="number"]')).toHaveValue(
    "80",
  );
  await expect(
    page.getByLabel(/Enable live small-model investigation team/),
  ).toBeVisible();
  await expect(
    page.getByText(/Server OPENAI_API_KEY required for live AI/),
  ).toBeVisible();
  await expect(page.getByText(/At most 4 calls per run/)).toBeVisible();
  await expect(
    page.getByRole("button", { name: /Review mission plan/ }),
  ).toBeEnabled();
  await page
    .getByRole("checkbox", { name: "Random forest", exact: true })
    .uncheck();
  await page
    .getByRole("checkbox", { name: "Gradient boosting", exact: true })
    .uncheck();
  await page
    .getByRole("checkbox", { name: "Neural MLP", exact: true })
    .uncheck();
  await expect(
    page.getByRole("checkbox", { name: "Frequency baseline", exact: true }),
  ).toBeDisabled();
  const reviewed = page.waitForResponse(
    (r) => r.url().endsWith("/configure") && r.request().method() === "POST",
  );
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  const response = await reviewed;
  expect(response.ok()).toBeTruthy();
  expect(response.request().postDataJSON().model_ids).toEqual([
    "frequency-baseline",
    "logistic-challenger",
  ]);
  await expect(page.getByText("PLAN PREVIEW · NO RUN STARTED")).toBeVisible();
});

test("local recipe rules show a reviewable proposal before applying it", async ({
  page,
}) => {
  await createProject(page, "Local planner review");
  await page
    .getByRole("textbox", { name: /Mission brief/ })
    .fill("Train a flood benchmark from Sen1Floods11 radar observations.");
  await page
    .getByRole("button", { name: "Use local recipe rules", exact: true })
    .click();
  await expect(
    page.getByText(/local registered recipe rules · proposed flood-benchmark/i),
  ).toBeVisible();
  await expect(
    page.getByText(/this is a local rule, not an AI-designed pipeline/i),
  ).toBeVisible();
  await expect(
    page.getByText(/Review the draft below before launch/),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Apply recipe to draft", exact: true })
    .click();
  await expect(page.getByLabel("Recipe", { exact: true })).toHaveValue(
    "flood-benchmark",
  );
  await expect(
    page.getByText("Sen1Floods11 · public radar benchmark", { exact: true }),
  ).toBeVisible();
});

test("unsupported local request creates a persisted required coordinator review", async ({
  page,
}) => {
  await createProject(page, "Unsupported brief review");
  await page
    .getByRole("textbox", { name: /Mission brief/ })
    .fill(
      "Estimate rescue capacity for an alien spacecraft crash in a Martian city.",
    );
  await page
    .getByRole("button", { name: "Use local recipe rules", exact: true })
    .click();
  await expect(
    page.getByText(
      "Intent is ambiguous. Choose a supported recipe before launch.",
      { exact: true },
    ),
  ).toBeVisible();
  await expect(page.locator(".coordinator-card.is-pending")).toContainText(
    "Review coordinator information needs",
  );

  const projectId = new URL(page.url()).pathname.split("/").at(-1)!;
  const response = await page.request.get(`/api/v1/projects/${projectId}`);
  expect(response.ok()).toBeTruthy();
  const project = await response.json();
  const review = project.requests.find(
    (request: { title: string }) =>
      request.title === "Review coordinator information needs",
  );
  expect(review).toMatchObject({
    required: true,
    status: "pending",
    kind: "review",
  });
  expect(review.description).toContain("Intent is ambiguous");
});

test("opt-in public benchmark yields real geographic outputs and survives reload", async ({
  page,
}) => {
  test.skip(
    !liveBenchmark,
    "Set ORBITFORGE_LIVE_BENCHMARK=1 after the public benchmark cache/protocol is ready.",
  );
  test.setTimeout(180_000);
  await createProject(page, "Opt-in Sen1Floods11 benchmark");
  await page
    .getByLabel("Mission name", { exact: true })
    .fill("Sen1Floods11 bounded benchmark");
  await page
    .getByRole("textbox", { name: /Mission brief/ })
    .fill(
      "Evaluate binary water classification on a bounded public radar benchmark with event-disjoint held-out scenes.",
    );
  await page
    .getByLabel("Recipe", { exact: true })
    .selectOption("flood-benchmark");
  await page.getByLabel("Sample count", { exact: false }).fill("1200");
  await page
    .getByLabel(
      "Enable live small-model investigation team + larger coordinator synthesis",
    )
    .uncheck();
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  await expect(page.getByText("PLAN PREVIEW · NO RUN STARTED")).toBeVisible();
  await expect(
    page.getByRole("button", { name: /Launch persisted run/ }),
  ).toBeEnabled();
  await page.getByRole("button", { name: /Launch persisted run/ }).click();

  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 180_000 });
  await expect(
    page.getByText("Real geographic samples + GeoTIFF outputs", {
      exact: true,
    }),
  ).toBeVisible();
  const raster = page
    .getByAltText(/Evaluation water probability raster/)
    .first();
  await expect(raster).toBeVisible({ timeout: 30_000 });
  await expect
    .poll(() =>
      raster.evaluate((img) => (img as HTMLImageElement).naturalWidth > 0),
    )
    .toBeTruthy();
  await expect(
    page.locator(".geo-downloads a[href$='.tif']").first(),
  ).toBeVisible();

  await page.getByRole("button", { name: /^Training,/ }).click();
  const graph = page.getByLabel("Training branch graph");
  await expect(graph.locator(".fm-planet-node")).toHaveCount(7, {
    timeout: 15_000,
  });
  await expect(
    graph.getByRole("button", { name: /frequency baseline: Complete/i }),
  ).toBeVisible();
  await expect(
    graph.getByRole("button", { name: /selection: Complete/i }),
  ).toBeVisible();
  await expect(graph).toContainText("Observed concurrent execution");
  const projectUrl = page.url();
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Sen1Floods11 bounded benchmark" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 30_000 });
  await expect(
    page.getByAltText(/Evaluation water probability raster/).first(),
  ).toBeVisible();
  expect(page.url()).toBe(projectUrl);
});
