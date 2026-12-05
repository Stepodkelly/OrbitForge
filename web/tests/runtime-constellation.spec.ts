import { test, expect, type Page } from "@playwright/test";
import path from "node:path";

const EVENT_BASE = 900_000;
const injectedNodeEvents: Array<Record<string, unknown>> = [];

function nodeEvent(
  offset: number,
  stage_id: string,
  type: string,
  metadata: Record<string, unknown>,
) {
  return {
    run_id: "runtime-constellation-fixture",
    seq: EVENT_BASE + offset,
    emitted_at: "2026-12-05T01:00:00Z",
    stage_id,
    type,
    message: JSON.stringify({ node_id: stage_id, status: type, ...metadata }),
  };
}

async function installApiShapedRuntimeRecords(page: Page) {
  const finding =
    "node:verify.robustness.d1.dropout.radar_return.from-robustness";
  const repair = "node:repair.sensor-dropout-radar_return";
  const trainingRepair = "node:train.repair-logistic-without-radar_return";
  const retest = "node:retest.1";
  const retestRobustness = "node:retest.1.robustness";
  injectedNodeEvents.splice(
    0,
    injectedNodeEvents.length,
    ...[
      {
        run_id: "runtime-constellation-fixture",
        seq: EVENT_BASE,
        emitted_at: "2026-12-05T01:00:00Z",
        stage_id: "verify",
        type: "running",
        message: "Resume focused verification for replay test",
      },
      nodeEvent(1, finding, "running", {
        parent_id: "node:verify.robustness",
        label: "Radar return dropout finding",
        kind: "diagnostic",
        depth: 1,
        detail: "Measure optional-feature dropout on development rows.",
      }),
      nodeEvent(2, finding, "failed", {
        parent_id: "node:verify.robustness",
        label: "Radar return dropout finding",
        kind: "diagnostic",
        depth: 1,
        detail:
          "Measured development Brier delta 0.18 after dropping radar_return.",
      }),
      nodeEvent(3, repair, "running", {
        parent_id: finding,
        label: "Repair sensor dropout",
        kind: "repair",
        depth: 2,
        detail: "A measured robustness finding triggered a bounded repair.",
      }),
      nodeEvent(4, trainingRepair, "running", {
        parent_id: repair,
        label: "Retrain without radar_return",
        kind: "repair-training",
        depth: 3,
        detail:
          "Mask optional feature in train rows; evaluate the repair on development rows.",
      }),
      nodeEvent(5, trainingRepair, "succeeded", {
        parent_id: repair,
        label: "Retrain without radar_return",
        kind: "repair-training",
        depth: 3,
        detail: JSON.stringify({
          feature_excluded: "radar_return",
          development_brier: 0.19,
          training_rows: 84,
          artifact: "model-repair.json",
        }),
      }),
      nodeEvent(6, repair, "succeeded", {
        parent_id: finding,
        label: "Repair sensor dropout",
        kind: "repair",
        depth: 2,
        detail:
          "Focused dropout retest passed; development Brier stayed within the bounded repair guard.",
      }),
      nodeEvent(7, retest, "running", {
        parent_id: trainingRepair,
        label: "Focused repair retest",
        kind: "retest",
        depth: 4,
        detail: "Recheck the repaired candidate on development rows.",
      }),
      nodeEvent(8, retestRobustness, "running", {
        parent_id: retest,
        label: "Radar return retest",
        kind: "retest",
        depth: 5,
        detail: "Remeasure the focused dropout check.",
      }),
      nodeEvent(9, retestRobustness, "succeeded", {
        parent_id: retest,
        label: "Radar return retest",
        kind: "retest",
        depth: 5,
        detail: "Focused dropout retest passed on development rows.",
      }),
      nodeEvent(10, retest, "succeeded", {
        parent_id: trainingRepair,
        label: "Focused repair retest",
        kind: "retest",
        depth: 4,
        detail: "Retest record completed.",
      }),
    ],
  );
  await page.route("**/api/v1/runs/*/events?after=0", async (route) => {
    const response = await route.fetch();
    const body = (await response.json()) as {
      events: Array<Record<string, unknown>>;
    };
    const real = body.events.filter((event) => Number(event.seq) < EVENT_BASE);
    await route.fulfill({
      response,
      json: { ...body, events: [...real, ...injectedNodeEvents] },
    });
  });
  await page.route("**/api/v1/runs/*/results", async (route) => {
    const response = await route.fetch();
    const result = (await response.json()) as Record<string, unknown>;
    await route.fulfill({
      response,
      json: {
        ...result,
        training_design: {
          status: "recommendations_only",
          selected_model_ids: null,
          applied_model_ids: ["frequency-baseline"],
          rationale:
            "Senior selection was unavailable, so the reviewed candidate plan remains unchanged.",
          provider: "shisa",
          proposals: [
            {
              model_ids: ["logistic-challenger"],
              neural_epochs: 80,
              rationale: "Keep the initial comparison interpretable.",
            },
          ],
          baseline_forced: true,
          evaluation_used_for_design: false,
        },
        repair_loop: {
          status: "accepted",
          finding: {
            lead: "robustness",
            card_id: "robustness-optional-dropout",
            feature: "radar_return",
            delta: 0.18,
            metric: "slice_brier_delta_after_dropout",
          },
          repair: {
            id: "repair-logistic-without-radar_return",
            status: "succeeded",
            feature_excluded: "radar_return",
            development_brier: 0.19,
            training_rows: 84,
          },
          retest: {
            test_cards: [
              {
                id: "retest-robustness",
                name: "Repair retest: Robustness",
                lead: "robustness",
                status: "pass",
                sample_count: 24,
                metric: "slice_brier_delta_after_dropout",
                value: 0.01,
                baseline: 0,
                detail: "Focused dropout retest passed on development rows.",
                reproduction_command: "pytest tests/test_workbench.py",
              },
            ],
            findings: [],
          },
          accepted: true,
          development_brier_guard: {
            selected_candidate_brier: 0.21,
            repair_brier: 0.19,
            maximum_delta: 0.05,
            passed: true,
          },
          decision_reason:
            "Focused dropout retest passed and development Brier stayed within the bounded repair guard.",
          evaluation_used_for_repair_or_acceptance: false,
        },
      },
    });
  });
}

async function createAndLaunch(page: Page) {
  await page.goto("/");
  await page
    .getByLabel("Project name", { exact: true })
    .fill("Constellation event contract");
  await page
    .getByLabel("Project brief", { exact: true })
    .fill("Inspect a persisted runtime graph and replay its event records.");
  await page
    .getByRole("button", { name: "Create project", exact: true })
    .click();
  await expect(page).toHaveURL(/\/projects\//);
  await page.getByRole("radio", { name: /Surface water/ }).check();
  await page
    .getByRole("button", { name: "Save decision", exact: true })
    .click();
  await expect(page.getByLabel("Mission name", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /Review mission plan/ }).click();
  await page.getByRole("button", { name: /Launch persisted run/ }).click();
  await expect(
    page.getByRole("heading", { name: "Model & blind spots" }),
  ).toBeVisible({ timeout: 30_000 });
}

async function seek(page: Page, value: number) {
  await page
    .getByLabel("Recorded event position")
    .evaluate((element, target) => {
      const input = element as HTMLInputElement;
      const setter = Object.getOwnPropertyDescriptor(
        HTMLInputElement.prototype,
        "value",
      )?.set;
      setter?.call(input, String(target));
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }, value);
}

test("module replay seeks and pauses real-shaped lifecycle records across the repair chain", async ({
  page,
}) => {
  await installApiShapedRuntimeRecords(page);
  await createAndLaunch(page);
  const deck = page.locator(".factory-deck");
  await page.getByRole("button", { name: /^Testing,/ }).click();
  const graph = page.getByLabel("Testing branch graph");
  await expect(
    graph.getByRole("button", { name: /Radar return dropout finding: Failed/ }),
  ).toBeVisible();
  await expect(
    graph.getByRole("button", { name: /Repair sensor dropout: Complete/ }),
  ).toBeVisible();
  await expect(
    graph.getByRole("button", {
      name: /Retrain without radar_return: Complete/,
    }),
  ).toBeVisible();
  await expect(
    graph.getByRole("button", { name: /Focused repair retest: Complete/ }),
  ).toBeVisible();
  await expect(
    graph.locator(
      'path[data-source="node:repair.sensor-dropout-radar_return"][data-target="node:train.repair-logistic-without-radar_return"]',
    ),
  ).toHaveCount(1);
  await expect(
    graph.locator(
      'path[data-source="node:train.repair-logistic-without-radar_return"][data-target="node:retest.1"]',
    ),
  ).toHaveCount(1);
  await expect(page.getByText("Repair accepted")).toBeVisible();
  await expect(page.getByText(/Initial measured finding/)).toBeVisible();
  await expect(page.getByText(/Focused retest · later evidence/)).toBeVisible();
  const desktopAudit = await page.evaluate(() => ({
    pageWidth: document.documentElement.scrollWidth,
    viewportWidth: window.innerWidth,
    replayWidth:
      document.querySelector(".module-replay")?.getBoundingClientRect().width ||
      0,
    graphWidth:
      document.querySelector(".fm-orbit-graph")?.getBoundingClientRect()
        .width || 0,
  }));
  expect(desktopAudit.pageWidth).toBeLessThanOrEqual(
    desktopAudit.viewportWidth,
  );
  expect(desktopAudit.replayWidth).toBeLessThanOrEqual(
    desktopAudit.viewportWidth,
  );
  expect(desktopAudit.graphWidth).toBeLessThanOrEqual(
    desktopAudit.viewportWidth,
  );
  await page.screenshot({
    path: path.resolve("../test-results/runtime-constellation-desktop.png"),
    fullPage: true,
  });

  await page.getByRole("button", { name: /^Training,/ }).click();
  await expect(
    page.getByText("Recommendations only; no senior selection was applied."),
  ).toBeVisible();
  await expect(
    page.getByText(/Senior selection was unavailable/),
  ).toBeVisible();

  await page.getByRole("button", { name: /^Testing,/ }).click();
  await page.getByRole("button", { name: "Replay module" }).click();
  await page.getByRole("button", { name: "Pause replay" }).click();
  await expect(
    page.getByRole("button", { name: "Resume replay" }),
  ).toBeVisible();
  const slider = page.getByLabel("Recorded event position");
  const max = Number(await slider.getAttribute("max"));
  await seek(page, max - 9);
  await expect(
    deck.locator(
      '.fm-module[data-module-id="testing"].active-node .fm-current-label',
    ),
  ).toContainText("ACTIVE NODE");
  await expect(
    graph.getByRole("button", {
      name: /Radar return dropout finding: In progress/,
    }),
  ).toBeVisible();
  await seek(page, max - 6);
  await expect(
    deck.locator(
      '.fm-module[data-module-id="training"].active-node .fm-current-label',
    ),
  ).toContainText("ACTIVE NODE");
  await expect(
    graph.getByRole("button", {
      name: /Retrain without radar_return: In progress/,
    }),
  ).toBeVisible();
  await expect(graph.locator(".fm-orbit-edge.active")).not.toHaveCount(0);
  await seek(page, max - 2);
  await expect(
    deck.locator(
      '.fm-module[data-module-id="testing"].active-node .fm-current-label',
    ),
  ).toContainText("ACTIVE NODE");
  await expect(
    graph.getByRole("button", { name: /Radar return retest: In progress/ }),
  ).toBeVisible();

  const beforePause = await slider.inputValue();
  await expect(
    page.getByRole("button", { name: "Resume replay" }),
  ).toBeVisible();
  await page.waitForTimeout(700);
  await expect(slider).toHaveValue(beforePause);

  await page.setViewportSize({ width: 390, height: 844 });
  const layout = await page.evaluate(() => ({
    pageWidth: document.documentElement.scrollWidth,
    viewportWidth: window.innerWidth,
    replay: document.querySelector(".module-replay")?.getBoundingClientRect(),
    graph: document.querySelector(".fm-orbit-graph")?.getBoundingClientRect(),
  }));
  expect(layout.pageWidth).toBeLessThanOrEqual(layout.viewportWidth);
  expect(layout.replay?.width).toBeLessThanOrEqual(layout.viewportWidth);
  expect(layout.graph?.width).toBeLessThanOrEqual(layout.viewportWidth);
  await page.screenshot({
    path: path.resolve("../test-results/runtime-constellation-mobile.png"),
    fullPage: true,
  });
  await graph.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect(
    graph.getByRole("button", { name: /Retrain without radar_return/ }),
  ).toBeVisible();
  await expect(
    graph.getByRole("button", { name: /Radar return retest: In progress/ }),
  ).toBeVisible();
});
