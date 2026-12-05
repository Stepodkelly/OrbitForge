# OrbitForge — Mission Control

A local model factory: define a mission, freeze a dataset, train a baseline and challenger, run verification checks, and inspect a traceable decision bundle. The space-themed interface exposes persisted stages, events, failures, retry attempts, model metrics and artifact downloads.

The dashboard has two main pages. **Factory home** (`/`) shows the six modules and your saved projects. **Project workspace** (`/projects/{id}`) holds a project's configuration, coordinator requests, workflow graphs, run history and outputs. Old `/?run=...` links still open their associated project.

The factory supports two synthetic recipe fixtures and a generic numeric CSV classification path. A downstream app can consume the exported JSON model and manifest; the factory does not depend on an app being built first.

## Run locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node.js 22+.

```bash
uv sync --locked --extra dev --python 3.12
npm --prefix web ci
npm --prefix web run build
uv run python serve.py
```

Open **http://127.0.0.1:8000**. One API process supervises one worker thread. SQLite and artifacts persist under ignored `data/runtime/`. Use one API worker only. For frontend development, keep the Python server running and use `npm --prefix web run dev`; Vite proxies `/api` to port 8000.

No keys are needed. There are no live language-model or satellite-provider calls in this build. See [SETUP_CHECKLIST.md](docs/SETUP_CHECKLIST.md) for optional next integrations.

## Judge journey

1. Open a module card on Factory home to inspect its graph, or choose **Launch sample mission** for a one-click end-to-end run.
2. For your own work, create a project and answer the coordinator's source-direction card. Choose a fixture or Custom CSV. The brief records intent; recipe/feature selections determine computation.
3. Configure the mission, click **Review mission plan**, then **Launch persisted run**.
4. Open Planning, Evidence, Datasets, Training, Testing or Release. Branches show data/work paths and their joins. Live light/rocket cues use recorded state; the executor currently runs stages sequentially.
5. Inspect measured model scores, test cards, evidence cells and downloads in the project's run report. Change the selected run to inspect previous failures or retries. Refresh retains the project/run route.
6. To exercise human input, use **Add checkpoint**, choose Training, and check **Pause the dependent stage until I answer** before launching. Training really waits; choosing Continue and saving the answer resumes it. A checkpoint added after its stage has passed applies to the next run reaching that stage.
7. Use **Configure next run** and choose **Degraded candidate** to exercise a measured failed gate. For generic data, choose Custom CSV and use the downloadable example, with `outcome` as target and `signal`/`temperature` as features.

Stages advance as real computation completes, with no artificial delay. Model degradation is an explicit stress experiment, distinct from a crashed job. Failed jobs retain errors/events; retries create linked new runs.

Required source/dataset requests must be resolved before launch. Required review checkpoints pause at their stage; optional checkpoints record preferences without pausing. Answers are stored in SQLite and cannot be silently changed after resolution. Credentials are not collected by the UI: integration cards report server environment presence only, without returning any secret or claiming a live adapter is active. The coordinator currently uses explicit rules and selectable choices, not an LLM.

## Verify

```bash
uv run pytest -q
npm --prefix web run build
# With the server running:
uv run python scripts/smoke.py
# Browser checks, after building:
cd web
npx playwright install chromium
npx playwright test -c tests/playwright.config.ts
```

Browser tests start an isolated API on port 8001. Screenshots and test artifacts stay under ignored `test-results/`.

## Consume the factory output

Download `model-logistic.json` and the manifest from a completed run. The model exports feature order, required input, training medians, scaler, intercept and coefficients. The independent standard-library scorer reproduces training predictions:

```bash
python3 scripts/score.py path/to/model-logistic.json path/to/features.json
```

`features.json` maps exported feature names to numbers/null. Missing required input returns `unknown`; optional missing values use the saved median. API schemas are at `/docs`.

## What is implemented

- Real baseline/logistic fitting and measured evaluation on matching frozen examples.
- Deterministic group partitioning and explicit feature validity.
- Fixture-time exclusion and downloadable evidence timelines.
- Checksummed artifacts, persisted stages/events, failures and linked retries.
- Generic CSV input, configurable missions, model export and independent scoring.
- Process-restart recovery by replaying interrupted work into a new attempt directory.
- Project persistence, source/dataset decision cards, real checkpoint waiting/resume, immutable answer history and run association.
- Responsive module graphs, branch joins, failed/waiting/retry states, keyboard interaction and reduced motion.

## Current limits

Presets are synthetic engineering data. Uploaded labels are unverified and have no assumed time/event semantics. Grid layouts are illustrative. This build records `insufficient_evidence` for operational promotion; relative engineering gates and metrics still show measured results.

Runtime stages execute sequentially in one worker. Development used three small-model workers with coordinator integration. Live AI/provider calls, adaptive agent investigations, validated environmental forecasting, app generation, authentication and distributed workers are future work.

Progress uses durable polling. Interrupted runs replay from the beginning; stage caching and distributed leases are not implemented. The Dockerfile is a deployment starting point, not evidence of a tested public deployment. Use the default loopback binding for this local demo.

## Plans and collaboration

Read the [architecture](docs/ARCHITECTURE.md), [implementation contract](docs/IMPLEMENTATION_CONTRACT.md), [parallel task board](docs/BUILD_PLAN.md), and [setup checklist](docs/SETUP_CHECKLIST.md).

The current two-page dashboard and project/request interfaces are documented in the [dashboard brief](docs/DASHBOARD_BRIEF.md). Verified delivered behavior and remaining limits are in the [build status](docs/BUILD_STATUS.md).

This repository owns its code, fixtures and tests. Prior projects informed interaction and architectural ideas; their implementations, models and datasets are not dependencies. Teammates can clone the public repository and open pull requests; direct write access requires an owner invitation.
