# OrbitForge — Mission Control

A local model factory: define a mission, freeze a dataset, train a baseline and challenger, run verification checks, and inspect a traceable decision bundle. The space-themed interface exposes persisted stages, events, failures, retry attempts, model metrics and artifact downloads.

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

1. Choose a recipe, name the mission and inspect its configuration. The brief records intent; recipe/feature selections determine computation.
2. Click **Review mission plan**, inspect the seven stages, then **Launch persisted run**.
3. Inspect stages, evidence layers and individual rows/cells.
4. Inspect measured baseline/challenger scores and spatial-group, time-eligibility and optional-feature-dropout checks.
5. Download artifacts. Refresh or reopen a run from history to inspect persisted results.
6. Choose **Degraded candidate** for a new run to see the measured improvement gate fail.
7. Choose **Custom CSV**, upload `examples/custom-classifier.csv`, select `outcome` as target and `signal`/`temperature` as features. The same factory processes this separate dataset.

Stages advance as real computation completes, with no artificial delay. Model degradation is an explicit stress experiment, distinct from a crashed job. Failed jobs retain errors/events; retries create linked new runs.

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

## Current limits

Presets are synthetic engineering data. Uploaded labels are unverified and have no assumed time/event semantics. Grid layouts are illustrative. This build records `insufficient_evidence` for operational promotion; relative engineering gates and metrics still show measured results.

Runtime stages execute sequentially in one worker. Development used three small-model workers with coordinator integration. Live AI/provider calls, adaptive agent investigations, validated environmental forecasting, app generation, authentication and distributed workers are future work.

Progress uses durable polling. Interrupted runs replay from the beginning; stage caching and distributed leases are not implemented. The Dockerfile is a deployment starting point, not evidence of a tested public deployment. Use the default loopback binding for this local demo.

## Plans and collaboration

Read the [architecture](docs/ARCHITECTURE.md), [implementation contract](docs/IMPLEMENTATION_CONTRACT.md), [parallel task board](docs/BUILD_PLAN.md), and [setup checklist](docs/SETUP_CHECKLIST.md).

This repository owns its code, fixtures and tests. Prior projects informed interaction and architectural ideas; their implementations, models and datasets are not dependencies. Teammates can clone the public repository and open pull requests; direct write access requires an owner invitation.
