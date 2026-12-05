# OrbitForge — Mission Control

A local model factory: define a mission, freeze a dataset, train candidates, run verification checks, and inspect a traceable decision bundle. The space-themed interface exposes persisted stages, events, failures, retry attempts, model metrics and artifact downloads.

The dashboard has two main pages. **Factory home** (`/`) shows the six modules and your saved projects. **Project workspace** (`/projects/{id}`) holds a project's configuration, coordinator requests, workflow graphs, run history and outputs. Old `/?run=...` links still open their associated project.

The factory supports a real public flood benchmark, two synthetic engineering fixtures and a generic numeric CSV classification path. A downstream app can consume exported JSON models and manifests; the factory does not depend on an app being built first.

## Run locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Node.js 22+.

```bash
uv sync --locked --extra dev --python 3.12
npm --prefix web ci
npm --prefix web run build
uv run python serve.py
```

Open **http://127.0.0.1:8000**. One API process supervises one worker thread. SQLite and artifacts persist under ignored `data/runtime/`. Use one API worker only. For frontend development, keep the Python server running and use `npm --prefix web run dev`; Vite proxies `/api` to port 8000.

No keys are needed for numerical execution or public benchmark downloads. For optional live planning, three parallel investigation models and larger coordinator synthesis, configure `OPENAI_API_KEY` in the **server process environment before starting it**. The UI never collects keys. See [SETUP_CHECKLIST.md](docs/SETUP_CHECKLIST.md).

For optional PyTorch training on CPU, Apple MPS or NVIDIA CUDA:

```bash
uv sync --locked --extra dev --extra compute --python 3.12
```

The default neural MLP uses CPU sklearn. PyTorch is opt-in; select its backend and an available device in the mission form. Actual device and completed gradient epochs are reported. An unavailable explicitly requested device fails that candidate visibly rather than claiming GPU execution.

## Judge journey

1. Open a module card on Factory home to inspect its graph, or choose **Launch sample mission** for a one-click end-to-end run.
2. Create a project and choose **Public flood benchmark** for real evidence. Use 1,200 samples and seed 42 for the documented bounded protocol. The source adapter downloads 12 predetermined radar/hand-label chip pairs across seven disjoint flood events, capped at 64 MiB. Source objects remain in the ignored local cache.
3. Configure the mission, click **Review mission plan**, then **Launch persisted run**.
4. Open Planning, Evidence, Datasets, Training, Testing or Release. Benchmark candidate fits and diagnostic leads execute concurrently within three-thread pools; top-level stages remain ordered. Connected planetary graphs derive overlap and states from persisted node events. The star/nebula backdrop is decorative and has a pause control.
5. Inspect development-selected candidates, identical final evaluation rows, adaptive diagnostic cards, real geographic sample points, probability raster previews, GeoTIFF/GeoJSON downloads and release gates. Change runs to inspect prior failures/retries. Refresh preserves the project/run route.
6. To exercise human input, use **Add checkpoint**, choose Training, and check **Pause the dependent stage until I answer** before launching. Training really waits; choosing Continue and saving the answer resumes it. A checkpoint added after its stage has passed applies to the next run reaching that stage.
7. Use **Configure next run** and choose **Degraded candidate** to exercise a measured failed gate. For generic data, choose Custom CSV and use the downloadable example, with `outcome` as target and `signal`/`temperature` as features.

Stages advance as real computation completes, with no artificial delay. Model degradation is an explicit stress experiment, distinct from a crashed job. Failed jobs retain errors/events; retries create linked new runs.

Required source/dataset requests must be resolved before launch. Required reviews pause at their stage; optional checkpoints record preferences without pausing. Answers persist and cannot be silently changed after resolution. **Ask AI coordinator** converts a brief into a reviewable registered recipe/model proposal; unsupported requirements become information requests. Local recipe rules are explicitly labelled. AI never generates executable Python, invents metrics or overrides release gates. Per-run live investigation is optional and bounded to three small-model proposals plus one larger synthesis with validated evidence-card citations.

## Verify

```bash
uv run pytest -q
npm --prefix web run build
# With the server running:
uv run python scripts/smoke.py
# Real public data; internet required; no key needed:
uv run python scripts/benchmark_smoke.py
# Optional real gradient training on detected device:
uv run python scripts/benchmark_smoke.py --backend torch --device auto --output data/runtime/benchmark-torch
# Browser checks, after building:
cd web
npx playwright install chromium
npx playwright test -c tests/playwright.config.ts
```

Browser tests start an isolated API on port 8001. Screenshots and test artifacts stay under ignored `test-results/`. An additional real-data browser journey can be enabled with `ORBITFORGE_LIVE_BENCHMARK=1 npm --prefix web run test:e2e`; it downloads the bounded benchmark, so normal CI keeps that journey opt-in. Offline tests generate explicitly labelled tiny raster fixtures.

## Consume the factory output

Download the selected model JSON and manifest from a completed run. Numeric JSON exports include training preprocessing and fitted coefficients, forest/boosting trees, or neural weights. The independent standard-library scorer reproduces their predictions without sklearn/PyTorch or executable model objects:

```bash
python3 scripts/score.py path/to/model-logistic.json path/to/features.json
```

`features.json` maps exported feature names to numbers/null. Missing required input returns `unknown`; optional missing values use the saved median. API schemas are at `/docs`.

## What is implemented

- Five bounded concurrent benchmark candidates: frequency, logistic, random forest, gradient boosting and neural MLP; development-only selection, then matching final evaluation rows.
- Public hand-labelled radar ingestion, checksummed source cache, real CRS/grid validation, geographic pixel centers, full sensor-valid probability GeoTIFFs, PNG previews and GeoJSON footprints.
- Three concurrent diagnostic leads, anomaly-triggered bounded child checks and validated optional model-proposed slices; metrics are computed in code.
- Optional structured live brief planning and three-small-model / larger-coordinator investigation, with explicit missing-provider and citation-validation failures.
- Deterministic group partitioning and explicit feature validity.
- Fixture-time exclusion and downloadable evidence timelines.
- Checksummed artifacts, persisted stages/events, failures and linked retries.
- Generic CSV input, configurable missions, model export and independent scoring.
- Process-restart recovery by replaying interrupted work into a new attempt directory.
- Project persistence, source/dataset decision cards, real checkpoint waiting/resume, immutable answer history and run association.
- Responsive module graphs, branch joins, failed/waiting/retry states, keyboard interaction and reduced motion.
- Bounded transient-download retries, cache-corruption recovery, model convergence retry and failed optional candidate isolation. Every attempted recovery retains its evidence.
- Uploaded-label provenance/reviewer attestations bound to the dataset checksum, with independent validation tracked separately.

## Current limits

The two **replay fixtures** remain synthetic; Custom CSV remains a generic binary numeric path with baseline/logistic fitting. Its group batches and missing time semantics do not establish geographic or temporal validity. Reviewer attestations record provenance, not automatic truth.

The real benchmark is radar **water classification**, including permanent water; it does not infer flood cause, road safety or future flood risk. It is a small subset, not a full leaderboard replication. Class/event coverage, baseline improvement and diagnostic gates decide `benchmark_pass` or `benchmark_withheld`. Operational promotion remains separately `insufficient_evidence` until independent operational validation exists. Repeated public evaluation is not a privately sealed benchmark service. Dataset redistribution terms require upstream review; this repository publishes code and source references, not source rasters.

Planning compiles registered capabilities; arbitrary pipeline invention and arbitrary failure repair are outside the implemented boundary. Temporal diagnostics are inconclusive when appropriate time semantics are unavailable. Live API wiring has mock-based contract tests; a funded server key and a successful live run are required to claim live-model validation. No credential has been supplied by the build process.

Progress uses durable polling. Interrupted runs replay from the beginning; stage caching and distributed leases are not implemented. The Dockerfile is a deployment starting point, not evidence of a tested public deployment. Use the default loopback binding for this local demo.

## Plans and collaboration

Read the [architecture](docs/ARCHITECTURE.md), [implementation contract](docs/IMPLEMENTATION_CONTRACT.md), [parallel task board](docs/BUILD_PLAN.md), and [setup checklist](docs/SETUP_CHECKLIST.md).

The current two-page dashboard and project/request interfaces are documented in the [dashboard brief](docs/DASHBOARD_BRIEF.md). Verified delivered behavior and remaining limits are in the [build status](docs/BUILD_STATUS.md).

This repository owns its code, fixtures and tests. Prior projects informed interaction and architectural ideas; their implementations, models and datasets are not dependencies. Teammates can clone the public repository and open pull requests; direct write access requires an owner invitation.
