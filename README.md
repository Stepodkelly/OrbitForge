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

No keys are needed for numerical execution or public benchmark downloads. Optional live AI uses Shisa for cheap parallel planning/design proposals and OpenAI for senior training selection and evidence synthesis. Configure `SHISA_API_KEY` and `OPENAI_API_KEY` in the server environment before starting it. Shisa alone can produce recommendations, but without OpenAI no senior training selection is accepted and the reviewed candidate list stays unchanged. The UI never collects keys. See [SETUP_CHECKLIST.md](docs/SETUP_CHECKLIST.md).

For optional PyTorch training on CPU, Apple MPS or NVIDIA CUDA:

```bash
uv sync --locked --extra dev --extra compute --python 3.12
```

The default neural MLP uses CPU sklearn. PyTorch is opt-in; select its backend and an available device in the mission form. Actual device and completed gradient epochs are reported. An unavailable explicitly requested device fails that candidate visibly rather than claiming GPU execution.

## Judge journey

1. On Factory home, choose **Inspect benchmark testing** when a completed radar benchmark is available. **Replay module** steps through the actual recorded events, with pause and seek controls. The six module lights follow the run as branches split, a repair goes back to training, and the model returns to testing. **Launch sample mission** runs the synthetic engineering example.
2. Create a project and choose **Public flood benchmark** for real evidence. Use 1,200 samples and seed 42 for the documented bounded protocol. The source adapter downloads 12 predetermined radar/hand-label chip pairs across seven disjoint flood events, capped at 64 MiB. Source objects remain in the ignored local cache.
3. Configure the mission, click **Review mission plan**, then **Launch persisted run**.
4. Open Planning, Evidence, Datasets, Training, Testing or Release. Benchmark candidate fits and diagnostic leads execute concurrently within three-thread pools; top-level stages remain ordered. Connected planetary graphs derive overlap and states from persisted node events. The star/nebula backdrop is decorative and has a pause control.
5. Inspect development-selected candidates, identical final evaluation rows, adaptive diagnostic cards, real geographic sample points, probability raster previews, GeoTIFF/GeoJSON downloads and release gates. Change runs to inspect prior failures/retries. Refresh preserves the project/run route.
6. To exercise human input, use **Add checkpoint**, choose Training, and check **Pause the dependent stage until I answer** before launching. Training really waits; choosing Continue and saving the answer resumes it. A checkpoint added after its stage has passed applies to the next run reaching that stage.
7. For the repair demonstration, use **Configure next run**, choose **Public flood benchmark**, enable the live investigation team, and select **Controlled radar dropout · test and repair**. The strict challenge triggers a repair investigation if masking an optional radar feature increases development loss. The Testing workspace records the failure, retrain, retests and decision. For generic data, choose Custom CSV and use the downloadable example, with `outcome` as target and `signal`/`temperature` as features.

Stages advance as real computation completes, with no artificial delay. Model degradation is an explicit stress experiment, distinct from a crashed job. Failed jobs retain errors/events; retries create linked new runs.

Required source/dataset requests must be resolved before launch. Required reviews pause at their stage; optional checkpoints record preferences without pausing. Answers persist and cannot be silently changed after resolution. **Ask AI coordinator** converts a brief into a reviewable registered recipe/model proposal; unsupported requirements become information requests. Local recipe rules are explicitly labelled. AI never generates executable Python, invents metrics or overrides release gates. Optional AI work is capped at six cheap calls and two senior calls per run: three parallel training-design recommendations plus up to three investigation proposals, then one senior shortlist decision and one evidence synthesis. A live planning request is one additional explicit call. Every accepted selection stays within the user's model and epoch budget; the deterministic trainer keeps the baseline and determines the winner from development data.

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

## Amboseli road exposure in Save the Animals

Choose **Train and assess roads** for the end-to-end model demo. The factory fits the benchmark candidates, checks the exported winner, then scores a March 16, 2026 Sentinel-1 acquisition over Amboseli. Select **Replay training to map** in the project to follow the recorded events through release. In the app, switch **Trained predictions** and **Observed reference** while keeping the incident, route mode, and forecast fixed. On the local judge run, the reference yielded a 9,006 m Best route to Sinet Delta, while model-derived road exclusions disconnected the graph. These are retrospective policy results on a demonstration road network.

The trained workflow uses the PyTorch compute extra, the six reference inputs described below, and a checksum-verified local radar clip. The v2 road artifact records the model identity and SHA-256, both sets of road measurements, a georeferenced prediction grid, coverage and routes. The first acquisition requires Copernicus access. Cached inputs support subsequent local runs. [March radar setup and processing](docs/amboseli-march-radar.md)

In the factory home, choose **Launch road assessment**. Each new run assesses 11 roads against the March 9–20, 2026 Sentinel-1 mask. Open **Testing** and choose **Replay module** to see the road ID, input provenance, overlap geometry and route checks join at release. **Open Save the Animals** passes the selected run and project to the local app. Switch from **Best** to **Strict** for Sinet Delta to see how the same released measurements change the route.

For a fresh local setup, point `ORBITFORGE_AMBOSELI_INPUT_DIR` at the Save the Animals checkout's `public/data/amboseli` directory before starting `uv run python serve.py`. OrbitForge also accepts the bundled files in `data/raw/amboseli`. It reads roads, locations, scene metadata, the March mask and manifest, and V2 replay cells. The geometry job works offline. The existing map uses an online Esri imagery basemap.

Run the integrated Save the Animals checkout with `npm ci` and `npm run dev:web -- --port 5174 --strictPort`. With the factory on port 8000 and the app on port 5174, run the browser handoff regression from OrbitForge's `web/` directory:

```bash
ORBITFORGE_AMBOSELI_E2E=1 npm run test:e2e -- tests/amboseli-handoff.spec.ts
```

The consumer requests `GET /api/runs/{run_id}/road-exposure`. The released JSON uses schema `orbitforge.road-exposure.v1` and records the observation window, SHA-256 input checksums, radius and per-road satellite measurements. The app verifies the run and applies the satellite and forecast adjustments once each. An unavailable assessment disables March routing. The map's other observation windows continue to use their local replays.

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
- Optional Shisa planning and parallel training design, OpenAI senior shortlist selection and evidence synthesis; provider status is presence-only and limits are enforced per run.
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

Planning compiles registered capabilities. Automatic retraining addresses measured optional-feature dropout. Temporal diagnostics remain inconclusive when observation and label availability times are unavailable. A local radar run exercised both live providers, including senior training selection and cited synthesis. Provider availability and individual proposal quality may vary between runs.

Progress uses durable polling. Interrupted runs replay from the beginning; stage caching and distributed leases are not implemented. The Dockerfile is a deployment starting point, not evidence of a tested public deployment. Use the default loopback binding for this local demo.

## Plans and collaboration

Read the [architecture](docs/ARCHITECTURE.md), [implementation contract](docs/IMPLEMENTATION_CONTRACT.md), [parallel task board](docs/BUILD_PLAN.md), and [setup checklist](docs/SETUP_CHECKLIST.md).

The current two-page dashboard and project/request interfaces are documented in the [dashboard brief](docs/DASHBOARD_BRIEF.md). Verified delivered behavior and remaining limits are in the [build status](docs/BUILD_STATUS.md).

This repository owns its code, fixtures and tests. Prior projects informed interaction and architectural ideas; their implementations, models and datasets are not dependencies. Teammates can clone the public repository and open pull requests; direct write access requires an owner invitation.
