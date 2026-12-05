# Verified factory capability upgrade — 5 December 2026

## Current delivery

The local factory now has a working real public radar-water benchmark alongside the original fixture/CSV paths. Code was written independently; only original public benchmark **data** is fetched. See the [architecture upgrade](ARCHITECTURE.md#28-implemented-capability-upgrade-and-teammate-map), [source protocol](DATA_SOURCES.md), [README](../README.md) and [setup](SETUP_CHECKLIST.md).

| Requested area | Implemented behavior | Remaining boundary |
|---|---|---|
| Real data / labels | Sen1Floods11 original hand-labelled radar pairs; checksum-recorded sources; uploaded-label provenance/reviewer records | Source labels have dataset limitations; reviewer attestation is not independent validation |
| Geographic processing | Actual CRS/grid/affine validation, true pixel coordinates, full sensor-valid prediction GeoTIFFs, PNG previews, GeoJSON | One registered radar adapter; no arbitrary satellite-provider system or road-safety inference |
| Model breadth | Five concurrent candidates; CPU neural MLP and optional real PyTorch gradient training on available CPU/MPS/CUDA | Binary numerical classification; no CNN segmentation training or remote GPU-job service |
| Natural language | Structured live planning into registered executable recipes/model choices; local rules clearly distinguished; reviewed draft before launch | Arbitrary generated pipelines/code are unsupported and flagged |
| Runtime agents | Server-only Responses adapter, three concurrent small-model proposal calls, larger evidence-cited synthesis, bounded calls/tokens/timeouts | Live-provider wiring is contract-tested; a successful funded-key run is not yet verified |
| Parallel execution | Actual three-worker candidate pool, concurrent diagnostic leads/proposals, durable node-event overlap | Top-level DAG phases and run queue remain supervised sequentially in one process |
| Testing | Measured adaptive parent-constrained slice branches, dropout localization, depth/check/sample bounds and proposal allowlists | Retrospective benchmark has no verified observation/label availability semantics; temporal claims remain inconclusive |
| Recovery | Network retries including partial-byte accounting, checksum-corruption redownload, convergence retry with validation, optional-candidate isolation | No universal arbitrary failure repair; no label/split changes to manufacture success |
| Release | Measured class/event coverage, baseline improvement, diagnostic and independent portable-export gates; `benchmark_pass` / `benchmark_withheld` | Operational promotion still requires independent operational validation |
| UI | Factory/project pages, stateful connected planets, branching/joining paths, failed/waiting/recovered states, twinkling/shooting stars and nebula, pause/reduced motion, geographic evidence and human request cards | Backdrop is decorative; only recorded node/stage events convey execution |

## Measured real-data verification

Protocol v2 selects 12 predetermined chips across seven disjoint events before reading labels or model outcomes. Fresh source fetch: **20,431,070 bytes**, below 64 MiB. Seed 42, 1,200 sampled pixels:

| Partition | Events | Non-water | Water |
|---|---|---:|---:|
| Train | Ghana, India, Somalia | 502 | 98 |
| Development | Spain, Sri-Lanka | 132 | 68 |
| Evaluation | Nigeria, Paraguay | 342 | 58 |

The development-selected logistic model measured evaluation Brier **0.057452**, versus frequency baseline **0.124311**, on the same 400 evaluation pixels. Its measured accuracy was 0.935; this is a small event-held-out benchmark result, not general flood-detection accuracy. All five candidates fit; a separate actual PyTorch run completed **80 epochs on Apple MPS**. JSON-only independent inference reproduced every candidate's reported evaluation Brier within the declared tolerance. Each run exported 25 checksummed artifacts, including four evaluation GeoTIFFs and four previews. A persisted HTTP run recorded **three overlapping training tasks**.

The earlier four-chip prototype had a one-class evaluation sample. It was rejected as insufficient coverage and prompted a versioned, fixed larger source protocol plus explicit coverage gates; no chips are replaced based on performance. The v2 run passed its benchmark policy. Operational promotion remains separately `insufficient_evidence`.

## Verification commands and results

- `uv run pytest -q`: **58 passed** locally, including real-raster fixture checks, source budget/retry recovery, immutable decisions, in-stage checkpoints, queue capacity, concurrent model fitting, truthful terminal-event timing, development-only selection, adaptive branches, required-diagnostic gates and independent candidate inference. Optional PyTorch parity runs when installed; CI may skip that test without the compute extra.
- `npm --prefix web run build`: TypeScript and production build pass.
- Capability-upgrade checkpoint: the full Playwright suite with `ORBITFORGE_LIVE_BENCHMARK=1` passed **11 journeys**, including actual real-data launch, loaded raster previews, GeoTIFF links, recorded concurrency and reload. The later module-workspace refinement adds a layout journey: its current default suite passes **11 journeys**, with the existing network journey opt-in.
- `uv run python scripts/benchmark_smoke.py --backend torch --device auto --output data/runtime/final-benchmark-verification`: real public benchmark completed; Apple MPS, 80 epochs, independent model parity and artifact hash checks passed.
- Screenshots were inspected for home, orbital training and real geographic evidence. Browser inspection confirmed changing star opacity and no page errors; mouse/keyboard pause and reduced-motion behavior are checked.

No server OpenAI key was present during these validations. Provider requests were tested through mocked HTTP contracts, including missing credentials, rejected requests, schema validation and unknown evidence citations. **No successful live AI call is claimed.** Configure the chosen server environment credential and enable per-run live investigation to verify that final external integration.

The deprecation warnings and deliberate capped-neural convergence warning do not fail the suite. A convergence retry is accepted only after actual convergence and finite development probabilities; otherwise the candidate is isolated.

## Historical first delivery

The module-workspace refinement expands all six modal views across nearly the entire viewport, gives the constellation the main area and moves records/findings into a supporting rail. Inline project modules share the layout. Graph coordinates resize together, crowded levels wrap on small screens, and ambient constellation stars/nebula have pause/reduced-motion controls. Browser regression checks cover all six desktop workspaces, planet containment, mobile overflow/selection, motion and Escape. The production build and all 11 default browser journeys pass (network benchmark opt-in skipped); screenshots were inspected on desktop and mobile.

The following notes describe the earlier fixture-only checkpoint and are retained as development history. The current delivery above supersedes its capability limitations.

## Delivered

Mission Control is an implemented React/TypeScript interface served by FastAPI. It can launch a preset synthetic mission or a generic uploaded numeric CSV classification mission, persist its stages/events, train a frequency baseline and logistic challenger, execute three deterministic checks, record an evidence-limited decision, and export ten checksummed artifacts.

The exported model includes preprocessing values and can be scored by a standard-library-only consumer. The build is independent of the prior PlanetFactory/Spirit Rider code, datasets and checkpoints. Three small-model coding workers supplied initial backend, pipeline and frontend work; the coordinator reviewed, completed styling, corrected contracts/edge cases, integrated and verified the result.

## Verified locally

- 20 Python tests passed: contracts/API behavior, actual pipeline integration, persisted state after restart, interrupted-run replay with old artifacts preserved, idempotency, failed-run retry, missingness, group isolation, stable observation timelines, release identity and independent model scoring.
- Five Playwright browser journeys passed: mission launch/evidence/download/reload, generic CSV mission, mobile/invalid-date behavior, real training failure → linked retry → corrected split configuration succeeds, and the homepage's one-click time-filtered sample.
- HTTP smoke passed for both presets, degraded candidate and custom CSV; every exported artifact's downloaded bytes matched the recorded SHA-256.
- An archived clean checkout installed from lockfiles, built the frontend, passed its 19 then-current Python tests and completed the same HTTP smoke in an isolated directory. The added timestamp/example endpoint check brought the final working-tree suite to 20.
- UI screenshots were inspected. Browser progress reflects persisted events, with no theatrical delay or fabricated metrics.

The two Python dependency deprecation warnings do not fail the suite. Browser-test training-error logs are expected from the intentional class-coverage failure fixture.

## Deliberate first-delivery limits

The runtime uses one supervised worker thread and sequential stages, SQLite metadata, polling and restart replay from the beginning. It does not implement distributed leases or stage caching. No live AI/provider calls, adaptive agent tree, scientifically validated environmental model, automatic app generator, authentication or public hosting is claimed.

Preset inputs are synthetic. Uploaded labels are unverified; their row batches are only an engineering split proxy. Operational promotion remains `insufficient_evidence`, independently of whether measured engineering gates pass. The Dockerfile is prepared but was not executed in an available Docker runtime.

## Start

Follow the README, open `http://127.0.0.1:8000`, and select **Launch sample mission**. For a reusable factory demonstration, create a project and choose **Custom CSV**, using the downloadable sample CSV with `outcome` as target.

## Two-page dashboard milestone

The factory home now foregrounds six modules rather than application recipe cards. Projects have dedicated routes, multiple saved runs, inline workflow graphs and a coordinator panel. Opening a home module uses a keyboard-accessible detail drawer; project graphs include branching paths, joins and selectable nodes. Space/rocket/light cues derive from actual state. Failure is red, required waiting is amber, retry history stays visible, and reduced-motion mode disables moving lights.

Coordinator decisions are persisted and immutable after resolution. Required source/dataset configuration blocks launch; required review checkpoints pause the actual worker at their matching stage and resume after a saved answer. Both real and fixture pipeline restart paths are tested. Optional checkpoints do not pause. Server integration cards reveal only credential presence, never key values; the UI does not collect or activate credentials.

The current integrated checks pass **28 Python tests and six browser journeys**, covering two-page navigation, refresh, module graphs, custom CSV input, mobile layout, failures/retries, the one-click sample, and actual required checkpoint waiting/resume. Runtime agents are still rules-based and stages execute sequentially; the branching graph does not claim concurrent agent execution.
