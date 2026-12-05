# First local factory delivery — 5 December 2026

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
