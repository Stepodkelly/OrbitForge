# OrbitForge parallel implementation task board

Use with the canonical [architecture](ARCHITECTURE.md), especially sections 20–27. This is the execution order for the first judged build. Checkboxes indicate planned work, not completion.

## Operating rules

One larger-model coordinator and at most three small-model workers run concurrently. Assign each task a named worker, paths, contract version, time/token budget and acceptance command before starting. Human teammates can take any lane. Do not start implementation tasks before G0 freezes the shared contracts.

Workers return a focused commit or patch, test output and known gaps. The coordinator reviews and integrates commits serially, runs the combined checks, and owns shared schemas, migrations, lockfiles and dependency choices. When a task fails twice, stop its loop and have the coordinator inspect the concrete failure.

## G0 — coordinator bootstrap, target 45 minutes

- [ ] Commit original package/frontend scaffolds and clean setup commands.
- [ ] Choose one pilot geography, projected grid, fixture source and target definition.
- [ ] Declare fixture mode, label eligibility and split groups; document licenses.
- [ ] Commit canonical Pydantic/OpenAPI contracts and generate TypeScript API types.
- [ ] Freeze `RunSnapshot`, `StageAttempt`, `RunEvent`, `ArtifactRef`, dataset/model/test/release contracts and sample payloads.
- [ ] Define hard release gates and sample/event minimums as versioned policy.
- [ ] Add CI and the first contract round-trip check.
- [ ] Assign disjoint lane paths and publish the first task packets.

**Acceptance:** a teammate can install from a clean checkout; shared payloads validate and frontend types generate. Credentials are unnecessary for the fixture path.

## Wave 1 — three parallel lanes, target 2 hours 15 minutes

### Worker A: platform foundation

Own `src/orbitforge/catalog/` and `src/orbitforge/artifacts/`; submit migration requests to the coordinator. Implement atomic hashed artifact writes, registry repositories, run requests/jobs/events and persisted stage attempts.

**Inputs:** frozen contracts and artifact-root configuration.

**Outputs:** repositories, artifact writer and a small persisted run fixture.

**Acceptance:** duplicate content is reused; missing/tampered artifact fails validation; a fresh process reads the same run and stage records.

### Worker B: evidence and dataset

Own `ingest/`, `align/`, `datasets/` and fixture builders within the agreed paths. Build deterministic normalization, as-of filtering, grid alignment, per-feature validity, label eligibility and parent-group splits.

**Inputs:** original fixture, spec and observation/artifact contracts.

**Outputs:** dataset/split manifests with lineage and feature dictionaries.

**Acceptance:** late observations excluded; unknown differs from zero; scenarios inherit parent splits; repeated inputs reproduce semantic dataset hashes.

### Worker C: mission UI

Own `web/src/` except generated API types. Build the space tokens, home/catalog, spec preview, run workspace and graph/inspector shell against explicitly marked development payloads.

**Inputs:** API types and sample payloads.

**Outputs:** navigable responsive UI with no copied PlanetFactory implementation/assets.

**Acceptance:** launch entry visible; keyboard selection works; run nodes open details; unsupported mission states explain readiness; layouts fit desktop/mobile without clipped controls.

**Coordinator:** wire the minimal launch/persist/read path using these interfaces. G1 requires actual persisted API state before proceeding.

## Wave 2 — actual run to browser, target 2 hours 30 minutes

- [ ] Worker A: FastAPI plan/run routes, worker job claim/lease/heartbeat, durable events, SSE and snapshot polling.
- [ ] Worker B: frequency/persistence baseline, valid logistic challenger, scoring on identical frozen examples and model artifacts.
- [ ] Worker C: geographic layers, map selection, evidence inspector and live API integration.
- [ ] Coordinator: connect stages; generate types after reviewed contract changes; remove development mocks from the judged path.

**G2:** launch from home → durable worker execution → actual dataset/model IDs → evidence and predictions inspectable in browser. Refresh restores the run; repeating a request key yields the same run.

## Wave 3 — verification and decision, target 2 hours

- [ ] Worker A: deterministic release policy evaluation, transactional release pointer and artifact download.
- [ ] Worker B: spatial, temporal and robustness checks; test cards; optional-source dropout and later-time replay.
- [ ] Worker C: metric comparison, findings drawer, release summary, run comparison and downloads.
- [ ] Coordinator: inspect scientific semantics, identical evaluation IDs and all release gates. Review claims against actual artifacts.

**G3:** measured baseline/candidate comparison, three reproducible checks and a justified decision. No sealed independent evidence means `insufficient_evidence`, even when execution succeeds.

## Wave 4 — integration and hardening, target 2 hours

- [ ] Worker A: restart/expired lease/idempotency/retry failure paths.
- [ ] Worker B: independent leakage, required-source dropout, missingness and degraded-candidate tests.
- [ ] Worker C: full browser journey, event reconnect, responsive/accessibility fixes and screenshots.
- [ ] Coordinator: run clean-checkout integration checks and fix cross-lane errors. Freeze feature scope.

**G4:** full judge journey and failure journey pass; a crashed worker resumes from valid saved outputs; UI reconnects from persisted events.

## Wave 5 — delivery buffer, target 2 hours 30 minutes

- [ ] Package same-origin frontend/API and supervised worker with persistent artifact/registry storage.
- [ ] Write actual install/run/replay commands and fixture-source inventory in README.
- [ ] Record actual measured latency, model usage/cost and known limitations.
- [ ] Rehearse the five-minute judge script from architecture section 20.5.
- [ ] Have a teammate launch from a clean checkout without unstated local dependencies.
- [ ] Verify hosted HTTPS, health, deep-link refresh, run completion and manifest download if hosting is available.

**G5:** reproducible local handoff plus verified hosting status. Do not call a local-only deliverable deployed.

## Worker task packet template

```text
Task ID / owner:
Objective:
Contract version:
Owned paths:
Read-only dependencies:
Inputs + fixture IDs:
Expected outputs:
Acceptance commands:
Time/token cap:
Allowed retries: 2
Out of scope:
Handoff: patch/commit + commands/output + known gaps
```

## Coordinator checkpoints

At every gate inspect contract/schema changes, changed paths, concrete test output, artifact lineage and the actual browser behavior. Run deterministic checks directly. Give workers focused failing output rather than re-prompting with the entire project. Escalate only the ambiguous or repeatedly failing task to a stronger model.

Use the architecture's proposed build-token allocation as a starting estimate; calculate the monetary ceiling using actual model rates before execution. At 80% of that ceiling, finish integration and defer optional scope.

## Cut order

Defer 3D art, extra recipes, live acquisition, GPU training, adaptive LLM investigations, general brief generation and accounts before cutting any of: working launch, persistent state, evidence inspection, honest metrics, deterministic checks, valid release decision, or manifest download.
