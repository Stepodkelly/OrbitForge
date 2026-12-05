# OrbitForge architecture and build plan

**Status:** final build blueprint · revised 5 December 2026

**Read this first:** sections 20–27 define the judge-facing product and compressed parallel build plan. The implemented real-data upgrade is specified in [CAPABILITY_UPGRADE.md](CAPABILITY_UPGRADE.md), with source protocol in [DATA_SOURCES.md](DATA_SOURCES.md). The [README](../README.md) distinguishes working capabilities from target architecture: one in-process supervisor with bounded parallel candidate/diagnostic pools, durable polling, a real public radar benchmark, optional live constrained agents, portable fitted models and geographic raster outputs. Distributed execution and operational scientific validation remain future work. The root-level draft is historical.

**Audience:** founding engineering team, reviewers, and future contributors
**Initial vertical:** replayable flood-observation decision support

## 1. Executive summary

OrbitForge is a small, reproducible factory for turning heterogeneous observations into a defensible decision product. A factory run accepts a precisely defined decision request; captures the evidence available at the requested time; creates an immutable dataset snapshot; trains or scores model candidates; probes their known blind spots; and records an explicit release decision.

The product is not “an AI that understands a place.” It is a system that can answer, with evidence: **which release made which prediction, from which inputs, at what time, for which geography, and with what known limitations?**

The first deliverable is intentionally narrow:

> For a fixed analysis grid and decision time, rank cells or road-adjacent areas by likelihood of observed surface water and identify locations that need field inspection.

The system must label unavailable or stale evidence as unavailable or stale. It must not silently turn absent data into “dry,” invent a target, or infer road passability from water probability.

## 2. Build principles

1. **Build independently.** Own the repository, contracts, fixtures, data transformations, tests, and artifacts. External datasets and research are inputs with documented licenses and provenance, not hidden dependencies.
2. **Make every output replayable.** A run is determined by a frozen specification, input manifest, code version, configuration, and random seeds.
3. **Respect two clocks.** `observed_at` says when an event happened; `available_at` says when the factory could have known it. Backtests must use only evidence available at their decision time.
4. **Separate evidence types.** Measured, derived, reported, inferred, and missing evidence have different meanings and must remain distinguishable.
5. **Prevent leakage by construction.** Geographically adjacent cells, frames from the same event, and synthetic variants of a parent example stay in one split group.
6. **Release evidence, not just a model.** A release includes a model, a data snapshot, executable verification results, scope, and limitations.
7. **Prefer an explicit unknown.** If coverage, freshness, or target validity is insufficient, return `unknown` or `insufficient_evidence`.
8. **Start monolithic.** A typed Python package, local SQLite metadata database, and filesystem artifact store are enough for the first milestone. Add distributed infrastructure only after the workflow is proven.

## 3. Goals, non-goals, and success conditions

### Goals

- Ingest time- and location-bound observations through adapters.
- Preserve immutable evidence manifests and derived feature versions.
- Construct deterministic, leakage-resistant train/development/evaluation splits.
- Compare simple baselines with candidate models on identical examples.
- Run bounded blind-spot checks and write reproducible test cards.
- Make an auditable promote/retain/insufficient-evidence decision.
- Deliver a space-themed factory front page and interactive mission workspace, backed by stable run and release contracts.

### Non-goals for the first release

- Real-time emergency alerting, dispatch, or life-safety claims.
- A universal geospatial foundation model.
- Road-condition or road-passability prediction without independent road-condition labels.
- Fully automatic geolocation of arbitrary video.
- Physics-valid flood simulation. Synthetic scenarios may stress inputs, not create unvalidated real-world labels.
- Autonomous web discovery as a source of truth. Reports are attributed evidence, not labels unless a review process establishes their eligibility.

### Demonstrable success

A reviewer can clone a clean checkout, execute one documented command against fixture data, and inspect a release bundle that explains:

- the decision specification and issuance time;
- every observation that was eligible for use;
- every unavailable or missing input;
- the exact dataset and split manifest;
- metrics for baseline and challenger on the same sealed examples;
- every gate and blind-spot result; and
- why the incumbent was retained, promoted, or no release was made.

## 4. Context and boundaries

The factory has five boundaries. Keeping them separate prevents a polished UI from concealing weak evidence.

```text
Decision brief
     |
     v
Specification -> evidence intake -> alignment/versioned dataset
                                         |
                                         v
                                train + score candidates
                                         |
                                         v
                             blind-spot verification gates
                                         |
                                         v
                       release registry -> API/map/app consumer
```

### 4.1 Decision brief to `DecisionSpec`

The user-facing request is compiled into a strict, versioned `DecisionSpec`. It declares the target, geometry, issue time, horizon, resolution, allowed evidence classes, quality thresholds, and release policy. Nothing downstream should invent these decisions.

Example:

```yaml
id: flood-observation-v1
target:
  name: surface_water_probability
  kind: binary_probability
  positive_definition: "independently labelled surface water in a grid cell"
geography:
  geometry_ref: fixtures/regions/demo.geojson
  grid_crs: EPSG:6933
  cell_size_m: 100
time:
  issue_time: 2026-12-01T00:00:00Z
  horizon_hours: 24
evidence_policy:
  max_radar_age_hours: 72
  max_field_age_hours: 12
  report_label_policy: reviewed_only
release_policy: flood-v1
```

### 4.2 Evidence intake

Adapters convert provider-specific data into a normalized observation contract. The adapter may download, parse, validate, and stage bytes; it may not alter an immutable original artifact.

Initial adapter set:

| Adapter | Purpose | Initial constraint |
|---|---|---|
| `raster` | Radar-derived or optical raster input | Fixture file first; provider download only after explicit credentials/configuration |
| `terrain` | Static elevation and slope features | Fixed versioned source per run |
| `weather` | Rainfall or weather features | Every value retains valid time and availability time |
| `field` | Human-supplied field measurement or geolocated clip | Coordinate, accuracy, and capture time required |
| `report` | Attributed public report | Claim only until reviewed and label-eligible |

### 4.3 Alignment and data products

The aligner projects observations onto a declared analysis grid, preserves validity independently for each feature, and creates immutable `TileVersion` and `DatasetVersion` records. It never mutates a historic tile to reflect later knowledge.

### 4.4 Learning and evaluation

The model workbench trains a small set of declared candidates and evaluates only the frozen split manifest. The first candidate family should be deliberately modest: a constant/frequency baseline, persistence baseline where valid, and regularized logistic regression over scalar features. A raster neural network is optional only after real, task-specific labels and a baseline gap justify it.

### 4.5 Release and consumption

The release registry is the system of record. The Mission Control UI queries a pinned release and renders its output alongside freshness, coverage, evidence provenance, and limitations. It cannot silently query an unregistered checkpoint or mutable “latest” dataset.

## 5. Domain contracts

All persisted records carry an opaque stable ID, a schema version, creation time, content hash where appropriate, and artifact references. Pydantic models should validate contracts at every boundary; persisted manifests are canonical JSON.

### 5.1 Observation

```python
class Observation(BaseModel):
    id: UUID
    schema_version: Literal["observation/v1"]
    source_id: str                   # adapter/provider identifier
    kind: Literal["radar", "terrain", "rain", "field", "report", "label"]
    observed_at: datetime | None     # when the phenomenon was measured/reported
    available_at: datetime            # when OrbitForge could use it
    footprint: GeoJSONGeometry | None
    spatial_precision_m: float | None
    temporal_precision_s: float | None
    evidence_class: Literal["measured", "derived", "reported", "reviewed_label"]
    quality: QualityAssessment
    original_artifact: ArtifactRef
    derived_artifacts: list[ArtifactRef]
```

Rules:

- `available_at >= observed_at` when both are known.
- Reports preserve event time, publication time, publisher, URL, extraction method, and geographic precision.
- An unlocated clip is persisted as pending-location evidence and does not contribute to a tile.
- A source’s absence is represented by a feature validity record, not an invented value.

### 5.2 Tile and dataset versions

```python
class TileVersion(BaseModel):
    tile_id: str
    version: int
    grid_id: str
    bounds: BBox
    as_of: datetime
    observation_ids: list[UUID]
    features: dict[str, FeatureValue]
    validity: dict[str, Validity]    # present, unavailable, stale, invalid
    feature_schema_id: str
    content_hash: str

class DatasetVersion(BaseModel):
    id: UUID
    decision_spec_id: UUID
    tile_versions: list[ArtifactRef]
    label_manifest: ArtifactRef
    feature_schema_id: str
    eligibility_cutoff: datetime
    split_manifest_id: UUID | None
    content_hash: str
```

Feature values must distinguish `value=0` from `unavailable`. Numeric imputation, if used by a model, happens in the model preprocessing artifact and is accompanied by missingness indicators.

### 5.3 Environments and scenarios

An **environment** is a replayable place/event snapshot as known at a decision time. A **scenario** is a deterministically derived case that inherits the parent environment’s split group.

```python
class Environment(BaseModel):
    id: UUID
    recipe_id: str
    parent_event_id: str
    footprint: GeoJSONGeometry
    issue_time: datetime
    horizon: timedelta
    coverage: CoverageSummary
    source_versions: list[UUID]
    split_group: str

class Scenario(BaseModel):
    id: UUID
    parent_environment_id: UUID
    generator_id: str
    generator_version: str
    seed: int
    perturbations: dict[str, Any]
    input_manifest: ArtifactRef
    target_contract_id: str
    feature_mask: dict[str, Validity]
    content_hash: str
```

Permitted first scenarios are input dropout and timing-delay stress tests that keep an existing independently observed target. A scenario that changes the weather or terrain may not reuse the original flood target unless it has a validated target generator.

### 5.4 Models, tests, and releases

```python
class ModelRun(BaseModel):
    id: UUID
    recipe_id: str
    dataset_id: UUID
    split_manifest_id: UUID
    code_revision: str
    config: ArtifactRef
    model_artifact: ArtifactRef
    predictions: ArtifactRef
    metrics: ArtifactRef

class TestCard(BaseModel):
    id: UUID
    hypothesis: str
    candidate_id: UUID
    dataset_slice: str
    sample_count: int
    metric: str
    comparator: str
    result: Literal["pass", "fail", "inconclusive"]
    effect: float | None
    limitations: list[str]
    evidence_refs: list[ArtifactRef]
    reproduction_command: str

class Release(BaseModel):
    id: UUID
    decision_spec_id: UUID
    dataset_id: UUID
    model_run_id: UUID
    test_bundle_id: UUID
    policy_version: str
    decision: Literal["promote", "retain", "insufficient_evidence"]
    supported_scope: Scope
    limitations: list[str]
    previous_release_id: UUID | None
```

## 6. Storage and provenance design

### 6.1 Local-first implementation

For the first stage, use:

- **Python 3.12 package** for all domain logic and CLI commands;
- **SQLite** for metadata, run states, IDs, input relationships, and release pointers;
- **Filesystem artifact store** (`artifacts/sha256/<prefix>/<hash>/...`) for rasters, normalized tables, manifests, models, and reports;
- **Parquet** for tabular feature/label outputs;
- **GeoParquet/GeoJSON** for small spatial fixtures and vector results; and
- **COG or GeoTIFF** for raster artifacts, selected by the adapter contract.

Artifacts are content-addressed. A manifest stores the SHA-256, MIME type, bytes, producer version, and logical role. Metadata records refer to immutable artifact IDs, never arbitrary paths.

### 6.2 Metadata tables

| Table | Responsibility |
|---|---|
| `observations` | Normalized evidence header and immutable artifact refs |
| `tiles` / `tile_versions` | Spatial key and as-of versions |
| `datasets` | Dataset snapshot headers and content hashes |
| `environments` / `scenarios` | Replay boundaries and derived cases |
| `split_manifests` | Frozen split assignments and grouping rationale |
| `runs` / `stage_attempts` | Orchestrator state, inputs, outputs, retries |
| `model_runs` | Candidate configuration, model and prediction refs |
| `test_cards` / `test_bundles` | Executable findings and release-gate evidence |
| `releases` | Decision record and active-release pointer |

Use migrations from day one (Alembic is suitable). Promotion updates the active release pointer in the same transaction that inserts the immutable `Release` record.

### 6.3 Idempotency and resumability

Every stage gets an idempotency key composed from its stage name, input content hashes, normalized configuration, and code version. If a completed attempt exists with the same key, reuse its outputs. If an attempt fails, record the error and preserve valid prior stage outputs; the next run resumes at the first missing key.

No stage may overwrite an artifact. A corrected adapter produces a new adapter version and new artifact lineage.

## 7. Pipeline and orchestration

The initial orchestrator is a synchronous DAG runner invoked by the CLI. Its state machine is durable in SQLite so a later worker queue can adopt the same contracts.

```text
PLAN -> INGEST -> VALIDATE -> ALIGN -> FREEZE_DATASET -> FREEZE_SPLITS
     -> TRAIN -> SCORE -> VERIFY -> DECIDE -> PUBLISH
```

### 7.1 Stage responsibilities

| Stage | Must do | Must not do |
|---|---|---|
| Plan | Validate `DecisionSpec`, source coverage, target availability | Start training with an unresolvable target |
| Ingest | Acquire/stage source bytes and create observations | Alter original evidence |
| Validate | Enforce schema, time, geometry, checksum, quality rules | Convert unknown to valid |
| Align | Produce versioned features and validity flags | Mix evidence after `as_of` |
| Freeze dataset | Materialize eligible examples and labels | Reassign records after model selection |
| Freeze splits | Group and assign environments before fitting | Split siblings across partitions |
| Train/score | Create named baselines/candidates and predictions | Evaluate on a mutable dataset |
| Verify | Execute predefined and bounded diagnostic tests | Let natural-language synthesis invent metrics |
| Decide | Apply deterministic release policy | Override a failed hard gate |
| Publish | Write release manifest and optional consumer payload | Expose unpinned “latest” artifacts |

### 7.2 Two update paths

**Evidence refresh (minutes):** a new field observation can update affected tiles and score an already released model if required inputs remain supported. The response includes evidence times, coverage, and model release ID.

**Learning refresh (event-driven, with scheduled eligibility check):** a new scene or verified label may create a fresh dataset candidate, frozen splits, model candidates, verification bundle, and a new release decision. A field observation alone does not retrain a model unless it has become a label under the policy.

## 8. Data policy and temporal correctness

### 8.1 As-of eligibility

For a decision issued at `T`, a record is input-eligible only when:

```text
available_at <= T
and quality_status == accepted
and footprint intersects decision geometry
and source-specific freshness policy is satisfied
```

The later arrival of a verified report can evaluate a prediction made at `T`, but cannot be added as an input to the historic replay.

### 8.2 Labels

Labels require a separate eligibility policy. A report is not automatically a label. The flood recipe initially accepts labels only from a documented reviewed source or a fixture dataset with explicit provenance and license. A label has its own observed and available time; model fitting sees only labels eligible at the simulated fit cutoff.

### 8.3 Spatial precision

The system carries spatial precision and footprint size. A regional report may support an event-level finding but cannot label individual 100m cells. Aligners must reject a label whose precision is materially coarser than the target grid unless the recipe explicitly aggregates the target.

## 9. Machine-learning strategy

### 9.1 Candidate ladder

Implement models in this order:

1. **Frequency baseline:** the observed positive prevalence in the training partition.
2. **Persistence baseline:** last valid observed state, only where that feature is genuinely available and policy-permitted.
3. **Regularized logistic regression:** explicitly declared scalar features plus validity indicators.
4. **Optional compact raster model:** only after the scalar baseline has a stable, labeled evaluation set and the expected benefit is established.

Each candidate consumes the same feature schema, training examples, split manifest, and evaluation examples. Store preprocessing transformations in the model artifact so scoring is deterministic.

### 9.2 Metrics

For a binary probability target:

- primary: Brier score on the sealed final-evaluation set;
- supporting: precision-recall AUC, calibration curve, confusion matrix at declared operating thresholds;
- diagnostic: metrics by spatial region, event age, evidence freshness, coverage tier, and missing-source scenario.

Never compare two models evaluated on different examples. Report sample count and confidence interval or bootstrap interval where sample size permits. If a slice lacks the predeclared minimum sample size, mark the result inconclusive rather than passing it.

### 9.3 Splits and leakage prevention

Create split groups before examining model performance. A group contains all neighboring tiles inside a buffered event region, frames from the same observation event, and every generated scenario derived from those observations. Assign whole groups to train, development, or sealed evaluation.

The first release should reserve geographically separated, later events for final evaluation. If only one event is available, the decision must be `insufficient_evidence` for any cross-event operational claim even if a development score is promising.

## 10. Blindspot verification

Verification is executable analysis, not open-ended model commentary. It has three fixed leads and a bounded work budget.

| Lead | Question | Example executable checks |
|---|---|---|
| Spatial | Where does performance degrade? | held-out subregions, edge-of-footprint cells, distance bands |
| Temporal | When does evidence become too old? | freshness buckets, delayed observation replay, late-label exclusion |
| Robustness | What happens with conflicts or missing sources? | sensor dropout, source disagreement, degraded coverage |

### 10.1 Test-card lifecycle

1. A lead selects a predeclared or generated slice from allowed dimensions.
2. Code computes the metric, comparator, sample count, and effect.
3. The result is persisted as a `TestCard` with a reproduction command and evidence refs.
4. A synthesis step may summarize up to five distinct, supported findings, but it cannot alter card results.
5. Hard gate failures remain in the release report whether or not they appear in the synthesis.

### 10.2 Bounded exploration

For the prototype, give each lead one mandatory first test; allow at most twelve total executed checks and maximum depth four. A branch can create at most two child hypotheses after a measured anomaly. The budget ensures results are inspectable and prevents an unbounded agent loop.

### 10.3 Release gates

The release policy is ordinary versioned code. Example hard gates:

- sealed-evaluation Brier score must not regress beyond configured tolerance against incumbent;
- required coverage/freshness slices must pass or be explicitly out of scope;
- no failed data-integrity, leakage, or reproducibility check;
- model and dataset provenance complete;
- every claimed geographic/time scope has adequate independent evidence.

If no incumbent exists and final evaluation is not independent or sufficiently populated, decision is `insufficient_evidence`, not `promote`.

## 11. Consumer contract

The judge-facing factory UI is part of the first product. It renders this pinned release manifest alongside the separate run-control and progress API defined in section 22.

```json
{
  "release_id": "rel_...",
  "decision": "promote",
  "issued_at": "2026-12-01T00:00:00Z",
  "target": "surface_water_probability",
  "supported_scope": {
    "geometry_ref": "...",
    "max_input_age_hours": 72,
    "evidence_classes": ["derived", "reviewed_label"]
  },
  "layers": ["prediction", "coverage", "freshness", "evidence_footprints"],
  "limitations": ["Not a road-passability prediction"],
  "provenance": {"dataset_id": "...", "model_run_id": "...", "test_bundle_id": "..."}
}
```

An API or map must display `unknown`/unavailable cells distinctly. It must expose the pinned `release_id`, issue time, model/data lineage links, and limitations. A UI never transforms water probability into an unqualified passability statement.

## 12. Repository layout

```text
orbitforge/
├── README.md
├── pyproject.toml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DECISIONS.md
│   └── recipes/
├── src/orbitforge/
│   ├── cli.py
│   ├── contracts/       # Pydantic contracts and JSON schemas
│   ├── catalog/         # SQLite repositories and migrations
│   ├── artifacts/       # content-addressed store
│   ├── ingest/          # provider-neutral adapters
│   ├── align/           # grid, time cutoff, feature builders
│   ├── datasets/        # eligibility and split freezing
│   ├── models/          # baselines, training, scoring
│   ├── verify/          # check implementations and test cards
│   ├── release/         # policy and manifest construction
│   └── orchestration/   # DAG runner and stage attempts
├── recipes/             # versioned decision and scenario configs
├── fixtures/            # small, licensed, deterministic demo inputs
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   └── replay/
└── scripts/             # developer-only bootstrap/inspection helpers
```

Keep test fixtures intentionally small and checked in only when licensing permits. Large raw data, credentials, models, and generated artifacts remain out of Git and are referenced by manifest.

## 13. Initial technical stack

| Concern | Choice | Reason |
|---|---|---|
| Language/runtime | Python 3.12 | Mature geospatial and ML ecosystem; simple CLI |
| Validation | Pydantic | Explicit boundary contracts |
| CLI | Typer | Typed discoverable commands |
| Metadata | SQLite + Alembic | Portable, transactional, sufficient for first factory |
| Tables | Polars/PyArrow + Parquet | Deterministic, inspectable artifacts |
| Geospatial | Shapely, PyProj, Rasterio | Standard local processing primitives |
| ML | scikit-learn first | Baselines and reproducibility before complexity |
| Tests | pytest + property tests where useful | Contract and replay verification |
| Quality | Ruff, mypy, pre-commit | Cheap contributor guardrails |
| CI | GitHub Actions | Check formatting, type, unit and replay tests |

Pin dependencies with a lockfile. Capture Python version, OS/architecture, dependency lock hash, and hardware backend in each model run. Do not make GPU availability a correctness prerequisite.

## 14. CLI surface

The first commands should be small, composable, and inspectable:

```bash
orbitforge plan recipes/flood-demo.yml
orbitforge ingest fixtures/observations/radar.json
orbitforge run recipes/flood-demo.yml
orbitforge verify RUN_ID
orbitforge release show RELEASE_ID
orbitforge replay RUN_ID
orbitforge artifact inspect sha256:...
```

`run` may orchestrate all stages, while individual commands make review and fault isolation practical. Commands emit machine-readable JSON with IDs as well as readable summaries.

## 15. Security, safety, and operations

- Keep credentials in environment variables or a local secret manager; never persist them in manifests or Git.
- Allow adapters only configured endpoints and validate download checksums/size/content type.
- Record source license and redistribution terms with every external input.
- Treat public reports as untrusted text; store original attribution and never execute embedded content.
- Reject impossible timestamps, invalid geometry, CRS mismatch, and unsupported units at the boundary.
- Separate developer fixtures from operational data. Fixture success is not an operational safety claim.
- Add structured logs with run/stage/artifact IDs; redact credential-bearing URLs and user-supplied sensitive fields.

## 16. Build sequence and acceptance criteria

### Milestone 0 — repository and contracts

Implement package scaffold, formatting/type/test tooling, SQLite migration, content-addressed artifact writer, and Pydantic schemas.

**Accept:** `pytest`, lint, and type checks pass in a clean checkout; serializing then loading every contract preserves its content hash.

### Milestone 1 — replayable evidence pipeline

Implement fixture-backed raster, field, and report adapters; normalized observations; grid alignment; and a dataset manifest.

**Accept:** running twice with identical inputs creates no duplicate observations; a new field fixture changes only intersecting tile versions; an unlocated fixture is retained but contributes to no tile.

### Milestone 2 — frozen data and baseline

Implement label eligibility, group splits, feature validity, frequency and logistic-regression candidates, and prediction artifacts.

**Accept:** split assignments are reproducible; sibling scenarios cannot enter different partitions; a missing feature is distinguishable from zero; candidate and baseline score identical sealed examples.

### Milestone 3 — verification and release

Implement spatial/temporal/robustness checks, test cards, release policy, and manifest exporter.

**Accept:** a deliberately degraded candidate fails a known gate; every card is replayable; a missing sealed event results in `insufficient_evidence`; active release updates atomically.

### Milestone 4 — update loop

Implement stage idempotency/resume, historical as-of replay, and separate evidence/scoring versus learning refresh paths.

**Accept:** a late report does not alter an earlier replay; a failed training stage resumes without re-ingesting; a verified later label creates a new dataset candidate but leaves the prior release unchanged until gates pass.

### Milestone 5 — downstream boundary

Export release manifests and deliver the Mission Control UI, run-control API, event stream and pinned-release map inspection described in sections 20–22. Build the UI shell in parallel with milestones 1–3 rather than waiting for this milestone.

**Accept:** a judge launches a run from the homepage, follows persisted stage updates, and inspects prediction, coverage, freshness, lineage and limitations. A separate consumer can also read the pinned release manifest.

## 17. Team ownership proposal

| Workstream | First responsibility | Primary outputs |
|---|---|---|
| Platform/contracts | schemas, catalog, artifacts, orchestration | stable IDs, migrations, CLI, run lineage |
| Geospatial/data | adapters, alignment, grid/version logic | evidence intake, feature/tile manifests |
| Modeling/verification | baselines, splits, metrics, gates | model runs, test cards, release policy |
| Product/review | decision specs, fixtures, consumer contract | recipes, scope/limitations, demo narrative |

Every pull request should state which contract changes, fixture changes, and replay/acceptance tests it affects. Any contract change requires a migration strategy and a version bump; avoid “just add an optional field” when it changes semantic meaning.

## 18. Open decisions to resolve before operational data

1. Which licensed source provides the first independently reviewed flood labels?
2. What geography/event set is sufficient for a meaningful sealed evaluation?
3. What minimum sample size and performance tolerance belong in `flood-v1` release policy?
4. Which evidence sources can legally be redistributed as fixtures versus referenced externally?
5. Who has authority to mark report-derived claims as reviewed labels?
6. Which hosting environment provides persistent storage for the first Mission Control website and worker?

Until these are resolved, develop against fixtures and describe results as engineering validation. The first consumer is the interactive factory website specified below.

## 19. Definition of done for the first demo

The demo is complete when a teammate can run the factory from a clean checkout and observe two historical runs whose evidence differs, then inspect why the factory promoted, retained, or withheld a release. The demo must make the following visible:

- evidence footprints and acquisition/availability times;
- source coverage and missingness;
- dataset and split IDs;
- baseline and candidate metrics on the same sealed sample;
- a reproduced blind-spot finding;
- a release decision and its limitations; and
- a stable manifest that a later app can consume.

That proves the architectural idea without overstating what a small data set or prototype can safely claim.

## 20. Final product: OrbitForge Mission Control

### 20.1 Experience and reference

Judges arrive at a functioning factory, choose a mission, launch a bounded run, inspect its evidence and models, and see the measured release decision. The product combines PlanetFactory's useful interaction ideas with an original space-themed identity.

The PlanetFactory reference was inspected locally: `public/index.html`, `public/styles.css`, and its README. Its useful patterns are a slim header, visual recipe catalog, bottom command dock, map workspace, right-side readout, and inspectable sequential/parallel build graph. Reimplement these patterns independently. Do not copy HTML, CSS, JavaScript, images, datasets, or trained models.

**Space is the interface theme. The product remains a geospatial evidence/model factory operating on Earth.** Flood monitoring is the first mission. Avoid inventing orbital manufacturing or changing the scientific target to fit the art direction.

### 20.2 Home page: mission catalog

At 1440 × 900, use a 64px top bar, a short introductory block, a three-card grid, a recent-runs strip, and a command dock. Keep the primary action visible without scrolling at ordinary desktop zoom. Allow the page to scroll at smaller heights rather than clipping content.

```text
┌──────────────────────────────────────────────────────────────────────┐
│ ◉ OrbitForge     Missions    Runs        Fixture replay • Systems    │
├──────────────────────────────────────────────────────────────────────┤
│ MISSION CONTROL                                                      │
│ Build a model. Inspect its blind spots.                               │
│ Turn observations into a traceable decision release.                 │
│                                                                      │
│ ┌─────────────────────┐ ┌──────────────────┐ ┌─────────────────────┐ │
│ │ orbital Earth art   │ │ source paths     │ │ temporal arcs       │ │
│ │ FLOOD OBSERVATION   │ │ SENSOR DROPOUT   │ │ EVIDENCE REPLAY     │ │
│ │ Replay ready       │ │ Stress test      │ │ Replay ready        │ │
│ │ Surface water      │ │ Missing evidence │ │ What was known then?│ │
│ │ Launch sample →    │ │ Inspect →        │ │ Inspect →           │ │
│ └─────────────────────┘ └──────────────────┘ └─────────────────────┘ │
│ Recent runs: run ID · stage · decision · updated time                 │
├──────────────────────────────────────────────────────────────────────┤
│ Define a mission [Estimate surface water in the pilot area…] [Plan →]│
└──────────────────────────────────────────────────────────────────────┘
```

These are three **experiences over one implemented flood recipe**, not claims of three trained verticals. Primary card launches the validated sample configuration. Sensor Dropout selects an optional-input perturbation of that same fixture. Evidence Replay selects two issue times from that same evidence history. If either secondary experience is unfinished, label it planned and provide an explanation; never render a dead launch control.

Mission cards show: objective, geography, target window, evidence mode, readiness, and last measured runtime once measured. Never invent counts, uptime, accuracy, duration, or launch history. The first visit uses one obvious “Launch sample” action; no login or free-form typing is needed for the bounded fixture journey.

The command dock compiles a brief into an editable `DecisionSpec`. Initial supported requests use deterministic form/template parsing. Unsupported geography/targets return clear validation feedback. An optional small language model can suggest fields later, but the judge journey works without a model key. Always show the resulting specification before launching.

### 20.3 Space visual system

| Element | Specification |
|---|---|
| Page background | `#070B16`, with sparse static stars and very faint orbital/grid lines |
| Panel/background contrast | `#111A2B` panels, `#21324B` borders, `#F2F5FC` primary text, `#AAB8CF` secondary text |
| Active state | Cyan `#72E5F2`, used for selected mission, active trajectory, focus ring |
| Supporting accent | Lilac `#B9ACFF`, used for evidence/model branch identity |
| Warning/error/success | Amber `#FFD18A`, coral `#FF929B`, mint `#91E2B4`, always paired with text/icons |
| Typography | System sans for actions/body; system monospace for IDs, coordinates, times, and metrics |
| Art | Original SVG/CSS orbital diagrams and Earth silhouettes; geographic layers stay accurate |
| Surfaces | Fine borders, restrained glow, 12px corner radius, generous spacing |
| Motion | Brief focus/phase transitions; no autoplaying globe or perpetual star motion; honor reduced motion |

Use readable 14–16px body copy and at least 12px metadata. The dense tiny text in the reference should not be replicated. Aim for WCAG AA contrast and visible keyboard focus; verify the actual combinations. Keep atmosphere behind the data, not across chart/map pixels.

### 20.4 Run workspace

Opening a run replaces the catalog with the workspace, retaining header/navigation and a visible run ID.

```text
┌──────────────────────────────────────────────────────────────────────┐
│ OrbitForge / Flood Observation      RUN abc     Running · Align       │
├──────────────────┬───────────────────────────────┬───────────────────┤
│ FACTORY GRAPH    │ GEOGRAPHIC EVIDENCE             │ INSPECTOR         │
│ Spec            │ [Observation][Prediction]       │ Selected cell/node│
│   ↓             │ [Coverage][Freshness]            │                   │
│ Radar ─┐        │                                 │ Inputs / outputs  │
│ Field ─┼→ Align │ Map, analysis grid, footprints   │ Counts / versions │
│ Report ┘        │ Click a cell to inspect evidence│ Measured metrics  │
│   ↓             │                                 │ Source timestamps │
│ Dataset / Split │ No network basemap?              │ Reproduce command │
│   ↓             │ Render local grid + geometry     │ Artifact links    │
│ Baseline │ Model│                                 │                   │
│   ↓             ├─────────────────────────────────┤                   │
│ 3 check branches│ Issued at [time A ────── time B] │                   │
│   ↓ Decision    │                                 │                   │
├──────────────────┴─────────────────────────────────┴───────────────────┤
│ Run events · Compare run · Download manifest · Return to missions      │
└──────────────────────────────────────────────────────────────────────┘
```

Desktop columns: approximately 250px graph, flexible map, 340px inspector. Below 1100px collapse the graph into a drawer; below 760px use Map / Pipeline / Findings tabs with a persistent run status. Do not require horizontal page scrolling.

Clicking a graph node opens its persisted inputs, outputs, attempt status, elapsed time, and artifact IDs. Clicking a map cell shows values, missingness, contributing observations, issue time, prediction status, and model version. Layer toggles change the actual rendered layer. Unknown cells use hatching and a legend. Probability is displayed as probability, not operational clearance.

The release panel shows baseline/candidate Brier scores on identical examples, sample/event counts, three required check results, and the decision (`promote`, `retain`, or `insufficient_evidence`). Missing metrics display “not available.” A rejected candidate is a failed gate result; it does not add an inconsistent fourth release-decision enum.

### 20.5 Five-minute judge journey

1. **0:00–0:30:** choose Flood Observation; read the evidence-mode label and exact target.
2. **0:30–1:00:** inspect the prefilled pilot area, issue time, and required inputs; launch.
3. **1:00–2:00:** see actual persisted stage transitions; select Dataset and inspect source lineage.
4. **2:00–3:00:** switch observation/prediction/coverage layers; click one cell and inspect missingness.
5. **3:00–4:00:** open the Blindspot Tree, choose a measured finding, and inspect its sample count and reproduction command.
6. **4:00–5:00:** run the optional-source dropout comparison or later-time replay; inspect the release decision and download the manifest.

If a run finishes quickly, show its actual completion immediately. Animation must not delay completion or simulate work. A previously completed replay is available as a clearly labeled read-only fallback if a new run fails. Synthetic fixtures display “synthetic engineering fixture”; historical data displays its source and provisional/independent label status.

## 21. Application architecture and runtime concurrency

### 21.1 Concrete implementation boundary

- **Frontend:** React + TypeScript + Vite under `web/`; ordinary client-side SPA. This is a project choice for an existing Python backend and a short build window, not a claim that it is React's default full-stack recommendation.
- **Map:** Leaflet with independently acquired local GeoJSON/grid overlays; external basemap optional. Bundle required styles/assets so missing network does not break evidence inspection.
- **API:** FastAPI under `src/orbitforge/api/`; generates OpenAPI schemas from Pydantic contracts. Serve the built frontend from the same origin.
- **Runner:** one supervised Python worker process polls a SQLite-backed job table and runs the existing domain DAG. CLI and API call the same services.
- **Persistence:** SQLite WAL mode, short transactions, a durable job lease/heartbeat, filesystem artifact store on a persistent volume. One deployment replica for the first demo.
- **Streaming:** Server-Sent Events (SSE) from persisted events; polling fallback. The database remains authoritative after browser refresh.

Keep training out of the HTTP request path and out of API-process-only background tasks. FastAPI's own guidance distinguishes small background tasks from heavier computation; a dedicated local worker provides a recoverable boundary without adding a distributed queue.

```text
Browser ──HTTP──► FastAPI ──transaction──► SQLite jobs + run events
   ▲                                         ▲           │
   └────SSE / polling── persisted events───────┘           │ claim lease
                                                         ▼
                                                supervised worker
                                                         │
                                      pipeline stages → hashed artifacts
```

The initial runner may execute stages sequentially. Later, independent adapters/candidates/checks can run concurrently within bounded pools: up to three intake tasks, two CPU candidates, and three verification leads, **one pool phase at a time**. Workers produce immutable results; one coordinator commits stage transitions. Parallelism must honor CPU/RAM limits. These runtime tasks are different from the coding agents in section 24.

### 21.2 Durable jobs

Add `jobs`, `run_events`, and `run_requests` tables. Claim one queued job with an atomic compare-and-update transaction; include worker ID, lease expiry, and heartbeat. A crashed worker's expired lease is recoverable. Stage idempotency prevents repeating completed work. Retry at most once automatically for transient I/O; schema/scientific-policy failures require a corrected input/configuration.

For the demo, admit one active run and up to three queued runs globally, cap a run at five minutes and limit fixture examples/artifact bytes in configuration. Public launch allows only fixed recipes and bounded preset overrides. API rejects arbitrary filesystem paths, download URLs, shell commands, model names, and unbounded free-form jobs. An operator-only interface handles live providers and broad configuration.

## 22. Run API, event model, and UI state

### 22.1 Required endpoints

| Endpoint | Purpose / response |
|---|---|
| `GET /api/v1/recipes` | Implemented recipe/experience catalog, defaults, allowed overrides and readiness |
| `POST /api/v1/plans` | Validate supported request; return normalized spec, DAG, mode, limits and plan hash; no job starts |
| `POST /api/v1/runs` | Body: plan ID/hash; `Idempotency-Key` header. Atomically enqueue; return `202` with run ID/status URL |
| `GET /api/v1/runs` | Paginated recent run summaries |
| `GET /api/v1/runs/{id}` | Persisted run snapshot, stage attempts, counts and output IDs |
| `GET /api/v1/runs/{id}/events` | SSE ordered by per-run event sequence; reconnect from `Last-Event-ID` |
| `POST /api/v1/runs/{id}/retry` | New queued attempt for a retryable failed stage; preserve previous failure history |
| `GET /api/v1/runs/{id}/layers/{layer}` | Bounded GeoJSON of observation, probability, coverage or freshness for that run |
| `GET /api/v1/runs/{id}/cells/{cell_id}` | Cell evidence and prediction with lineage refs |
| `GET /api/v1/test-cards/{id}` | Check results and reproduction contract |
| `GET /api/v1/releases/{id}` | Pinned release manifest |
| `GET /api/v1/artifacts/{id}` | Allowlisted generated artifact with checksum, size, media type |
| `GET /api/v1/health` | API/worker/storage readiness; no secrets |

Use strict JSON schemas and consistent error objects `{code, message, run_id?, stage_id?, retryable, details}`. `422` means invalid/unsupported input, `409` means a conflicting idempotency key or invalid state transition, `429` means queue/rate limit reached. Repeating a key with the identical body returns the existing run; the same key with a different plan is rejected. The UI shows human-readable errors alongside the run/stage ID.

### 22.2 Runtime records

```typescript
type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
type StageStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'skipped';
type RunSnapshot = {
  schema_version: 'run/v1'; run_id: string; plan_id: string;
  mode: 'synthetic_fixture' | 'historical_replay' | 'live';
  status: RunStatus; updated_at: string; last_event_seq: number;
  stages: StageAttempt[]; completed_stages: number; total_stages: number;
  dataset_id: string | null; model_run_ids: string[];
  test_bundle_id: string | null; release_id: string | null;
  error: ApiError | null;
};
type RunEvent = {
  schema_version: 'run-event/v1'; run_id: string; seq: number;
  emitted_at: string; stage_id: string | null;
  type: 'run.created' | 'stage.started' | 'stage.completed' |
        'stage.failed' | 'artifact.registered' | 'run.finished';
  payload: Record<string, unknown>;
};
```

`StageAttempt` has ID, stage key, attempt number, dependencies, status, timestamps, input/output refs, cache-hit flag and error. Persist state transition plus event in the same database transaction before streaming it. On initial load fetch the snapshot, then consume events after its cursor; deduplicate event sequence numbers. Reconnect or poll every two seconds on stream failure. A terminal `succeeded` run may correctly have an `insufficient_evidence` release: technical completion and scientific promotion are separate facts.

Progress reads “6 of 10 stages complete,” never an invented percentage/ETA. A cache hit says “reused artifact.” Cancelling is cooperative between stages; allow status display now and defer a cancel endpoint until runner cancellation is implemented.

### 22.3 First interface gate

Before workers implement features, commit: Pydantic/OpenAPI definitions, generated TypeScript types, one sample payload per endpoint, a small deterministic fixture, and acceptance-test names. Generate client types from OpenAPI; do not maintain two hand-written schemas. Stub responses are explicitly development-only and removed from the judged path at integration gate 1.

## 23. Implementation inventory and ownership

Add to the repository layout:

```text
web/src/
  app/                  # routes: /, /runs/:id, /releases/:id
  components/           # shell, mission card, command dock, status, inspector
  features/missions/    # catalog and spec preview
  features/runs/        # workspace, graph, event reconnect, run comparison
  features/map/         # local layers, legend, selected cell
  api/                  # generated types, typed fetch client
  styles/               # space tokens, responsive rules, reduced motion
src/orbitforge/api/     # run-control routes and read models
src/orbitforge/worker/  # lease, heartbeat, stage dispatcher
tests/e2e/             # browser journey + failure/reconnect tests
docs/BUILD_PLAN.md      # operator task board for the parallel build
```

Initial frontend components: `MissionCatalog`, `MissionCard`, `MissionSpecPreview`, `CommandDock`, `RunWorkspace`, `StageGraph`, `EvidenceMap`, `CellInspector`, `MetricComparison`, `TestCardDrawer`, `ReleaseSummary`, `EventLog`. Build simple HTML/SVG graph nodes from DAG data; a graph-layout framework is optional only if manual layout becomes a measurable problem.

## 24. Small workers and large-model orchestration

### 24.1 Two distinct systems

**Build-time coding team:** a larger-model coordinator scopes work, owns interfaces, inspects diffs, integrates small-model workers, runs acceptance checks, and fixes cross-module failures. Small coding models perform implementation, tests, styling, documentation, and bounded fixes in parallel.

**Runtime product agents:** three small-model verification leads may propose allowed diagnostic slices; a larger model synthesizes supported findings. Python calculates metrics and release policy determines promotion. Runtime agent calls are optional for the first fixture journey, with fixed checks and templated summaries as a complete fallback.

Do not present coding-agent activity as live scientific reasoning in the product. Show actual runtime calls only when they occurred, with model ID, duration, usage and links to supporting test cards.

### 24.2 Model selection and routing

Use the cheapest available coding model that passes a representative contract-bound task. The current tool environment exposes `gpt-6-luna` for small workers; two read-only reviews for this plan used that role. Use the current larger coordinator or the strongest available model for architecture/integration decisions. Availability in Codex does not imply an identically named model is available through the app's API key, and this plan asserts no price table.

Record chosen model IDs and current rates at build kickoff. If the small model fails the same bounded task twice, the coordinator inspects its patch/test output, narrows the task, then escalates that task once. Avoid sending the entire repository or full transcript to every worker; provide only the task packet, applicable instructions, contracts and relevant files.

With four active agent slots, run **one coordinator plus at most three workers**. The coordinator can run deterministic checks while workers implement independent components. Do not create nested agent trees or let workers recruit more workers. Human teammates may take a lane with the same task contract.

### 24.3 Task packet and handoff

Each assignment states: task ID, objective, owned paths, read-only dependencies, input/output schemas, commands that must pass, sample fixtures, time/token cap, and a definition of done. Output is a patch/commit, files changed, test output, artifact/screenshot evidence where appropriate, and unresolved issues. “Works on my machine” is not an acceptance result.

One writer per path. Coordinator owns shared schemas, migrations, lockfiles, dependency updates, bootstrap scripts and final branch. Workers request contract changes through the coordinator. Use isolated Git worktrees/branches when available; integrate reviewed commits serially. If using a shared checkout, enforce disjoint paths and let only the coordinator stage/commit. Never combine unreviewed whole-tree worker edits.

### 24.4 Compressed build schedule: 12-hour target

This is a target for one pilot recipe and a bounded fixture, not a promise of scientifically validated live flood prediction. The earlier milestone list is the full backlog; this schedule is the first judged delivery.

| Window | Coordinator | Worker A | Worker B | Worker C | Exit gate |
|---|---|---|---|---|---|
| 00:00–00:45 | Freeze contracts, fixture, policies, task boundaries; scaffold CI | Setup/contract feedback | Fixture/data feedback | UI wireframe review | G0: schema round-trip, clean setup |
| 00:45–03:00 | Review diffs, keep one walking path runnable | Platform: registry/artifacts/job persistence | Data: normalization/grid/dataset/splits | UI: home/spec preview/workspace against contract fixtures | G1: launch persists run; UI can reload it |
| 03:00–05:30 | Integrate data to platform; review target/time semantics | API/worker/events/reconnect | Baselines/scoring on frozen data | Map/inspector/status integration | G2: actual dataset/model artifacts reach browser |
| 05:30–07:30 | Run end-to-end, review measured claims and release policy | Release gates/test-card persistence | Three checks/dropout/later-time replay | Findings/release panel/downloads | G3: measured decision, one reproduced finding |
| 07:30–09:30 | Integrate all lanes; resolve critical bugs | Failure/restart/idempotency fixes | Independent tests for leakage/missingness | Browser/accessibility/responsive fixes | G4: clean full journey + failure journey |
| 09:30–12:00 | Freeze features; package deployment and rehearse | Packaging/runbook | Fixture provenance/repro commands | Visual polish/screenshots | G5: teammate clean start and hosted smoke check |

No wave advances on summaries alone. If a dependency is late, unblock another lane against the frozen contract fixture; label fixture mode, then replace it with real integration before G2. Reserve the last quarter for integration and rehearsal. If time is shorter, use the cut order below; do not simply compress every task equally.

### 24.5 Cost and loop controls

- Start with a configurable **200,000 total build-agent token ceiling**, with a proposed 70% workers / 30% coordinator reservation. This is a planning budget, not a change to this chat's token settings. Compute the monetary ceiling from actual selected model rates before execution.
- Dispatch tasks in 20–40 minute chunks with at most two repair attempts per task. Stop expansion at 80% of the agreed monetary ceiling and spend the remainder on integration.
- Run tests, raster transforms and training as code; do not route repetitive numerical work through language models.
- Read only changed/relevant files, cache stable task instructions and contracts where supported, and reuse successful artifacts.
- Runtime per run: at most three initial diagnostic proposals plus one synthesis call, one retry per failed call, twelve checks total, depth four maximum. For first delivery run three deterministic checks; expand only after measured working results.
- Log input/output usage, elapsed time and outcome per agent call. If usage rates or spend cannot be established, disable optional runtime model calls rather than assume a price.

## 25. Priority cuts and fallbacks

| Keep for judged delivery | Defer first if time runs short |
|---|---|
| Original space-themed home + run workspace | 3D globe, custom WebGL, video backgrounds |
| One fully working flood recipe | Additional environmental verticals |
| Local fixture with clear provenance/mode | Live acquisition and provider credentials |
| Baseline, simple challenger if labels support it | Neural model, GPU jobs, large simulation corpus |
| Three deterministic checks and release gates | Adaptive agent tree and open-ended research |
| Real run state, refresh/reconnect, inspect/download | User accounts, cross-team sharing, app generation |
| Optional-input dropout or temporal replay comparison | Free-form arbitrary brief compilation |

Fallback ladder: basemap unavailable → local geometry/grid; provider unavailable → labeled fixture replay; optional model call fails → fixed checks and templated summary; insufficient labels → evidence-only output plus `insufficient_evidence`; current run fails → inspect a labeled previous completed run. Failure never changes a failed gate into a success.

## 26. Final integration and judging acceptance

### Gate G0: contracts before breadth

Clean checkout installs backend/frontend; fixture has a documented origin, explicit target and frozen split groups; types are generated; one endpoint payload validates. A synthetic fixture proves plumbing only.

### Gate G1/G2: persisted vertical slice

A judge launches from the actual homepage. API returns a persisted ID, worker claims the job, real stages write hashed artifacts, and the UI reads them. Refresh midway and after completion: status and evidence survive. Repeating an idempotency key does not create a second run.

### Gate G3: trustworthy model behavior

Baseline and challenger share exact evaluation IDs. A late report cannot enter a prior issue-time dataset. An unavailable feature is distinct from zero. Required-source dropout becomes unknown; optional dropout produces a comparable scenario. All parent siblings stay in one split. Inadequate sealed evidence produces `insufficient_evidence`. A deliberately degraded candidate cannot replace an incumbent.

### Gate G4/G5: independent judge journey

- Home and workspace verified at 1440×900, 1280×720 and 390×844, with keyboard focus and reduced motion.
- Launch, graph selection, map layer switch, cell selection, test-card opening, run comparison, and manifest download all function.
- Stage failure and SSE disconnect are visible and recoverable. Restart worker after training: resume from its saved model artifact.
- No false “live” badge, fabricated progress, unsupported map claims or placeholder metrics remain.
- A teammate uses only README instructions on a clean checkout to run the journey.
- Host one same-origin service plus supervised worker on persistent storage; verify HTTPS, deep-link reload, health, run creation, worker completion and download. If deployment is unavailable, report the local deliverable accurately.

### Final handoff bundle

Canonical architecture; small per-lane task board; locked dependencies; setup/launch commands; source inventory; sample request/response schemas; clean replay command; test output; screenshots of home/workspace/release; and a five-minute script. Record actual measured runtime/cost and remaining scientific/data limits after implementation.

## 27. Technical references and current state

Implementation guidance consulted: [React application setup](https://react.dev/learn/creating-a-react-app), [FastAPI background-task boundary](https://fastapi.tiangolo.com/tutorial/background-tasks/), and [SSE reconnect/event behavior](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events). These support the implementation choices; they do not validate the flood model or source data.

The [README](../README.md) is the source of truth for shipped behavior and local launch commands. The [implementation contract](IMPLEMENTATION_CONTRACT.md) preserves the initial API and its additive real-data upgrade. Architecture text alone does not establish validation; measured checks and source manifests do.

## 28. Implemented capability upgrade and teammate map

### 28.1 Working execution path

The factory has a source-adapter boundary and a shared workbench rather than a hard-coded downstream application. `pipeline.run_pipeline` preserves reproducible fixture/CSV paths and dispatches `flood-benchmark` to `benchmark_pipeline.run_benchmark_pipeline`. The benchmark coordinator composes `benchmark.prepare_flood_benchmark`, `workbench.train_candidates`, `blindspots.investigate` and `geodata.export_prediction_rasters`. Reuse these interfaces for new source adapters; source-specific data preparation must return aligned features, targets, event groups, geographic coordinates, split assignments and provenance. A new adapter needs explicit source/label semantics and offline fixtures before registration in `api.RECIPES` and `MissionSpec`.

```mermaid
flowchart LR
  P[Reviewed registered plan] --> I[Public source adapter]
  I --> A[CRS / grid / validity checks]
  A --> D[Freeze event-disjoint splits]
  D --> B[Frequency baseline]
  D --> L[Logistic]
  D --> F[Random forest]
  D --> G[Gradient boosting]
  D --> N[Neural MLP]
  B & L & F & G & N --> S[Select on development only]
  S --> E[Report shared final evaluation]
  E --> X[Parallel diagnostic leads]
  X --> C[Bounded measured child checks]
  C --> Y[Optional evidence-cited synthesis]
  Y --> R[Deterministic benchmark gates]
  R --> O[Models / rasters / manifest]
```

One supervisor claims one run at a time. Model candidates use a three-thread pool, each forest uses one internal worker, and diagnostic leads/proposal calls use separate bounded pools. Phase pools join before moving forward. Concurrent tasks append `node:` events through transactional SQLite writes; they do not inflate the seven-stage completion counter. The browser counts observed task overlap from persisted starts/ends, displays unresolved nodes as queued, and preserves failure/retry history. It never stretches computation to fill an animation.

### 28.2 Real source and geography

The initial registered real adapter uses original Sen1Floods11 v1.1 public **hand labels** with paired Sentinel-1 VV/VH radar. Protocol v2 selects 12 pairs deterministically from official split tables: three training events with two chips each, two development events with one each, and two evaluation events with two each. Assignments and chip hashes are frozen before reading label distributions or fitting models. No chip is replaced to improve class coverage or a score. Insufficient coverage withholds a release.

Rasterio validates paired grid/CRS/affine compatibility, with a documented tiny affine serialization tolerance. Features are VV dB, VH dB and their difference; sampled pixel centers use the source affine and true coordinate transformation to WGS84. Sensor-invalid pixels and unknown labels remain distinct: unknown labels cannot enter fitting/evaluation, while sensor-valid unlabeled pixels can receive raster inference. Output probability GeoTIFFs preserve source CRS/transform/nodata. PNGs are pixel previews; GeoJSON supplies geographic footprints and sampled points. The UI distinguishes these from the old schematic fixture grid.

The network reader enforces a bounded source budget, records hashes/URLs/acquisition/grid metadata, checks cached bytes, and retries transient failures only within a fixed budget. The source cache is ignored by git. Consult [DATA_SOURCES.md](DATA_SOURCES.md) for licensing/citation cautions. The benchmark is retrospective water classification; its `issue_time` field is recorded context, not a historical label-availability claim. A prospective pipeline needs explicit observation and label availability records.

### 28.3 Models and the app boundary

All candidates fit only training rows, including median preprocessing/scaling. The winner is fixed from development Brier scores before final evaluation is opened. Every successful candidate then reports metrics on the same evaluation indices. The frequency baseline remains eligible to win; a failed optional model is recorded and isolated. PyTorch is optional and uses only a detected or explicitly available CPU/MPS/CUDA device. Neural epochs/device come from actual execution.

Portable JSON stores coefficients, fitted tree arrays or neural weights plus preprocessing. `scoring.py` is an independent standard-library consumer; parity tests compare its predictions with trained estimators. Exported artifacts contain data, not generated source or pickled executable objects. A downstream application supplies named features, consumes a selected model and release manifest, and treats unavailable required evidence as unknown. Building such an application does not change the factory's evidence or promotion policy.

### 28.4 Constrained live agents and human requests

`agents.py` uses Shisa Chat Completions for DeepSeek workers and OpenAI Responses for the senior coordinator. Each adapter reads its own server credential, targets its provider's fixed HTTPS endpoint and validates responses locally. An existing OpenAI-only setup can use an OpenAI worker model. Live brief interpretation proposes registered recipes and model IDs for the operator to review. A required human checkpoint can pause any of the seven stages. The project stores the selected answer and optional explanation.

An enabled benchmark run uses up to eight calls, each capped at 1,200 output tokens. Before fitting, three workers review the allowed candidates in parallel. The senior coordinator can choose a shortlist and epoch budget within the operator's settings. If only Shisa is available, the run records those recommendations and fits the reviewed configuration. Development Brier determines which fitted model advances. During verification, three workers can propose bounded diagnostic slices of development data. Code measures each accepted check. The senior coordinator can summarize the results using validated evidence-card citations. Brief interpretation is a separate user-triggered call.

### 28.5 Promotion, repair and honest limits

Benchmark policy requires published hand-label provenance, no cross-split event leakage, adequate evaluation samples, both-class coverage in development/evaluation, multiple evaluation events, improvement over the training-frequency baseline and no failed measured diagnostic. An inconclusive coverage gate withholds promotion. Temporal limitations remain visible; this recipe makes no forecast claim. `benchmark_pass` means the declared small benchmark policy passed, with scope `public_flood_benchmark_subset_only`.

`operational_decision` remains separately gated. A public radar-water benchmark cannot establish local flood extent truth, road passability, real-time warning skill or broad geographic generalization. Independent reviewed operational evidence is a required new input. Uploaded-label review records source/license/reviewer/method against the dataset checksum; an attestation does not become independent truth.

The runtime can retry transient downloads, replace corrupt cache entries, retry convergence within a cap, and isolate failed optional candidates. For a measured optional-feature dropout, the benchmark can train a feature-excluded challenger and retest on development data. The run saves the original finding, candidate artifact, retest measurements and adoption decision. The optional controlled-dropout setting makes any increase in development Brier after masking an optional channel actionable. Broad operational validation requires independent evidence.

Both dashboards render new diagnostic planets from ordered SQLite events. Child events carry their parent ID. The Testing workspace follows the chain back through a training repair and into its retest. The module recording can advance one persisted transition at a time or seek to a chosen event. Playback runs entirely in the browser and makes no training or provider requests.

### 28.6 Verification and ownership

- Data/source adapter: `benchmark.py`, `geodata.py`, offline `test_geodata.py`, real download smoke and `DATA_SOURCES.md`.
- ML/diagnostics: `workbench.py`, `blindspots.py`, concurrency/selection/proposal/repair tests, exported-model parity tests.
- Orchestration: `benchmark_pipeline.py`, `worker.py`, `store.py`, API tests for persisted nodes, requests, provenance and truthful provider failures.
- Product: FactoryHome/project routes, `FactoryModules` orbital graph, `SpaceBackdrop`, `GeographicEvidence`, coordinator and label-review cards; browser launch/reload/wait/retry/motion journeys.
- Reproduction: locked dependencies, `scripts/benchmark_smoke.py`, optional PyTorch backend and optional real-data browser journey. Current measured results belong in [BUILD_STATUS.md](BUILD_STATUS.md), not in hard-coded interface values.
