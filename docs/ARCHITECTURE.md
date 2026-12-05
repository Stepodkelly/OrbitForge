# OrbitForge architecture and build plan

**Status:** implementation blueprint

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
- Expose a small, stable contract usable by a later map, API, or app.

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

The release registry is the system of record. A later UI queries a pinned release and renders its output alongside freshness, coverage, evidence provenance, and limitations. It cannot silently query an unregistered checkpoint or mutable “latest” dataset.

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

The factory does not need a full product UI to prove its value. It exports a release manifest a consumer can render.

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

Export release manifests and a minimal read-only API or map proof of concept.

**Accept:** a separate consumer renders prediction, coverage, freshness, lineage, and limitation layers using only a pinned manifest.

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
6. What is the first consumer: CLI report, static map, or authenticated API?

Until these are resolved, develop against fixtures and describe results as engineering validation—not operational performance.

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
