# First-build frozen interface

**Version note:** this document preserves the initial fixture contract. The additive public benchmark implementation and current routes below supersede its initial "no network" constraint. See [CAPABILITY_UPGRADE.md](CAPABILITY_UPGRADE.md) and the source protocol in [DATA_SOURCES.md](DATA_SOURCES.md).

## Additive real-data contract

- `MissionSpec.recipe_id` also accepts `flood-benchmark`; advanced fields are `model_ids`, `neural_backend:sklearn|torch`, `neural_epochs:10..200`, `device:auto|cpu|mps|cuda`, `use_ai:boolean`.
- `POST /interpret` and `/projects/{id}/interpret` accept `{brief,live,dataset_available}` and return a reviewable registered pipeline proposal. Project information needs create a required persisted review checkpoint. No arbitrary generated code runs.
- `GET /compute` reports local sklearn/PyTorch/CUDA/MPS availability. `GET /integrations` reports environment presence and model configuration without keys or unverified claims of provider success.
- `POST /datasets/{id}/review` records checksum-bound provenance and reviewer attestation; `GET /datasets/{id}` includes it. Attestation is never independent validation.
- Worker accepts validated `node:` events in addition to the seven stage IDs. Node events append to the durable log without changing stage progress. Events retain retries/errors; UI derives observed overlap from start/end ordering.
- Benchmark results add `runtime_graph`, `device`, `synthesis`, `repairs`, dataset `class_counts` and `source_manifest`. Models add `development_brier`. Artifacts include portable JSON models, source/split/mission manifests, findings/cards, repair history, evidence synthesis, actual probability GeoTIFFs/PNG previews and geographic GeoJSON.
- The benchmark chooses on development data, then reports same-row evaluation for every candidate. Release scope is `public_flood_benchmark_subset_only`, decision `benchmark_pass|benchmark_withheld`, policy `flood-benchmark-v2`; separate `operational_decision` remains `insufficient_evidence` without independent operational evidence. Class/event coverage and diagnostic failures cannot be overridden by a model.
- Live run budget: three independent proposal calls plus one synthesis; each 1,200 max output tokens and 45-second timeout. Missing/refused/invalid providers are explicit. The numerical pipeline can complete without live AI. API plan interpretation is a separate user-triggered call.

This is the implementation contract for the four-hour delivery. Canonical architecture remains the intent; departures must be recorded in README. One coordinator, three workers; disjoint paths, no worker git commits or shared dependency edits.

## Runtime

Python 3.12+, FastAPI + Uvicorn; SQLite registry; filesystem artifacts. Frontend React + TypeScript + Vite under web/. Coordinator owns root configs, dependency files and integration. No live LLM/provider calls in first version.

## HTTP /api/v1

- GET /health -> {status, worker, mode, version}
- GET /recipes -> {recipes:[{id,name,description,target,mode:'synthetic_fixture',feature_names:string[]}]}
- POST /plans body MissionSpec -> {plan_id,spec,stages:[{id,name,dependencies:string[]}],mode,limitations:string[]}
- POST /runs body {plan_id}, Idempotency-Key optional -> 202 RunSnapshot
- GET /runs -> {runs:RunSnapshot[]}
- GET /runs/{id} -> RunSnapshot
- GET /runs/{id}/events?after=0 -> {events:RunEvent[]}; polling every 1 second initially, SSE optional
- GET /runs/{id}/results -> PipelineResult or 409 if unfinished
- GET /runs/{id}/artifacts/{filename} -> allowlisted artifact download, no arbitrary paths
- POST /runs/{id}/retry -> new RunSnapshot reusing same spec, prior attempt remains immutable
- POST /datasets body {name,csv:string} -> {dataset_id,name,row_count,columns:string[],sha256}; max 2MB, max 5000 rows, numeric features, binary target configured during plan; do not print CSV bodies in logs

ApiError shape {detail:{code,message,retryable}}. No public auth for local bounded fixture demo; only loopback by default.

## MissionSpec

{name:string, brief:string, recipe_id:'surface-water'|'canopy-stress'|'custom-csv', seed:number, sample_count:number, issue_time:string, stress:'none'|'sensor_dropout'|'degraded_candidate', dataset_id?:string, target_column?:string, feature_columns?:string[]}

Limits: name 2..80 chars, brief <=1000 chars, seed 0..1000000, sample_count 120..2000 for synthetic. Custom CSV requires existing dataset_id + target_column + at least 1 numeric feature (max 12); exclude target from features. Sample_count does not truncate custom CSV. Sample dataset is engineering synthetic; custom CSV lineage says user supplied, label provenance unverified. Time filter demonstration applies to fixture observations, not an asserted scientific meaning of uploaded rows.

Stages, fixed order: spec (Validate mission), ingest (Collect evidence), align (Align features), dataset (Freeze dataset & splits), train (Train candidates), verify (Test blind spots), release (Decide release).

RunSnapshot = {run_id,plan_id,spec,mode,status:'queued'|'running'|'succeeded'|'failed',created_at,updated_at,stages:[{id,name,status:'queued'|'running'|'succeeded'|'failed'|'skipped',started_at:null|string,finished_at:null|string,detail:string}],completed_stages,total_stages,last_event_seq,error:null|string,result_available:boolean}

RunEvent = {run_id,seq,emitted_at,stage_id,type,message}. No fabricated elapsed time. Persist transitions before returning them. Browser progress comes from these records. Result available only when persisted to result.json.

Implementation additions: custom plan/run mode is `user_dataset`; snapshots include nullable `retry_of`; retry accepts only failed runs. Replay after process restart uses a new attempt directory and executes the pipeline from the beginning. Stage caching, SSE and distributed leases are deferred. Exported models include training median values, and the artifact bundle also includes mission, test-card and release JSON.

## Pipeline boundary (Worker B produces)

`from orbitforge.pipeline import run_pipeline`

`run_pipeline(spec: dict, output_dir: pathlib.Path, emit: Callable[[str,str,str],None]) -> dict`

emit(stage_id, status, detail); statuses running/succeeded/failed. Pipeline owns stage execution, calls emit for all seven stages. Backend wraps exceptions and marks current running stage failed. Backend passes internal `_csv_path` for custom CSV; pipeline never accepts arbitrary client paths. Do not call network. Pipeline writes immutable artifacts within output_dir, uses deterministic numpy/scikit-learn models. No sleeps for theatrical progress.

PipelineResult = {
  dataset:{id,sha256,row_count,feature_names:string[],split_counts:{train,development,evaluation},source_kind,limitations:string[]},
  models:[{id,name,brier:number|null,accuracy:number|null,n_evaluation:number,artifact:string}],
  test_cards:[{id,name,lead:'spatial'|'temporal'|'robustness',status:'pass'|'fail'|'inconclusive',sample_count,metric,value:number|null,baseline:number|null,detail,reproduction_command}],
  release:{id,decision:'promote'|'retain'|'insufficient_evidence',reason,model_id,scope,limitations:string[],gates:[{name,status,detail}]},
  cells:[{id,lat:number,lon:number,split,features:{[name]:number|null},target:number,prediction:number|null,status:'available'|'unknown',evidence:string[]}],
  artifacts:[{filename,sha256,size_bytes,media_type}],
  summary:string
}

Synthetic data never supports operational promote: release decision insufficient_evidence with explicit fixture limitation, even if relative engineering performance improves. Degraded candidate must fail a measurable gate. Models train only train partition; metrics use same evaluation indices. Spatial/event groups split together; hashes cover actual artifact bytes. Source validity separate from zero. CSV rows lacking coordinates get a deterministic display grid labeled schematic, not inferred Earth location. Include plain JSON model coefficients and manifest downloads. Report measured values, no fixed fake accuracy. Store observation timelines and late-evidence exclusion demo in dataset artifact.

## Worker paths

A: src/orbitforge/api.py, store.py, worker.py, tests/test_api.py. No edit pipeline.py or web/.
B: src/orbitforge/pipeline.py, tests/test_pipeline.py. No edit api/store/worker or web/.
C: web/ except package.json/package-lock.json shared coordinator. Frontend uses API above. No backend edits.

Coordinator: package/config/init, tests integration, README, scripts, deps, final review/commit, browser validation. Workers notify coordinator before contract changes.
