# Capability upgrade — active build contract

Build a real public flood benchmark path, actual parallel candidate training and adaptive diagnostics, optional live planning/investigation/synthesis, bounded repair, evidence-scoped releases and an active planetary UI. Preserve existing routes/projects/fixtures. Keep verified commits pushed after each coherent milestone.

## Data / geography worker interface

Own new `src/orbitforge/benchmark.py`, `src/orbitforge/geodata.py`, `tests/test_geodata.py` and `docs/DATA_SOURCES.md` only. No shared API/pipeline/dependency edits.

`prepare_flood_benchmark(cache_dir:Path, max_samples:int, seed:int, emit:Callable[[str,str,str],None]) -> dict`

Return `{feature_names:list[str], X:np.ndarray, y:np.ndarray, groups:np.ndarray[str], coords:np.ndarray[N,2] (lat,lon), splits:np.ndarray[str] (train/development/evaluation), row_ids:list[str], source_manifest:dict, scenes:list[dict], limitations:list[str]}`.

Use original Sen1Floods11 v1.1 public GCS source, hand labels only, record URLs/checksums/license/citation/CRS/affine/bounds/acquisition metadata. Choose a small deterministic list (at most 12 paired 512×512 chips, total downloads capped at 64MB) across disjoint events: train ≥2 events, development ≥1 other, evaluation ≥1 other; freeze event assignment before measuring model results. Sample valid pixels across scenes, never select based on model performance. Missing/invalid sensor pixels and unknown labels are distinct. Never silently substitute synthetic data. Preserve source data in ignored cache only.

`export_prediction_rasters(bundle:dict, predict:Callable[[np.ndarray],np.ndarray], output_dir:Path) -> list[dict]`: export evaluation-scene probability GeoTIFFs preserving actual CRS/transform and sensor validity, plus geographic GeoJSON footprints/sample points. Return artifact entries with filename/sha256/size_bytes/media_type. Helper `features_from_bands` must share feature derivation with sampled training rows. Rasterio/pyproj/shapely are available after coordinator dependency install. Tests generate tiny real georeferenced TIFF fixtures offline; perform and report one actual bounded public download run separately. The chosen benchmark source must be documented; operational validity is not asserted.

## ML / testing worker interface

Own new `src/orbitforge/workbench.py`, `src/orbitforge/blindspots.py`, `tests/test_workbench.py` only. Coordinator integrates pipeline.py.

`train_candidates(X,y,splits,feature_names,seed,output_dir,emit, config:dict|None=None)->dict` returns `{models:list[existing model result dict], winner_id:str, predict:callable, predict_development:np.ndarray, models_internal:dict, graph_nodes:list, graph_edges:list, repairs:list, device:dict}`.

Frequency baseline + logistic + random forest + gradient boosting + neural MLP, bounded real concurrent execution (ThreadPoolExecutor, max3), select winner on development only, score all candidates on identical final evaluation indices. Save existing model-frequency.json and model-logistic.json compatibility; include training-only median/scaler for standard-library scorer. Neural candidate uses sklearn MLP by default; optional PyTorch MLP on explicitly chosen available CPU/MPS/CUDA, actual device and gradient epochs recorded. `config` can include model_ids, neural_epochs, device, degraded_candidate. Real task statuses emitted as `emit('node:train.MODEL_ID','running'|'succeeded'|'failed', JSON/text detail)`; no fake sleeps. Include failed attempts and bounded repairs (retry converging model with capped iteration budget or discard failed optional candidate); never change labels/splits/targets to manufacture success.

`investigate(X,y,predict,groups,feature_names,seed,emit,budget=12, proposal_provider=None)->dict`: use development data only. Return `{test_cards:list[existing shape],nodes:list,edges:list,findings:list,repairs:list}`. Three concurrent spatial/temporal/robustness leads, adaptive child checks triggered by measured anomalies, max12 checks/depth4. Deterministic code calculates metrics and counts. Optional provider accepts `(lead,summary)->list[dict]` with allowlisted feature/slice proposals; validate every proposal. No model-generated metric is accepted. IDs/arrays sorted deterministically; timestamps may be event-only to preserve artifact determinism. Temporal checks should be inconclusive without time metadata, never invented. Provide minimum sample checks. No network/LLM calls inside these files.

## UI worker

Own `web/src/SpaceBackdrop.tsx`, `web/src/space-backdrop.css`, and `web/src/FactoryModules.tsx` / `factory-modules.css` only. Create active twinkling stars, bounded shooting stars and nebula motion (decorative, not execution); support reduced motion and a visible pause-motion control. Module detail graph becomes a connected planetary/orbital system, with branch/join edges and state-colored planets. Prefer actual `node:` runtime events when available; existing stage/fixture graphs remain supported and distinguish sequential vs true concurrent events. Optional result `runtime_graph:{nodes:[{id,label,parent,status,detail}],edges:[{source,target}],execution_mode}`; events carry node IDs in stage_id and real start/end types. No shared main/API/config edits. Parent integrates backdrop into main.tsx.

## Coordinator-owned integration

pipeline.py, api.py/store.py/worker.py, dependency locks, natural-language structured planner + OpenAI provider, bounded synthesis, provenance/review policy, UI configuration/map integration, independent tests and final commits. New recipe ID `flood-benchmark`. Default old recipes stay compatible. New node events are persisted separately from the seven top-level stage rows. A benchmark promotion is scoped to an evaluated benchmark partition and required gates; operational promotion still requires independent operational evidence. Uploaded labels gain explicit provenance/reviewer attestation states, never automatic truth.

API models configured via server `OPENAI_API_KEY`, `ORBITFORGE_SMALL_MODEL` and `ORBITFORGE_SYNTHESIS_MODEL`. No keys in chat/log/artifacts; live status honest. Missing keys never produce fake live agent traces. Planning is constrained to executable registered capabilities, and unsupported requests create information needs rather than invented workflows. GPU availability is detected, never promised. "Automatic repair" is bounded and validated; arbitrary failure repair cannot be guaranteed.
