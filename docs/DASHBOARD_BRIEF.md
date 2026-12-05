# Active dashboard implementation brief

Two main routes: `/` Factory home with six module cards (planning, evidence, datasets, training, testing, release), and `/projects/{project_id}?run={run_id}` dedicated project workspace. Preserve existing real pipeline, generic CSV support, inspection, downloads and failure/retry behavior. Legacy `/?run=id` links remain supported.

Space/rocket/luminous visual language; execution animation follows persisted state. Graph branches denote data/work paths, not necessarily concurrent execution. Top-level phases are sequential; the real benchmark has bounded parallel candidate and diagnostic pools. Display observed overlap only from independent node events. Support queued/running/completed/failed/waiting/skipped/recovered, text/icons plus color, keyboard access and reduced motion. The [capability upgrade](CAPABILITY_UPGRADE.md) supersedes the historical checkpoint limitations below.

## Module workspace layout

Every factory module opens a nearly full-screen workspace with a dominant constellation graph and a supporting records/findings rail. The project page uses the same expanded layout inline. The graph fills the available width/height, while planet positions and connection paths share the same coordinates. A ResizeObserver wraps crowded levels into readable rows on narrow screens without clipping nodes or introducing page-level horizontal scrolling. Real dependencies and execution evidence remain unchanged.

Ambient stars and nebula animate inside the constellation; a workspace pause control and reduced-motion rules stop decorative movement. Planning/fallback graphs use module-specific workflow labels without claiming candidate concurrency. Close/Escape and focus return remain available. Opening a modal must not scroll the background page.

## Shared project contract

`Project = {project_id,name,brief,spec:Record<string,unknown>|null,status,created_at,updated_at,latest_run_id:string|null,runs:RunSnapshot[],requests:CoordinatorRequest[]}`

`CoordinatorRequest = {id,project_id,title,description,kind:'direction'|'dataset'|'review'|'configuration',required:boolean,stage_id:string,status:'pending'|'resolved',options:[{id,label,description}],answer:{option_id,note}|null,created_at,resolved_at:string|null}`

- `GET /api/v1/projects` -> `{projects:Project[]}`
- `POST /api/v1/projects` `{name,brief}` -> Project, with required source-direction request and no runs yet.
- `GET /api/v1/projects/{id}` -> Project.
- `POST /api/v1/projects/{id}/configure` MissionSpec -> Project. Validate using existing plan logic; save spec; resolve direction/dataset configuration requests only when valid. Must not change existing run specs.
- `POST /api/v1/projects/{id}/requests/{request_id}/answer` `{option_id,note?:string}` -> Project. Source direction options `surface-water`, `canopy-stress`, `custom-csv`, `flood-benchmark`; populate defaults on recipe choice, create required dataset request on custom choice. Dataset `configure-dataset` choice is a UI navigation action; it is resolved by a valid configure request. Dataset option `use-fixture` can choose the water fixture.
- `POST /api/v1/projects/{id}/requests` `{title,description,stage_id,required,kind,options}` -> Project. Bounded operator request creation; allows testing genuine stage waits.
- `GET /api/v1/datasets/{id}` -> `{dataset_id,name,row_count,columns,sha256}`; metadata only.
- `GET /api/v1/integrations` reports server credential presence and bounded AI configuration, never raw credentials. Presence does not establish successful live-provider validation. UI does not collect secrets.

Existing POST /runs body adds optional project_id. Direct runs auto-create a project, retry inherits its project; snapshots include project_id. Existing old runs are backfilled. Required unresolved configuration questions reject launch until valid configuration. Required review/direction checkpoint requests can gate their stage at runtime: worker persists waiting_for_input state, waits for resolution, then resumes with events. Never mutate the frozen running spec from an answer. Restart replays as before; waiting jobs also recover. Optional requests do not block.

## Files / ownership

Coordinator owns main.tsx routing/page integration, shared TS project contract, acceptance tests, docs and final review. Backend worker owns api.py/store.py/worker.py and backend project tests. Graph worker owns FactoryModules.tsx and factory-modules.css. Request UI worker owns CoordinatorPanel.tsx and coordinator-panel.css. No worker edits shared files or dependency locks; no commits.

CoordinatorPanel props: `{project:Project,onUpdated:(project:Project)=>void,onConfigure:()=>void}`. It calls the APIs above itself. Graph exports `ModuleDeck` props `{run:RunLike|null,onSelect:(moduleId:string)=>void,selected?:string}` and `ModuleDetail` props `{moduleId:string,run:RunLike|null,result:ResultLike|null,events:EventLike[],onClose?:()=>void}`. Its structural types should match current main.tsx types; no shared types need importing. Module identifiers planning/evidence/datasets/training/testing/release. Main imports both components.

## Backend checkpoint

Project persistence, atomic run linkage/backfill, source decisions, validated configuration, immutable resolved answers, required stage waits/resume/restart recovery, and secret-presence-only integration status are implemented. The backend milestone passes 26 Python tests. The page/graph/decision UI is a separate integration milestone; this checkpoint alone does not claim the new dashboard is shipped.

## UI integration checkpoint

Both routes, module-card home, inline/modal branch-and-join graphs, project run selection, coordinator cards, dataset configuration, required checkpoint creation, live waiting/resume, failure/retry history, server-only credential-presence cards and reduced-motion/responsive layouts are implemented. The integrated milestone passes 28 Python tests and six browser journeys. The extra backend tests prevent an unrelated configuration decision being bypassed by saving a mission, and prevent graceful shutdown of a real paused pipeline from being recorded as a scientific failure. Current runtime remains sequential, and graph branches are labeled accordingly. Live agents and credential entry/provider activation remain deferred.
