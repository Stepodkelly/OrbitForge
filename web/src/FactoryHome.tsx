import { useState } from "react";
import {
  projectWorkflow,
  type Project,
  type RunRecord,
} from "./project-contract";
import {
  ModuleDeck,
  ModuleDetail,
  type ResultLike,
  type EventLike,
} from "./FactoryModules";
import "./dashboard.css";
import { useModuleReplay } from "./ModuleReplay";
import ModuleNavigation from "./ModuleNavigation";

type Props = {
  projects: Project[];
  preview: Project | null;
  snapshot: RunRecord | null;
  result: ResultLike | null;
  events: EventLike[];
  onPreview: (id: string) => void;
  onOpen: (project: Project) => void;
  onCreate: (name: string, brief: string) => Promise<void>;
  onSample: () => void;
  onAssessRoads: (trained: boolean) => void;
  busy: boolean;
  online: boolean;
  runCount: number;
};

export function FactoryHome({
  projects,
  preview,
  snapshot,
  result,
  events,
  onPreview,
  onOpen,
  onCreate,
  onSample,
  onAssessRoads,
  busy,
  online,
  runCount,
}: Props) {
  const [moduleId, setModuleId] = useState<string | null>(null);
  const [name, setName] = useState("My next project");
  const [brief, setBrief] = useState("");
  const latestRun =
    preview?.runs.find((r) => r.run_id === preview.latest_run_id) ||
    preview?.runs[0] ||
    null;
  const run = projectWorkflow(preview, snapshot || latestRun);
  const playback = useModuleReplay(moduleId, run, events);
  const builtProjects = projects.filter((p) =>
    p.runs.some((r) => r.result_available),
  );
  const benchmark = builtProjects.find((p) =>
    p.runs.some(
      (r) =>
        r.run_id === p.latest_run_id &&
        r.spec?.recipe_id === "flood-benchmark" &&
        r.result_available,
    ),
  );
  const progress = run ? run.completed_stages / run.total_stages : 0;
  return (
    <main className="factory-home">
      <section className="factory-hero">
        <div className="factory-hero-copy">
          <span className="eyebrow">
            <i className="eyebrow-dot" />
            THE FACTORY / MISSION CONTROL
          </span>
          <h1>
            Ideas in.
            <br />
            <em>Possibilities out.</em>
          </h1>
          <p>
            One place to plan, gather evidence, train models and discover what
            holds up. Follow every step of your project's journey.
          </p>
          <div className="hero-actions">
            <a className="button primary" href="#new-project">
              New project <span>↗</span>
            </a>
            {benchmark && (
              <button
                className="button secondary"
                onClick={() => {
                  onPreview(benchmark.project_id);
                  setModuleId("testing");
                }}
              >
                Inspect benchmark testing ↗
              </button>
            )}
            <button
              className="button secondary"
              disabled={busy || !online}
              onClick={onSample}
            >
              Launch sample mission · synthetic
            </button>
          </div>
          <div className="factory-trust">
            <span>◉ Traceable work</span>
            <span>◇ Measured tests</span>
            <span>↗ Reusable outputs</span>
          </div>
        </div>
        <div
          className={`launch-illustration ${run?.status === "running" ? "is-running" : ""}`}
          aria-hidden="true"
        >
          <svg viewBox="0 0 500 370">
            <defs>
              <radialGradient id="nebula">
                <stop stopColor="#67cfc3" stopOpacity=".18" />
                <stop offset="1" stopColor="#080c17" stopOpacity="0" />
              </radialGradient>
              <linearGradient id="trajectory">
                <stop stopColor="#80e9db" stopOpacity=".02" />
                <stop offset="1" stopColor="#80e9db" />
              </linearGradient>
            </defs>
            <ellipse cx="260" cy="220" rx="210" ry="150" fill="url(#nebula)" />
            <g fill="none" stroke="#92a4cf" strokeOpacity=".15">
              <ellipse
                cx="280"
                cy="190"
                rx="200"
                ry="90"
                transform="rotate(-30 280 190)"
              />
              <ellipse
                cx="280"
                cy="190"
                rx="160"
                ry="130"
                transform="rotate(40 280 190)"
                strokeDasharray="3 8"
              />
              <circle cx="280" cy="190" r="145" />
            </g>
            <path
              d="M60 320 C100 330 170 245 235 205 S350 150 425 45"
              fill="none"
              stroke="url(#trajectory)"
              strokeWidth="2"
            />
            <path
              d="M60 320 C100 330 170 245 235 205 S350 150 425 45"
              fill="none"
              stroke="#80e9db"
              opacity=".12"
              strokeWidth="16"
            />
            <g
              className="hero-rocket"
              transform={`translate(${180 + progress * 190} ${245 - progress * 150}) rotate(38)`}
            >
              <path
                d="M0 -43 C18 -32 20 -7 13 20 L-13 20 C-20 -7 -18 -32 0 -43"
                fill="#d9e8ed"
                stroke="#80e9db"
              />
              <circle cy="-9" r="7" fill="#153747" stroke="#80e9db" />
              <path
                d="M-14 0 L-25 22 L-12 17 M14 0 L25 22 L12 17"
                fill="#a497d2"
              />
              <path
                className="rocket-flame"
                d="M-8 22 Q0 60 8 22"
                fill="#80e9db"
                opacity={run?.status === "running" ? ".9" : ".35"}
              />
            </g>
            <g fill="#a7c7df">
              <circle cx="79" cy="65" r="1.5" />
              <circle cx="426" cy="270" r="1" />
              <circle cx="328" cy="39" r="1" />
              <circle cx="150" cy="150" r="1" />
              <circle cx="465" cy="130" r="1.5" />
            </g>
            <g
              fontSize="9"
              fontFamily="monospace"
              fill="#95a7bd"
              letterSpacing="2"
            >
              <text x="50" y="344">
                {run
                  ? `${run.completed_stages} / ${run.total_stages} STAGES`
                  : "AWAITING FIRST LAUNCH"}
              </text>
              <text x="330" y="337">
                ORBIT / 01
              </text>
            </g>
          </svg>
        </div>
      </section>
      <section className="road-mission" aria-labelledby="road-mission-title">
        <div className="road-mission-marker" aria-hidden="true">⌖</div>
        <div>
          <span className="eyebrow">SAVE THE ANIMALS / REGISTERED WORKFLOW</span>
          <h2 id="road-mission-title">Amboseli road-exposure assessment</h2>
          <p>Train a water detector, apply it to March radar, and compare routes across 11 roads. The observed-mask assessment is also available.</p>
        </div>
        <div className="road-launch-actions">
          <button type="button" className="button primary" disabled={busy || !online} onClick={() => onAssessRoads(true)}>
            Train and assess roads <span aria-hidden="true">↗</span>
          </button>
          <button type="button" className="button secondary" disabled={busy || !online} onClick={() => onAssessRoads(false)}>
            Launch road assessment <span aria-hidden="true">↗</span>
          </button>
        </div>
      </section>
      <section className="factory-modules-section" aria-label="Factory modules">
        <div className="section-heading">
          <div>
            <span className="eyebrow">INSIDE THE FACTORY</span>
            <h2>Six modules. One connected journey.</h2>
          </div>
          <div className="project-preview-picker">
            <label htmlFor="factory-following-project">Following project</label>
            <select
              id="factory-following-project"
              aria-label="Following project"
              value={preview?.project_id || ""}
              onChange={(e) => onPreview(e.target.value)}
            >
              <option value="">No project selected</option>
              {projects.map((p) => (
                <option key={p.project_id} value={p.project_id}>
                  {p.name}
                </option>
              ))}
            </select>
            {preview && (
              <button
                type="button"
                className="button secondary"
                onClick={() => onOpen(preview)}
              >
                Open workspace ↗
              </button>
            )}
          </div>
        </div>
        <ModuleDeck
          run={playback.run}
          events={playback.events}
          selected={moduleId || undefined}
          onSelect={setModuleId}
        />
        {moduleId && (
          <div id="factory-module-detail">
            <ModuleDetail
              moduleId={moduleId}
              run={playback.run}
              result={playback.replaying ? null : result}
              events={playback.events}
              timeline={
                <>
                  <ModuleNavigation
                    run={playback.run}
                    events={playback.events}
                    selected={moduleId}
                    onSelect={setModuleId}
                  />
                  {playback.controls}
                </>
              }
              requests={preview?.requests}
              onClose={() => setModuleId(null)}
            />
            {preview && (
              <div className="module-project-link">
                <span>Inspect this project's runs, inputs and decisions.</span>
                <button
                  className="button secondary"
                  onClick={() => onOpen(preview)}
                >
                  Open project ↗
                </button>
              </div>
            )}
          </div>
        )}
      </section>
      <section className="factory-projects" id="projects">
        <div className="section-heading">
          <div>
            <span className="eyebrow">PROJECTS</span>
            <h2>Factory runs with outputs</h2>
          </div>
          <span className="muted">
            {builtProjects.length}{" "}
            {builtProjects.length === 1 ? "workspace" : "workspaces"}
          </span>
        </div>
        {builtProjects.length ? (
          <div className="project-card-grid">
            {builtProjects.slice(0, 12).map((p) => (
              <button
                key={p.project_id}
                className="project-card"
                onClick={() => onOpen(p)}
              >
                <div>
                  <span className={`project-status ${p.status}`}>
                    {p.status.replaceAll("_", " ")}
                  </span>
                  <span className="project-card-arrow">↗</span>
                </div>
                <h3>{p.name}</h3>
                <p>{p.brief || "A new project waiting for direction."}</p>
                <footer>
                  <span>
                    {p.runs.length} {p.runs.length === 1 ? "run" : "runs"}
                  </span>
                  <span>
                    {
                      p.requests.filter(
                        (q) => q.status === "pending" && q.required,
                      ).length
                    }{" "}
                    requests waiting
                  </span>
                </footer>
              </button>
            ))}
          </div>
        ) : (
          <div className="project-empty">
            <span>✦</span>
            <h3>Your first completed run will appear here.</h3>
            <p>
              Drafts and active runs are available in the project selector
              above.
            </p>
          </div>
        )}
      </section>
      <section className="project-create-panel" id="new-project">
        <div>
          <span className="eyebrow">START SOMETHING NEW</span>
          <h2>What are you working on?</h2>
          <p>
            A project keeps its runs, evidence, tests and decisions together.
          </p>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void onCreate(name, brief);
          }}
        >
          <label className="field">
            Project name
            <input
              value={name}
              maxLength={80}
              minLength={2}
              onChange={(e) => setName(e.target.value)}
              required
            />
          </label>
          <label className="field">
            Project brief
            <textarea
              value={brief}
              maxLength={1000}
              placeholder="Describe the question you want to explore…"
              onChange={(e) => setBrief(e.target.value)}
              rows={3}
            />
          </label>
          <button
            className="button primary"
            type="submit"
            aria-label="Create project"
            disabled={busy || !online || name.trim().length < 2}
          >
            {busy ? "Creating…" : "Create project"} <span>↗</span>
          </button>
        </form>
      </section>
      <footer className="catalog-footer">
        <span>ORBITFORGE / THE FACTORY</span>
        <span>{runCount} RECORDED RUNS · HONEST PROGRESS</span>
        <span>LOCAL ENGINEERING BUILD</span>
      </footer>
    </main>
  );
}
