import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

type Recipe = {
  id: string;
  name: string;
  description: string;
  target: string;
  mode: string;
  feature_names: string[];
};
type Stage = {
  id: string;
  name: string;
  dependencies: string[];
  status?: string;
  detail?: string;
  started_at?: string | null;
  finished_at?: string | null;
};
type Spec = {
  name: string;
  brief: string;
  recipe_id: "surface-water" | "canopy-stress" | "custom-csv";
  seed: number;
  sample_count: number;
  issue_time: string;
  stress: "none" | "sensor_dropout" | "degraded_candidate";
  dataset_id?: string;
  target_column?: string;
  feature_columns?: string[];
};
type Plan = {
  plan_id: string;
  spec: Spec;
  stages: Stage[];
  mode: string;
  limitations: string[];
};
type Run = {
  run_id: string;
  plan_id: string;
  spec: Spec;
  mode: string;
  status: string;
  created_at: string;
  updated_at: string;
  stages: Stage[];
  completed_stages: number;
  total_stages: number;
  last_event_seq: number;
  retry_of?: string | null;
  error: string | null;
  result_available: boolean;
};
type Result = {
  dataset: {
    id: string;
    sha256: string;
    row_count: number;
    feature_names: string[];
    split_counts: Record<string, number>;
    source_kind: string;
    limitations: string[];
  };
  models: {
    id: string;
    name: string;
    brier: number | null;
    accuracy: number | null;
    n_evaluation: number;
    artifact: string;
  }[];
  test_cards: {
    id: string;
    name: string;
    lead: string;
    status: string;
    sample_count: number;
    metric: string;
    value: number | null;
    baseline: number | null;
    detail: string;
    reproduction_command: string;
  }[];
  release: {
    id: string;
    decision: string;
    reason: string;
    model_id: string | null;
    scope: string;
    limitations: string[];
    gates: { name: string; status: string; detail: string }[];
  };
  cells: {
    id: string;
    lat: number;
    lon: number;
    split: string;
    features: Record<string, number | null>;
    target: number;
    prediction: number | null;
    status: string;
    evidence: string[];
  }[];
  artifacts: {
    filename: string;
    sha256: string;
    size_bytes: number;
    media_type: string;
  }[];
  summary: string;
};
type Event = {
  run_id: string;
  seq: number;
  emitted_at: string;
  stage_id: string;
  type: string;
  message: string;
};

const API = "/api/v1";
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new Error(
      body?.detail?.message ||
        body?.detail ||
        `Request failed (${response.status})`,
    );
  return body as T;
}
const initialTime = () => {
  const now = new Date();
  return new Date(now.getTime() - now.getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 16);
};
const runUrl = (id?: string) => {
  const u = new URL(window.location.href);
  id ? u.searchParams.set("run", id) : u.searchParams.delete("run");
  window.history.replaceState({}, "", u.pathname + u.search);
};
const shortId = (id: string) =>
  id.length > 18 ? `${id.slice(0, 8)}…${id.slice(-5)}` : id;
const date = (d?: string | null) =>
  d
    ? new Date(d).toLocaleString([], {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
const metric = (v: number | null | undefined) =>
  v == null ? "Not available" : v.toFixed(3);

function OrbitMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <i />
      <b />
    </span>
  );
}
function OrbitalArt() {
  return (
    <div className="orbital-art" aria-hidden="true">
      <div className="orbit o1" />
      <div className="orbit o2" />
      <div className="orbit o3" />
      <div className="earth">
        <span />
      </div>
      <div className="satellite">✦</div>
      <div className="art-label label-one">37° 46′ N</div>
      <div className="art-label label-two">EVIDENCE / 01</div>
    </div>
  );
}

function App() {
  const [health, setHealth] = useState<"checking" | "online" | "offline">(
    "checking",
  );
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<
    "surface-water" | "canopy-stress" | "custom-csv"
  >("surface-water");
  const [name, setName] = useState("Surface water · pilot replay");
  const [brief, setBrief] = useState(
    "Estimate surface water across the pilot area using the evidence available at the selected issue time.",
  );
  const [seed, setSeed] = useState(42);
  const [sampleCount, setSampleCount] = useState(480);
  const [issueTime, setIssueTime] = useState(initialTime());
  const [stress, setStress] = useState<Spec["stress"]>("none");
  const [dataset, setDataset] = useState<{
    dataset_id: string;
    name: string;
    row_count: number;
    columns: string[];
  } | null>(null);
  const [target, setTarget] = useState("");
  const [features, setFeatures] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [plan, setPlan] = useState<Plan | null>(null);
  const [activeRun, setActiveRun] = useState<Run | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [events, setEvents] = useState<Event[]>([]);
  const [selectedStage, setSelectedStage] = useState<string>("spec");
  const [selectedCell, setSelectedCell] = useState<string | null>(null);
  const [layer, setLayer] = useState<"target" | "prediction" | "coverage">(
    "target",
  );
  const [view, setView] = useState<"overview" | "pipeline" | "findings">(
    "overview",
  );

  const recipe = recipes.find((r) => r.id === selected);
  useEffect(() => {
    Promise.all([
      request<{ status: string; worker: string }>("/health"),
      request<{ recipes: Recipe[] }>("/recipes"),
      request<{ runs: Run[] }>("/runs"),
    ])
      .then(([h, rr, rs]) => {
        setHealth(
          h.status === "ok" && h.worker === "running" ? "online" : "offline",
        );
        setRecipes(rr.recipes);
        setRuns(rs.runs);
        const runId = new URLSearchParams(window.location.search).get("run");
        if (runId)
          request<Run>(`/runs/${encodeURIComponent(runId)}`)
            .then(setActiveRun)
            .catch((e) => setError(e.message));
      })
      .catch((e) => {
        setHealth("offline");
        setError(`Could not connect to Mission Control API. ${e.message}`);
      });
  }, []);
  useEffect(() => {
    if (selected === "custom-csv") setName("Custom evidence · model review");
    else
      setName(
        selected === "canopy-stress"
          ? "Canopy stress · pilot replay"
          : "Surface water · pilot replay",
      );
  }, [selected]);
  useEffect(() => {
    if (!activeRun) return;
    let alive = true;
    let timer: number | undefined;
    runUrl(activeRun.run_id);
    const refresh = async () => {
      try {
        const [snapshot, ev] = await Promise.all([
          request<Run>(`/runs/${encodeURIComponent(activeRun.run_id)}`),
          request<{ events: Event[] }>(
            `/runs/${encodeURIComponent(activeRun.run_id)}/events?after=0`,
          ),
        ]);
        if (!alive) return;
        setActiveRun(snapshot);
        setEvents((old) => {
          const seen = new Set(old.map((x) => x.seq));
          return [...old, ...ev.events.filter((x) => !seen.has(x.seq))].sort(
            (a, b) => a.seq - b.seq,
          );
        });
        if (snapshot.result_available) {
          try {
            setResult(
              await request<Result>(
                `/runs/${encodeURIComponent(activeRun.run_id)}/results`,
              ),
            );
          } catch (e) {
            setError(`Result fetch failed: ${(e as Error).message}`);
          }
        }
        if (["succeeded", "failed"].includes(snapshot.status)) {
          if (timer) window.clearInterval(timer);
          request<{ runs: Run[] }>("/runs")
            .then((x) => alive && setRuns(x.runs))
            .catch(() => {});
        }
      } catch (e) {
        if (alive) setError(`Run refresh failed: ${(e as Error).message}`);
      }
    };
    timer = window.setInterval(refresh, 1000);
    void refresh();
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [activeRun?.run_id]);

  const spec: Spec = useMemo(
    () => ({
      name,
      brief,
      recipe_id: selected,
      seed: Number(seed),
      sample_count: Number(sampleCount),
      issue_time: Number.isFinite(Date.parse(issueTime))
        ? new Date(issueTime).toISOString()
        : "",
      stress,
      ...(selected === "custom-csv" && dataset
        ? {
            dataset_id: dataset.dataset_id,
            target_column: target,
            feature_columns: features,
          }
        : {}),
    }),
    [
      name,
      brief,
      selected,
      seed,
      sampleCount,
      issueTime,
      stress,
      dataset,
      target,
      features,
    ],
  );
  useEffect(() => {
    setPlan(null);
  }, [spec]);
  const customValid =
    selected !== "custom-csv" ||
    (!!dataset &&
      !!target &&
      features.length > 0 &&
      !features.includes(target));
  const canPlan =
    name.trim().length >= 2 &&
    brief.length <= 1000 &&
    Number(seed) >= 0 &&
    Number(seed) <= 1000000 &&
    (selected === "custom-csv" ||
      (Number(sampleCount) >= 120 && Number(sampleCount) <= 2000)) &&
    Number.isFinite(Date.parse(issueTime)) &&
    features.length <= 12 &&
    customValid &&
    health === "online" &&
    !busy;

  async function launchSample() {
    setBusy(true);
    setError("");
    try {
      const sample: Spec = {
        name: "Surface water · sample factory run",
        brief:
          "Train and verify a classifier from synthetic evidence available at the fixture issue time.",
        recipe_id: "surface-water",
        seed: 42,
        sample_count: 480,
        issue_time: "2026-01-20T00:00:00Z",
        stress: "none",
      };
      const p = await request<Plan>("/plans", {
        method: "POST",
        body: JSON.stringify(sample),
      });
      setPlan(p);
      const run = await request<Run>("/runs", {
        method: "POST",
        headers: { "Idempotency-Key": crypto.randomUUID() },
        body: JSON.stringify({ plan_id: p.plan_id }),
      });
      setActiveRun(run);
      setResult(null);
      setEvents([]);
      setSelectedCell(null);
      setSelectedStage("spec");
      window.scrollTo(0, 0);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function upload(file?: File) {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const csv = await file.text();
      const data = await request<{
        dataset_id: string;
        name: string;
        row_count: number;
        columns: string[];
      }>("/datasets", {
        method: "POST",
        body: JSON.stringify({ name: file.name, csv }),
      });
      setDataset(data);
      setFeatures(data.columns.slice(0, Math.min(4, data.columns.length)));
      setTarget("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function createPlan() {
    setBusy(true);
    setError("");
    setPlan(null);
    try {
      const p = await request<Plan>("/plans", {
        method: "POST",
        body: JSON.stringify(spec),
      });
      setPlan(p);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function launch() {
    if (!plan) return;
    setBusy(true);
    setError("");
    try {
      const run = await request<Run>("/runs", {
        method: "POST",
        headers: { "Idempotency-Key": crypto.randomUUID() },
        body: JSON.stringify({ plan_id: plan.plan_id }),
      });
      setActiveRun(run);
      setResult(null);
      setEvents([]);
      setSelectedStage("spec");
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function retry() {
    if (!activeRun) return;
    setBusy(true);
    setError("");
    try {
      const run = await request<Run>(
        `/runs/${encodeURIComponent(activeRun.run_id)}/retry`,
        { method: "POST" },
      );
      setActiveRun(run);
      setResult(null);
      setEvents([]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function openRun(run: Run) {
    setActiveRun(run);
    setResult(null);
    setEvents([]);
    setView("overview");
    setSelectedStage("spec");
    setSelectedCell(null);
    window.scrollTo(0, 0);
  }
  const node = activeRun?.stages.find((s) => s.id === selectedStage);
  const cell = result?.cells.find((c) => c.id === selectedCell);
  const stageStatus = (s: Stage) =>
    s.status ||
    (activeRun?.status === "running" &&
      activeRun.stages.find((x) => x.id === s.id)?.status) ||
    "queued";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a
          className="brand"
          href="#home"
          onClick={() => {
            setActiveRun(null);
            setResult(null);
            runUrl();
            runUrl();
          }}
        >
          <OrbitMark />
          <span>
            ORBIT<span className="brand-light">FORGE</span>
          </span>
          <small>MISSION CONTROL</small>
        </a>
        <nav>
          <button
            className={!activeRun ? "nav-link active" : "nav-link"}
            onClick={() => {
              setActiveRun(null);
              setResult(null);
            }}
          >
            Missions
          </button>
          <button
            className="nav-link"
            onClick={() => {
              setActiveRun(null);
              setResult(null);
              runUrl();
              window.setTimeout(
                () =>
                  document
                    .getElementById("recent-runs")
                    ?.scrollIntoView({ behavior: "smooth" }),
                50,
              );
            }}
          >
            Runs <span className="nav-count">{runs.length || ""}</span>
          </button>
        </nav>
        <div className="system-state">
          <span className={`pulse ${health}`} />
          <span>
            {health === "online"
              ? "SYSTEMS NOMINAL"
              : health === "offline"
                ? "API OFFLINE"
                : "CONNECTING"}
          </span>
          <span className="mode-pill">
            {activeRun?.mode === "user_dataset" ||
            (!activeRun && selected === "custom-csv")
              ? "USER DATA"
              : "FIXTURE MODE"}
          </span>
        </div>
      </header>
      {error && (
        <div className="global-error" role="alert">
          <span>{error}</span>
          <button
            onClick={() => setError("")}
            style={{ background: "none", marginLeft: "auto" }}
            aria-label="Dismiss notification"
          >
            ×
          </button>
        </div>
      )}
      {activeRun ? (
        <main className="workspace" id="home">
          <div className="workspace-head">
            <div>
              <div className="eyebrow">
                <span className="eyebrow-dot" /> MISSION RUN /{" "}
                {activeRun.mode.replaceAll("_", " ").toUpperCase()}
              </div>
              <h1>{activeRun.spec.name}</h1>
              <p>{activeRun.spec.brief}</p>
            </div>
            <div className="run-head-right">
              <div className="run-id">
                RUN <code>{activeRun.run_id}</code>
                <button
                  className="copy-btn"
                  aria-label="Copy run ID"
                  onClick={() =>
                    navigator.clipboard?.writeText(activeRun.run_id)
                  }
                >
                  ▣
                </button>
              </div>
              <Status status={activeRun.status} />
            </div>
          </div>
          {activeRun.retry_of && (
            <div className="retry-line">
              Retry of{" "}
              <button
                className="text-action"
                onClick={() =>
                  request<Run>(`/runs/${activeRun.retry_of}`)
                    .then(openRun)
                    .catch((e) => setError(e.message))
                }
              >
                {shortId(activeRun.retry_of)}
              </button>{" "}
              · previous failure retained
            </div>
          )}
          <div className="run-meta">
            <span>ISSUED {date(activeRun.spec.issue_time)}</span>
            <span>SEED {activeRun.spec.seed}</span>
            <span>
              {activeRun.spec.recipe_id.replaceAll("-", " ").toUpperCase()}
            </span>
            <span className="synthetic-label">
              {activeRun.mode === "user_dataset"
                ? "User supplied dataset · provenance unverified"
                : "SYNTHETIC ENGINEERING FIXTURE"}
            </span>
          </div>
          <div className="mobile-tabs" role="tablist">
            <button
              className={view === "overview" ? "selected" : ""}
              onClick={() => setView("overview")}
            >
              Overview
            </button>
            <button
              className={view === "pipeline" ? "selected" : ""}
              onClick={() => setView("pipeline")}
            >
              Pipeline
            </button>
            <button
              className={view === "findings" ? "selected" : ""}
              onClick={() => setView("findings")}
            >
              Findings
            </button>
          </div>
          <section className={`workspace-grid ${view}`}>
            <aside className="panel pipeline-panel">
              <PanelTitle
                kicker="FACTORY GRAPH"
                title="Run pipeline"
                trailing={`${activeRun.completed_stages} / ${activeRun.total_stages}`}
              />
              <div className="stage-list">
                {activeRun.stages.map((s, i) => (
                  <React.Fragment key={s.id}>
                    <button
                      className={`stage-node ${stageStatus(s)} ${selectedStage === s.id ? "chosen" : ""}`}
                      onClick={() => setSelectedStage(s.id)}
                    >
                      <span className="stage-symbol">
                        {stageStatus(s) === "succeeded" ? (
                          "✓"
                        ) : stageStatus(s) === "failed" ? (
                          "!"
                        ) : stageStatus(s) === "running" ? (
                          <i className="mini-spinner" />
                        ) : (
                          `0${i + 1}`
                        )}
                      </span>
                      <span>
                        <b>{s.name}</b>
                        <small>
                          {s.detail || stageStatus(s).replace("_", " ")}
                        </small>
                      </span>
                      <span className={`stage-state ${stageStatus(s)}`}>
                        {stageStatus(s)}
                      </span>
                    </button>
                    {i < activeRun.stages.length - 1 && (
                      <div
                        className={`stage-connector ${stageStatus(s) === "succeeded" ? "done" : ""}`}
                      />
                    )}
                  </React.Fragment>
                ))}
              </div>
              <div className="stage-footnote">
                Transitions are read from persisted run records.
              </div>
            </aside>
            <section className="panel evidence-panel">
              <PanelTitle
                kicker="EVIDENCE WORKSPACE"
                title="Dataset evidence"
                trailing={
                  result ? `${result.cells.length} CELLS` : "AWAITING DATA"
                }
              />
              <div
                className="layer-tabs"
                role="tablist"
                aria-label="Evidence layer"
              >
                {(["target", "prediction", "coverage"] as const).map((l) => (
                  <button
                    key={l}
                    className={layer === l ? "on" : ""}
                    onClick={() => setLayer(l)}
                  >
                    {l === "target"
                      ? "Observation"
                      : l === "prediction"
                        ? "Prediction"
                        : "Coverage"}
                  </button>
                ))}
              </div>
              <EvidenceGrid
                cells={result?.cells || []}
                layer={layer}
                selected={selectedCell}
                onSelect={setSelectedCell}
              />
              <div className="map-legend">
                <span>
                  <i className="legend-dot cyan" />{" "}
                  {layer === "target"
                    ? "Target label"
                    : layer === "prediction"
                      ? "Model probability"
                      : "Evidence available"}
                </span>
                <span>
                  <i className="legend-dot hatch" />{" "}
                  {layer === "prediction" ? "Unknown / not scored" : "Unknown"}
                </span>
                <span className="schematic-note">
                  Schematic grid · not a basemap
                </span>
              </div>
              <div className="issued-control">
                <span>ISSUE TIME</span>
                <div className="time-track">
                  <span />
                  <b>{date(activeRun.spec.issue_time)}</b>
                </div>
                <span className="mono">FIXTURE REPLAY</span>
              </div>
            </section>
            <aside className="panel inspector-panel">
              <PanelTitle
                kicker="INSPECTOR"
                title={cell ? "Selected cell" : node?.name || "Run summary"}
              />
              {cell ? (
                <CellDetails cell={cell} />
              ) : node ? (
                <div className="inspector-content">
                  <span className={`status-chip ${stageStatus(node)}`}>
                    {stageStatus(node)}
                  </span>
                  <p>
                    {node.detail ||
                      `Stage ${node.name} in the persisted pipeline.`}
                  </p>
                  <dl>
                    <dt>Stage ID</dt>
                    <dd>{node.id}</dd>
                    <dt>Started</dt>
                    <dd>{date(node.started_at)}</dd>
                    <dt>Finished</dt>
                    <dd>{date(node.finished_at)}</dd>
                    <dt>Dependencies</dt>
                    <dd>
                      {plan?.stages
                        .find((s) => s.id === node.id)
                        ?.dependencies.join(", ") || "See run graph"}
                    </dd>
                  </dl>
                </div>
              ) : (
                <div className="inspector-content">
                  <p>
                    {activeRun.error ||
                      "Select a pipeline stage or evidence cell to inspect its recorded details."}
                  </p>
                  <div className="summary-stat">
                    <strong>
                      {activeRun.completed_stages}
                      <small> / {activeRun.total_stages}</small>
                    </strong>
                    <span>STAGES COMPLETE</span>
                  </div>
                  <dl>
                    <dt>Created</dt>
                    <dd>{date(activeRun.created_at)}</dd>
                    <dt>Updated</dt>
                    <dd>{date(activeRun.updated_at)}</dd>
                    <dt>Run ID</dt>
                    <dd className="mono">{shortId(activeRun.run_id)}</dd>
                  </dl>
                </div>
              )}
              {result && (
                <div className="result-snippet">
                  <span className="eyebrow">RELEASE DECISION</span>
                  <div className={`decision ${result.release.decision}`}>
                    {result.release.decision.replaceAll("_", " ")}
                  </div>
                  <p>{result.release.reason}</p>
                </div>
              )}
            </aside>
          </section>
          <section className="lower-grid">
            <section className="panel event-panel">
              <PanelTitle
                kicker="PERSISTED ACTIVITY"
                title="Run events"
                trailing={`${events.length} EVENTS`}
              />
              <div className="event-list">
                {events.length ? (
                  events
                    .slice(-8)
                    .reverse()
                    .map((e) => (
                      <div className="event-row" key={e.seq}>
                        <span className="event-dot" />
                        <code>#{String(e.seq).padStart(3, "0")}</code>
                        <span>{e.message}</span>
                        <time>{date(e.emitted_at)}</time>
                      </div>
                    ))
                ) : (
                  <div className="empty-small">
                    Events appear as the worker records stage transitions.
                  </div>
                )}
              </div>
            </section>
            <section className="panel action-panel">
              <PanelTitle
                kicker="OUTPUTS"
                title="Artifacts & findings"
                trailing={result ? `${result.artifacts.length} FILES` : ""}
              />
              {result ? (
                <>
                  <div className="output-summary">{result.summary}</div>
                  <div className="artifact-list">
                    {result.artifacts.map((a) => (
                      <a
                        key={a.filename}
                        href={`${API}/runs/${encodeURIComponent(activeRun.run_id)}/artifacts/${encodeURIComponent(a.filename)}`}
                        download
                      >
                        <span className="file-icon">↓</span>
                        <span>
                          <b>{a.filename}</b>
                          <small>
                            {(a.size_bytes / 1024).toFixed(1)} KB ·{" "}
                            {shortId(a.sha256)}
                          </small>
                        </span>
                        <span>Download</span>
                      </a>
                    ))}
                  </div>
                  <a
                    className="text-action"
                    href={`${API}/runs/${encodeURIComponent(activeRun.run_id)}/artifacts/manifest.json`}
                    download
                  >
                    Download run manifest ↗
                  </a>
                </>
              ) : (
                <div className="empty-small">
                  Metrics, test cards, and downloads appear after the pipeline
                  writes its result.
                </div>
              )}
            </section>
          </section>
          {result && (
            <section className="findings-section">
              <div className="findings-heading">
                <div>
                  <div className="eyebrow">MEASURED EVALUATION</div>
                  <h2>Model & blind spots</h2>
                </div>
                <span className="muted">
                  Same evaluation partition for each candidate
                </span>
              </div>
              <div className="model-grid">
                {result.models.map((m) => (
                  <article className="panel model-card" key={m.id}>
                    <span className="eyebrow">CANDIDATE MODEL</span>
                    <h3>{m.name}</h3>
                    <div className="metric-pair">
                      <div>
                        <strong>{metric(m.brier)}</strong>
                        <small>Brier score</small>
                      </div>
                      <div>
                        <strong>{metric(m.accuracy)}</strong>
                        <small>Accuracy</small>
                      </div>
                    </div>
                    <p>{m.n_evaluation} evaluation examples</p>
                    <a
                      href={`${API}/runs/${encodeURIComponent(activeRun.run_id)}/artifacts/${encodeURIComponent(m.artifact)}`}
                      download
                    >
                      Model artifact ↗
                    </a>
                  </article>
                ))}
              </div>
              <div className="test-grid">
                {result.test_cards.map((t) => (
                  <article className="panel test-card" key={t.id}>
                    <span className={`test-status ${t.status}`}>
                      {t.status}
                    </span>
                    <h3>{t.name}</h3>
                    <p>{t.detail}</p>
                    <div className="test-metric">
                      <span>{t.metric}</span>
                      <b>{metric(t.value)}</b>
                      <small>
                        baseline {metric(t.baseline)} · n={t.sample_count}
                      </small>
                    </div>
                    <code className="repro">{t.reproduction_command}</code>
                  </article>
                ))}
              </div>
              <div className="panel release-card">
                <div>
                  <span className="eyebrow">RELEASE GATES</span>
                  <h3>{result.release.decision.replaceAll("_", " ")}</h3>
                  <p>{result.release.reason}</p>
                </div>
                <div className="gate-list">
                  {result.release.gates.map((g) => (
                    <div key={g.name}>
                      <span className={`gate-icon ${g.status}`}>
                        {g.status === "pass"
                          ? "✓"
                          : g.status === "fail"
                            ? "!"
                            : "·"}
                      </span>
                      <span>
                        <b>{g.name}</b>
                        <small>{g.detail}</small>
                      </span>
                      <em>{g.status}</em>
                    </div>
                  ))}
                </div>
                <ul>
                  {result.release.limitations.map((x) => (
                    <li key={x}>{x}</li>
                  ))}
                </ul>
              </div>
            </section>
          )}
          {activeRun.status === "failed" && (
            <div className="error-banner">
              <div>
                <b>Run failed</b>
                <span>
                  {activeRun.error ||
                    "The worker recorded a failure. Its prior attempt remains available."}
                </span>
              </div>
              <button
                className="button primary"
                disabled={busy}
                onClick={retry}
              >
                {busy ? "Retrying…" : "Retry as new run"}
              </button>
            </div>
          )}
          <footer className="workspace-footer">
            <span>ORBITFORGE / MISSION CONTROL</span>
            <button
              className="text-action"
              onClick={() => {
                setActiveRun(null);
                setResult(null);
                runUrl();
                window.scrollTo(0, 0);
              }}
            >
              ← Return to missions
            </button>
            <span>NO OPERATIONAL CLEARANCE IMPLIED</span>
          </footer>
        </main>
      ) : (
        <main className="catalog" id="home">
          <section className="hero">
            <div className="hero-copy">
              <div className="eyebrow">
                <span className="eyebrow-dot" /> MODEL FACTORY / LOCAL FIXTURE
              </div>
              <h1>
                Build a model.
                <br />
                <em>Inspect its blind spots.</em>
              </h1>
              <p>
                Turn geospatial evidence into a traceable decision release.
                Every run persists its stages, findings, and artifacts for
                inspection.
              </p>
              <div className="hero-actions">
                <button
                  className="button primary"
                  disabled={busy || health !== "online"}
                  onClick={launchSample}
                >
                  Launch sample mission ↗
                </button>
                <button
                  className="button secondary"
                  onClick={() =>
                    document
                      .getElementById("mission-brief")
                      ?.scrollIntoView({ behavior: "smooth" })
                  }
                >
                  Define your mission →
                </button>
              </div>
              <div className="hero-bottom">
                <span>
                  <i className="tiny-check">✓</i> Reproducible runs
                </span>
                <span>
                  <i className="tiny-check">✓</i> Evidence lineage
                </span>
                <span>
                  <i className="tiny-check">✓</i> Measured gates
                </span>
              </div>
            </div>
            <OrbitalArt />
            <div className="hero-index">
              01 <span>—</span> EVIDENCE TO DECISION
            </div>
          </section>
          <section className="mission-section">
            <div className="section-heading">
              <div>
                <div className="eyebrow">MISSION CATALOG</div>
                <h2>Choose a mission profile</h2>
              </div>
              <span className="muted">
                One evidence factory · bounded local runs
              </span>
            </div>
            <div className="mission-grid">
              {[
                {
                  id: "surface-water",
                  tag: "01 / SURFACE WATER",
                  title: "Surface water",
                  description:
                    "Estimate observed surface water from a synthetic geospatial evidence fixture.",
                  art: "water",
                  readiness: "READY TO PLAN",
                  target: "Binary target · water observed",
                },
                {
                  id: "canopy-stress",
                  tag: "02 / CANOPY STRESS",
                  title: "Canopy stress",
                  description:
                    "Train and verify a classifier against a separate synthetic vegetation dataset.",
                  art: "canopy",
                  readiness: "RECIPE PROFILE",
                  target: "Binary target · canopy stress",
                },
                {
                  id: "custom-csv",
                  tag: "03 / CUSTOM EVIDENCE",
                  title: "Bring a dataset",
                  description:
                    "Upload a bounded numeric CSV, choose its target and feature columns.",
                  art: "custom",
                  readiness: "USER SUPPLIED",
                  target: "Lineage is unverified",
                },
              ].map((m) => (
                <button
                  key={m.id}
                  className={`mission-card ${selected === m.id ? "selected" : ""}`}
                  onClick={() => setSelected(m.id as typeof selected)}
                >
                  <div className={`mission-art ${m.art}`}>
                    <div className="art-rings" />
                    <span className="art-code">{m.tag.slice(0, 2)}</span>
                    <span className="readiness">
                      <i /> {m.readiness}
                    </span>
                  </div>
                  <div className="mission-content">
                    <div className="card-tag">{m.tag}</div>
                    <h3>{m.title}</h3>
                    <p>{m.description}</p>
                    <span className="mission-target">{m.target}</span>
                    <span className="card-select">
                      {selected === m.id
                        ? "PROFILE SELECTED"
                        : "SELECT PROFILE"}{" "}
                      <b>↗</b>
                    </span>
                  </div>
                </button>
              ))}
            </div>
          </section>
          <section className="command-section" id="mission-brief">
            <div className="command-title">
              <span className="command-icon">⌘</span>
              <div>
                <span className="eyebrow">MISSION BRIEF</span>
                <h2>Define a mission</h2>
                <p>
                  Review the request and its normalized specification before
                  starting a run.
                </p>
              </div>
            </div>
            <div className="form-grid">
              <label className="field wide">
                Mission name
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  maxLength={80}
                  minLength={2}
                />
              </label>
              <label className="field">
                Recipe
                <select
                  aria-label="Recipe"
                  value={selected}
                  onChange={(e) =>
                    setSelected(e.target.value as typeof selected)
                  }
                >
                  {recipes.length ? (
                    recipes.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name}
                      </option>
                    ))
                  ) : (
                    <>
                      <option value="surface-water">Surface water</option>
                      <option value="canopy-stress">Canopy stress</option>
                      <option value="custom-csv">Custom CSV</option>
                    </>
                  )}
                </select>
              </label>
              <label className="field">
                Stress condition
                <select
                  value={stress}
                  onChange={(e) => setStress(e.target.value as Spec["stress"])}
                >
                  <option value="none">None</option>
                  <option value="sensor_dropout">Sensor dropout</option>
                  <option value="degraded_candidate">Degraded candidate</option>
                </select>
              </label>
              <label className="field wide">
                Mission brief
                <textarea
                  value={brief}
                  onChange={(e) => setBrief(e.target.value)}
                  maxLength={1000}
                  rows={2}
                />
                <small>{brief.length} / 1000</small>
              </label>
              <label className="field">
                Seed
                <input
                  type="number"
                  value={seed}
                  min={0}
                  max={1000000}
                  onChange={(e) => setSeed(Number(e.target.value))}
                />
              </label>
              <label className="field">
                Sample count <span className="optional">FIXTURE</span>
                <input
                  type="number"
                  value={sampleCount}
                  min={120}
                  max={2000}
                  disabled={selected === "custom-csv"}
                  onChange={(e) => setSampleCount(Number(e.target.value))}
                />
              </label>
              <label className="field">
                Issue time
                <input
                  type="datetime-local"
                  value={issueTime}
                  onChange={(e) => setIssueTime(e.target.value)}
                />
              </label>
              {selected === "custom-csv" && (
                <div className="csv-config">
                  <div className="csv-upload">
                    <div>
                      <b>Evidence CSV</b>
                      <small>Numeric features · max 2 MB and 5,000 rows</small>
                      <a
                        className="text-action"
                        href="/api/v1/examples/classifier.csv"
                        download
                      >
                        Download sample CSV (target: outcome) ↗
                      </a>
                    </div>
                    <label className="button secondary">
                      {dataset ? `Replace ${dataset.name}` : "Choose CSV"}
                      <input
                        type="file"
                        accept=".csv,text/csv"
                        onChange={(e) => upload(e.target.files?.[0])}
                      />
                    </label>
                  </div>
                  {dataset && (
                    <>
                      <div className="dataset-ready">
                        <span className="tiny-check">✓</span>{" "}
                        {dataset.row_count} rows received ·{" "}
                        {dataset.columns.length} columns · dataset{" "}
                        {shortId(dataset.dataset_id)}
                      </div>
                      <div className="column-selects">
                        <label className="field">
                          Binary target
                          <select
                            aria-label="Binary target"
                            value={target}
                            onChange={(e) => {
                              setTarget(e.target.value);
                              setFeatures(
                                features.filter((x) => x !== e.target.value),
                              );
                            }}
                          >
                            <option value="">Select target</option>
                            {dataset.columns.map((c) => (
                              <option key={c}>{c}</option>
                            ))}
                          </select>
                        </label>
                        <div className="feature-checks">
                          <span className="field-label">
                            FEATURE COLUMNS · MAX 12 · FIRST SELECTED IS
                            REQUIRED
                          </span>
                          {dataset.columns
                            .filter((c) => c !== target)
                            .map((c) => (
                              <label key={c}>
                                <input
                                  type="checkbox"
                                  checked={features.includes(c)}
                                  onChange={(e) =>
                                    setFeatures(
                                      e.target.checked
                                        ? [...features, c]
                                        : features.filter((x) => x !== c),
                                    )
                                  }
                                />
                                {c}
                              </label>
                            ))}
                        </div>
                      </div>
                    </>
                  )}
                </div>
              )}
              <div className="form-actions">
                <div>
                  <span className="mode-pill">
                    {recipe?.mode?.replaceAll("_", " ") || "SYNTHETIC FIXTURE"}
                  </span>
                  <span className="mode-explainer">
                    {selected === "custom-csv"
                      ? "User-supplied dataset; labels and event independence are unverified."
                      : "Synthetic engineering data proves plumbing only; it does not establish operational readiness."}
                  </span>
                </div>
                <button
                  className="button primary"
                  disabled={!canPlan}
                  onClick={createPlan}
                >
                  {busy ? "Working…" : "Review mission plan"} <b>→</b>
                </button>
              </div>
              {error && (
                <div className="inline-error" role="alert">
                  <b>Action could not complete</b>
                  <span>{error}</span>
                  <button
                    onClick={() => setError("")}
                    aria-label="Dismiss error"
                  >
                    ×
                  </button>
                </div>
              )}
              {plan && (
                <div className="plan-preview">
                  <div className="plan-head">
                    <div>
                      <span className="eyebrow">
                        PLAN PREVIEW · NO RUN STARTED
                      </span>
                      <h3>{plan.spec.name}</h3>
                      <p>{plan.spec.brief}</p>
                    </div>
                    <span className="plan-badge">
                      {plan.mode.replaceAll("_", " ")}
                    </span>
                  </div>
                  <div className="plan-facts">
                    <span>
                      <small>RECIPE</small>
                      {plan.spec.recipe_id}
                    </span>
                    <span>
                      <small>ISSUE TIME</small>
                      {date(plan.spec.issue_time)}
                    </span>
                    <span>
                      <small>SAMPLE / SEED</small>
                      {plan.spec.sample_count} / {plan.spec.seed}
                    </span>
                    <span>
                      <small>STRESS</small>
                      {plan.spec.stress.replaceAll("_", " ")}
                    </span>
                  </div>
                  <div className="plan-stages">
                    {plan.stages.map((s, i) => (
                      <span key={s.id}>
                        {i > 0 && <i>→</i>}
                        {s.name}
                      </span>
                    ))}
                  </div>
                  {plan.limitations.map((x) => (
                    <p className="limitation" key={x}>
                      ⓘ {x}
                    </p>
                  ))}
                  <button
                    className="button primary launch-button"
                    disabled={busy}
                    onClick={launch}
                  >
                    {busy ? "Launching…" : "Launch persisted run"} <b>↗</b>
                  </button>
                </div>
              )}
            </div>
          </section>
          <section className="recent-section" id="recent-runs">
            <div className="section-heading">
              <div>
                <div className="eyebrow">RUN REGISTRY</div>
                <h2>Recent missions</h2>
              </div>
              <button
                className="text-action"
                onClick={() =>
                  request<{ runs: Run[] }>("/runs")
                    .then((x) => setRuns(x.runs))
                    .catch((e) => setError(e.message))
                }
              >
                Refresh registry ↻
              </button>
            </div>
            {runs.length ? (
              <div className="runs-table">
                <div className="runs-header">
                  <span>MISSION / RUN ID</span>
                  <span>STATUS</span>
                  <span>PROGRESS</span>
                  <span>UPDATED</span>
                  <span />
                </div>
                {runs.slice(0, 8).map((r) => (
                  <button
                    key={r.run_id}
                    className="run-row"
                    onClick={() => openRun(r)}
                  >
                    <span>
                      <b>{r.spec.name}</b>
                      <small>
                        {shortId(r.run_id)} · {r.mode.replaceAll("_", " ")}
                      </small>
                    </span>
                    <Status status={r.status} />
                    <span>
                      {r.completed_stages} / {r.total_stages} stages
                    </span>
                    <time>{date(r.updated_at)}</time>
                    <b className="arrow">↗</b>
                  </button>
                ))}
              </div>
            ) : (
              <div className="empty-runs">
                <span className="empty-orbit">◎</span>
                <b>No runs recorded</b>
                <span>
                  Create a mission plan, inspect its stages, then launch.
                </span>
              </div>
            )}
          </section>
          <footer className="catalog-footer">
            <span>ORBITFORGE / MISSION CONTROL</span>
            <span>LOCAL FIXTURE · TRACEABLE BY DESIGN</span>
            <span>v0.1 / DEC 2026</span>
          </footer>
        </main>
      )}
    </div>
  );
}

function Status({ status }: { status: string }) {
  return (
    <span className={`run-status ${status}`}>
      <i />
      {status}
    </span>
  );
}
function PanelTitle({
  kicker,
  title,
  trailing,
}: {
  kicker: string;
  title: string;
  trailing?: string;
}) {
  return (
    <div className="panel-title">
      <div>
        <span className="eyebrow">{kicker}</span>
        <h2>{title}</h2>
      </div>
      {trailing && <span className="panel-trailing">{trailing}</span>}
    </div>
  );
}
function EvidenceGrid({
  cells,
  layer,
  selected,
  onSelect,
}: {
  cells: Result["cells"];
  layer: string;
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  const values = cells
    .map((c) =>
      layer === "target"
        ? c.target
        : layer === "prediction"
          ? c.prediction
          : c.status === "available"
            ? 1
            : null,
    )
    .filter((x): x is number => x !== null && x !== undefined);
  const min = Math.min(...values),
    max = Math.max(...values);
  return (
    <div className="evidence-map" aria-label="Schematic evidence grid">
      {cells.length ? (
        cells.map((c, i) => {
          const v =
            layer === "target"
              ? c.target
              : layer === "prediction"
                ? c.prediction
                : c.status === "available"
                  ? 1
                  : null;
          const intensity =
            v == null
              ? 0.12
              : max === min
                ? 0.7
                : 0.25 + (0.75 * (v - min)) / (max - min);
          return (
            <button
              key={c.id}
              className={`map-cell ${v == null ? "unknown" : ""} ${selected === c.id ? "picked" : ""}`}
              title={`${c.id} · ${layer}: ${v == null ? "unknown" : v.toFixed(3)}`}
              style={
                {
                  "--intensity": intensity,
                  "--delay": `${(i % 13) * 18}ms`,
                } as React.CSSProperties
              }
              onClick={() => onSelect(c.id)}
              aria-label={`Select cell ${c.id}, ${v == null ? "unknown" : v.toFixed(3)}`}
            />
          );
        })
      ) : (
        <>
          <div className="map-grid-lines" />
          <div className="grid-region region-a" />
          <div className="grid-region region-b" />
          <div className="grid-region region-c" />
          <div className="grid-scan" />
          <div className="map-crosshair">+</div>
          <span className="map-coordinate coord-a">
            LAT 37.76 / LON -122.42
          </span>
          <span className="map-coordinate coord-b">
            PILOT GRID · WAITING FOR RESULT
          </span>
          <span className="map-center-label">EVIDENCE GRID</span>
        </>
      )}
    </div>
  );
}
function CellDetails({ cell }: { cell: Result["cells"][number] }) {
  return (
    <div className="inspector-content">
      <span className={`status-chip ${cell.status}`}>{cell.status}</span>
      <p>
        Row in the frozen dataset. Predictions are scored on evaluation rows
        only.
      </p>
      <dl>
        <dt>Cell ID</dt>
        <dd>{cell.id}</dd>
        <dt>Coordinates</dt>
        <dd>
          {cell.lat.toFixed(4)}, {cell.lon.toFixed(4)}
        </dd>
        <dt>Split</dt>
        <dd>{cell.split}</dd>
        <dt>Target label</dt>
        <dd>{cell.target}</dd>
        <dt>Prediction</dt>
        <dd>{metric(cell.prediction)}</dd>
        <dt>Evidence</dt>
        <dd>{cell.evidence.join(", ") || "No source references"}</dd>
        {Object.entries(cell.features).map(([k, v]) => (
          <React.Fragment key={k}>
            <dt>{k}</dt>
            <dd>{v == null ? "Missing" : v.toFixed(3)}</dd>
          </React.Fragment>
        ))}
      </dl>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
