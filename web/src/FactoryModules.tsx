import { useEffect, useRef, useState } from "react";
import "./factory-modules.css";

export type FactoryModuleId =
  "planning" | "evidence" | "datasets" | "training" | "testing" | "release";
export type ModuleStage = {
  id: string;
  name: string;
  status?: string;
  detail?: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: unknown;
  attempt?: number;
  attempt_number?: number;
};
export type RunLike = {
  run_id: string;
  status: string;
  mode?: string;
  stages: ModuleStage[];
  completed_stages: number;
  total_stages: number;
  retry_of?: string | null;
  error?: unknown;
  updated_at?: string;
};
export type RuntimeNode = {
  id: string;
  label: string;
  parent?: string | null;
  status?: string;
  detail?: string;
};
export type RuntimeEdge = { source: string; target: string };
export type ResultLike = {
  runtime_graph?: {
    nodes: RuntimeNode[];
    edges: RuntimeEdge[];
    execution_mode?: string;
  };
  dataset?: {
    id?: string;
    sha256?: string;
    row_count?: number;
    feature_names?: string[];
    split_counts?: Record<string, number>;
    source_kind?: string;
    limitations?: string[];
  };
  models?: {
    id: string;
    name: string;
    brier: number | null;
    accuracy: number | null;
    n_evaluation: number;
    artifact: string;
  }[];
  test_cards?: {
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
  release?: {
    id: string;
    decision: string;
    reason: string;
    model_id: string | null;
    scope: string;
    limitations: string[];
    gates: { name: string; status: string; detail: string }[];
  };
  artifacts?: {
    filename: string;
    sha256: string;
    size_bytes: number;
    media_type: string;
  }[];
  summary?: string;
};
export type EventLike = {
  run_id?: string;
  seq?: number;
  emitted_at?: string;
  stage_id?: string | null;
  type?: string;
  message?: string;
  payload?: Record<string, unknown>;
};
type Module = {
  id: FactoryModuleId;
  number: string;
  title: string;
  subtitle: string;
  stages: string[];
  icon: string;
  branches: string[];
};
const modules: Module[] = [
  {
    id: "planning",
    number: "01",
    title: "Planning",
    subtitle: "Define mission",
    stages: ["spec"],
    icon: "⌘",
    branches: ["Mission brief", "Constraints", "Source direction"],
  },
  {
    id: "evidence",
    number: "02",
    title: "Evidence",
    subtitle: "Collect & align",
    stages: ["ingest", "align"],
    icon: "⌖",
    branches: ["Observations", "Feature alignment", "Issue-time filter"],
  },
  {
    id: "datasets",
    number: "03",
    title: "Datasets",
    subtitle: "Freeze splits",
    stages: ["dataset"],
    icon: "▤",
    branches: ["Lineage manifest", "Train split", "Evaluation split"],
  },
  {
    id: "training",
    number: "04",
    title: "Training",
    subtitle: "Fit candidates",
    stages: ["train"],
    icon: "✳",
    branches: ["Baseline model", "Candidate model", "Coefficients"],
  },
  {
    id: "testing",
    number: "05",
    title: "Testing",
    subtitle: "Probe blind spots",
    stages: ["verify"],
    icon: "⌁",
    branches: ["Spatial check", "Temporal check", "Robustness check"],
  },
  {
    id: "release",
    number: "06",
    title: "Release",
    subtitle: "Record decision",
    stages: ["release"],
    icon: "◈",
    branches: ["Gate results", "Scope & limits", "Manifest"],
  },
];
const statusLabel = (status: string) =>
  (
    ({
      idle: "Ready",
      partial: "In progress",
      waiting: "Waiting for input",
      queued: "Queued",
      running: "In progress",
      succeeded: "Complete",
      failed: "Failed",
      skipped: "Skipped",
      waiting_for_input: "Waiting for input",
      recovered: "Recovered",
      pass: "Passed",
      fail: "Failed",
      inconclusive: "Inconclusive",
    }) as Record<string, string>
  )[status] || status.replaceAll("_", " ");
function stageStatus(run: RunLike | null, id: string) {
  return (
    run?.stages.find((s) => s.id === id)?.status || (run ? "queued" : "idle")
  );
}
function aggregate(run: RunLike | null, m: Module) {
  const statuses = m.stages.map((id) => stageStatus(run, id));
  if (!run) return "idle";
  if (statuses.includes("failed")) return "failed";
  if (statuses.includes("waiting_for_input")) return "waiting";
  if (statuses.includes("running")) return "running";
  if (statuses.includes("recovered")) return "recovered";
  if (statuses.every((s) => s === "skipped")) return "skipped";
  if (statuses.every((s) => s === "succeeded" || s === "skipped"))
    return "succeeded";
  if (statuses.some((s) => s === "succeeded")) return "partial";
  return "queued";
}
function stageDetail(run: RunLike | null, id: string) {
  const stage = run?.stages.find((s) => s.id === id);
  return (
    stage?.detail ||
    (stage?.status ? statusLabel(stage.status) : "Awaiting upstream stage")
  );
}
function formatTime(value?: string | null) {
  return value
    ? new Date(value).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      })
    : "—";
}
function fault(run: RunLike | null, m: Module) {
  const s = run?.stages.find(
    (x) => m.stages.includes(x.id) && x.status === "failed",
  );
  return typeof s?.error === "string"
    ? s.error
    : s?.detail ||
        "A stage failed. Inspect its recorded detail and retry the run.";
}
function branchOutputState(
  module: Module,
  index: number,
  result: ResultLike | null,
  events: EventLike[] = [],
) {
  const normalize = (s?: string) =>
    s === "pass"
      ? "succeeded"
      : s === "fail"
        ? "failed"
        : s === "inconclusive"
          ? "inconclusive"
          : s || "queued";
  if (module.id === "testing") {
    if (result?.test_cards?.[index])
      return normalize(result.test_cards[index].status);
    const event = events
      .filter(
        (e) =>
          e.stage_id === "verify" && e.message?.startsWith(index + 1 + "/3"),
      )
      .at(-1);
    return event
      ? normalize(event.message?.split(":").at(-1)?.trim())
      : "queued";
  }
  if (!result) return "queued";
  if (module.id === "planning" || module.id === "evidence") return "succeeded";
  if (module.id === "datasets" && result.dataset) return "succeeded";
  if (module.id === "training" && result.models?.length)
    return index < result.models.length || result.models.some((m) => m.artifact)
      ? "succeeded"
      : "queued";
  if (module.id === "release" && result.release) {
    if (index === 0)
      return result.release.gates.some((g) => g.status === "fail")
        ? "failed"
        : result.release.gates.some((g) => g.status === "inconclusive")
          ? "inconclusive"
          : "succeeded";
    return index === 1 && result.release.decision === "insufficient_evidence"
      ? "inconclusive"
      : "succeeded";
  }
  return "queued";
}

function moduleForNodeId(id: string): FactoryModuleId | null {
  const value = id.toLowerCase();
  if (value.includes("train")) return "training";
  if (
    value.includes("verify") ||
    value.includes("test") ||
    value.includes("blindspot")
  )
    return "testing";
  if (value.includes("dataset") || value.includes("split")) return "datasets";
  if (
    value.includes("ingest") ||
    value.includes("align") ||
    value.includes("evidence")
  )
    return "evidence";
  if (value.includes("release") || value.includes("gate")) return "release";
  if (value.includes("spec") || value.includes("plan")) return "planning";
  return null;
}
function nodeEventState(type = "") {
  const event = type.toLowerCase();
  if (event.includes("fail") || event.includes("error")) return "failed";
  if (event.includes("wait")) return "waiting_for_input";
  if (event.includes("start") || event.includes("running")) return "running";
  if (
    event.includes("complete") ||
    event.includes("succeed") ||
    event.includes("success") ||
    event.includes("finish")
  )
    return "succeeded";
  if (event.includes("skip")) return "skipped";
  return null;
}
const concurrentMode = (mode?: string) =>
  !!mode && /parallel|concurrent/i.test(mode);
function runtimeGraphState(
  moduleId: FactoryModuleId,
  graph: NonNullable<ResultLike["runtime_graph"]>,
  events: EventLike[],
) {
  const nodes = graph.nodes.filter(
    (node) => moduleForNodeId(node.id) === moduleId,
  );
  const ids = new Set(nodes.map((n) => n.id));
  const relevant = events
    .filter((e) => e.stage_id && ids.has(e.stage_id))
    .sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
  const states = new Map(nodes.map((n) => [n.id, n.status || "queued"]));
  const active = new Set(
    nodes.filter((n) => n.status === "running").map((n) => n.id),
  );
  let peak = active.size;
  const failedNodes = new Set(
    nodes.filter((n) => n.status === "failed").map((n) => n.id),
  );
  for (const event of relevant) {
    let state =
      nodeEventState(event.type) ||
      nodeEventState(String(event.payload?.status || ""));
    if (!event.stage_id || !state) continue;
    if (state === "failed") failedNodes.add(event.stage_id);
    if (state === "succeeded" && failedNodes.has(event.stage_id))
      state = "recovered";
    states.set(event.stage_id, state);
    if (state === "running") active.add(event.stage_id);
    else active.delete(event.stage_id);
    peak = Math.max(peak, active.size);
  }
  return {
    nodes,
    edges: graph.edges.filter((e) => ids.has(e.source) && ids.has(e.target)),
    states,
    peak,
    active: [...active],
    events: relevant,
  };
}

function RuntimeOrbitGraph({
  nodes,
  edges,
  states,
  peak,
  active,
  selected,
  onSelect,
  mode,
  title,
}: {
  nodes: RuntimeNode[];
  edges: RuntimeEdge[];
  states: Map<string, string>;
  peak: number;
  active: string[];
  selected: string | null;
  onSelect: (id: string) => void;
  mode?: string;
  title: string;
}) {
  const graphRef = useRef<HTMLDivElement>(null);
  const [availableWidth, setAvailableWidth] = useState(0);
  useEffect(() => {
    const element = graphRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) =>
      setAvailableWidth(Math.round(entry.contentRect.width)),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const compact = availableWidth > 0 && availableWidth < 560;
  const positions = new Map<string, { x: number; y: number }>();
  const parents = new Map<string, string[]>();
  edges.forEach((e) =>
    parents.set(e.target, [...(parents.get(e.target) || []), e.source]),
  );
  const depths = new Map<string, number>();
  const depthOf = (id: string, seen = new Set<string>()): number => {
    if (depths.has(id)) return depths.get(id)!;
    if (seen.has(id)) return 0;
    seen.add(id);
    const ps = parents.get(id) || [];
    const d = ps.length
      ? Math.max(...ps.map((p) => depthOf(p, new Set(seen)) + 1))
      : 0;
    depths.set(id, d);
    return d;
  };
  nodes.forEach((n) => depthOf(n.id));
  const levels = new Map<number, RuntimeNode[]>();
  nodes.forEach((n) =>
    levels.set(depths.get(n.id) || 0, [
      ...(levels.get(depths.get(n.id) || 0) || []),
      n,
    ]),
  );
  const widestLevel = Math.max(
    1,
    ...Array.from(levels.values(), (row) => row.length),
  );
  const canvasWidth = availableWidth || Math.max(600, 180 + widestLevel * 160);
  const nodeTop = 112,
    levelGap = 112;
  let levelTop = nodeTop;
  [...levels.entries()]
    .sort(([a], [b]) => a - b)
    .forEach(([, row]) => {
      const columns = Math.min(
        row.length,
        Math.max(1, Math.floor(canvasWidth / 160)),
      );
      row.forEach((node, index) => {
        const line = Math.floor(index / columns);
        const countInLine = Math.min(columns, row.length - line * columns);
        positions.set(node.id, {
          x:
            countInLine === 1
              ? canvasWidth / 2
              : (compact ? 80 : 90) +
                ((index % columns) * (canvasWidth - (compact ? 160 : 180))) /
                  (countInLine - 1),
          y: levelTop + line * levelGap,
        });
      });
      levelTop += Math.ceil(row.length / columns) * levelGap;
    });
  const joinY = levelTop;
  const canvasHeight = Math.max(340, joinY + 68);
  const incoming = new Set(edges.map((e) => e.target)),
    outgoing = new Set(edges.map((e) => e.source));
  const roots = nodes.filter((n) => !incoming.has(n.id)),
    sinks = nodes.filter((n) => !outgoing.has(n.id));
  const joins =
    nodes.length > 1
      ? sinks.map((n) => ({ source: n.id, target: "__join" }))
      : [];
  const paths = [
    ...edges,
    ...roots.map((n) => ({ source: "__root", target: n.id })),
    ...joins,
  ];
  const rootPos = { x: canvasWidth / 2, y: 30 },
    joinPos = { x: canvasWidth / 2, y: joinY };
  const point = (id: string) =>
    id === "__root"
      ? rootPos
      : id === "__join"
        ? joinPos
        : positions.get(id) || { x: 300, y: 130 };
  const stateColor = (s: string) =>
    s === "succeeded" || s === "recovered"
      ? "#91e2b4"
      : s === "running"
        ? "#72e5f2"
        : s === "failed"
          ? "#ff929b"
          : s === "waiting_for_input" || s === "waiting" || s === "inconclusive"
            ? "#ffd18a"
            : "#8290a6";
  const concurrent = peak > 1;
  return (
    <div
      ref={graphRef}
      className="fm-orbit-graph"
      role="region"
      tabIndex={0}
      aria-label="Connected runtime graph"
      style={
        {
          "--orbit-height": `${canvasHeight}px`,
          "--orbit-width": `${canvasWidth}px`,
        } as React.CSSProperties
      }
    >
      <div className="fm-orbit-canvas">
        <svg
          className="fm-orbit-lines"
          viewBox={`0 0 ${canvasWidth} ${canvasHeight}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="orbit-edge" x1="0" x2="1">
              <stop stopColor="#72e5f2" stopOpacity=".56" />
              <stop offset="1" stopColor="#b9acff" stopOpacity=".58" />
            </linearGradient>
          </defs>
          {[...paths].map((edge, i) => {
            const a = point(edge.source),
              b = point(edge.target);
            return (
              <path
                key={`${edge.source}-${edge.target}-${i}`}
                d={`M${a.x} ${a.y} C${a.x} ${(a.y + b.y) / 2},${b.x} ${(a.y + b.y) / 2},${b.x} ${b.y}`}
                className={`fm-orbit-edge ${states.get(edge.source) === "succeeded" ? "traversed" : ""}`}
              />
            );
          })}
          {nodes.map((n) => {
            const p = point(n.id);
            return (
              <ellipse
                key={`ring-${n.id}`}
                cx={p.x}
                cy={p.y}
                rx={compact ? 74 : 104}
                ry={compact ? 24 : 36}
                transform={`rotate(-16 ${p.x} ${p.y})`}
                className="fm-planet-orbit"
              />
            );
          })}
        </svg>
        <div
          className="fm-orbit-root"
          style={{
            left: `${(rootPos.x / canvasWidth) * 100}%`,
            top: `${(rootPos.y / canvasHeight) * 100}%`,
          }}
        >
          <span className="fm-planet-core">✦</span>
          <span>
            <b>{title} workflow</b>
            <small>
              {concurrent
                ? `${peak} tasks overlapped · ${active.length} active now`
                : concurrentMode(mode)
                  ? "Declared concurrent · overlap not observed"
                  : "Connected dependency graph"}
            </small>
          </span>
        </div>
        {nodes.map((n) => {
          const p = point(n.id),
            state = states.get(n.id) || n.status || "queued";
          return (
            <button
              key={n.id}
              type="button"
              aria-pressed={selected === n.id}
              aria-label={`${n.label}: ${statusLabel(state)}. Select runtime node.`}
              title={`${n.label} · ${statusLabel(state)}`}
              className={`fm-planet-node ${state} ${selected === n.id ? "selected" : ""}`}
              style={{
                left: `${(p.x / canvasWidth) * 100}%`,
                top: `${(p.y / canvasHeight) * 100}%`,
              }}
              onClick={() => onSelect(n.id)}
            >
              <i
                className="fm-planet"
                style={
                  { "--planet-color": stateColor(state) } as React.CSSProperties
                }
              >
                <b>
                  {state === "succeeded"
                    ? "✓"
                    : state === "recovered"
                      ? "↺"
                      : state === "failed"
                        ? "!"
                        : state === "running"
                          ? "◌"
                          : state === "waiting_for_input"
                            ? "Ⅱ"
                            : "·"}
                </b>
              </i>
              <span>
                <strong>{n.label}</strong>
                <small>{statusLabel(state)}</small>
              </span>
            </button>
          );
        })}
        {nodes.length > 1 && (
          <div
            className={`fm-orbit-join ${nodes.some((n) => states.get(n.id) === "failed") ? "failed" : ""}`}
            style={{
              left: `${(joinPos.x / canvasWidth) * 100}%`,
              top: `${(joinPos.y / canvasHeight) * 100}%`,
            }}
          >
            <b>◇</b>
            <span>Join / recorded outputs</span>
          </div>
        )}
        <div className="fm-orbit-mode">
          <span className={concurrent ? "parallel" : ""}>
            {concurrent
              ? "Observed concurrent execution"
              : concurrentMode(mode)
                ? "Declared concurrent · not observed"
                : "Recorded dependencies"}
          </span>
          <small>
            {nodes.length} runtime nodes · {edges.length} persisted edges
          </small>
        </div>
        {selected && nodes.find((n) => n.id === selected) && (
          <div className="fm-orbit-selection">
            <b>{nodes.find((n) => n.id === selected)?.label}</b>
            <small>
              {nodes.find((n) => n.id === selected)?.detail ||
                "Node state comes from the runtime graph and persisted node events."}
            </small>
          </div>
        )}
      </div>
    </div>
  );
}

export function ModuleDeck({
  run,
  onSelect,
  selected,
}: {
  run: RunLike | null;
  onSelect: (moduleId: string) => void;
  selected?: string;
}) {
  const activeIndex = run
    ? modules.findIndex((m) => aggregate(run, m) === "running")
    : -1;
  const recovered = !!run?.retry_of;
  const reachedIndex = run
    ? modules.findIndex((m) =>
        ["running", "failed", "waiting"].includes(aggregate(run, m)),
      )
    : -1;
  const lastComplete = run
    ? modules.reduce(
        (last, m, i) => (aggregate(run, m) === "succeeded" ? i : last),
        -1,
      )
    : -1;
  const reachedX =
    100 + Math.max(0, reachedIndex >= 0 ? reachedIndex : lastComplete) * 200;
  return (
    <section className="factory-deck" aria-label="Factory module graph">
      <div className="factory-deck-head">
        <div>
          <span className="fm-eyebrow">ORBITFORGE / FACTORY GRAPH</span>
          <h2>Six modules. One traceable decision.</h2>
          <p>
            Follow the evidence path from a configured mission to its release
            record.
          </p>
        </div>
        <div className="factory-deck-state">
          {run ? (
            <>
              <i className={`fm-state-dot ${run.status}`} />
              <span>{statusLabel(run.status)}</span>
              <code>
                {run.completed_stages} / {run.total_stages}{" "}
                {run.mode === "project_draft" ? "planned stages" : "stages"}
              </code>
            </>
          ) : (
            <>
              <i className="fm-state-dot idle" />
              <span>Factory ready</span>
            </>
          )}
        </div>
      </div>
      {recovered && (
        <div className="fm-recovery">
          <span>↺</span>
          <div>
            <b>
              {run?.status === "succeeded"
                ? "Recovered attempt"
                : "Retry attempt"}
            </b>
            <small>
              This run retries the frozen specification from{" "}
              <code>{run?.retry_of}</code>. Previous attempts remain immutable.
            </small>
          </div>
        </div>
      )}
      <div className="fm-legend">
        <span>
          <i className="legend-line complete" />
          Recorded path
        </span>
        <span>
          <i className="legend-line planned" />
          Planned path
        </span>
        <span className="fm-sequential">
          Dependency path · node events show task overlap
        </span>
      </div>
      <div className="fm-track-wrap">
        <svg
          className="fm-connectors"
          viewBox="0 0 1200 90"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="fm-path" x1="0" x2="1">
              <stop offset="0" stopColor="#72e5f2" stopOpacity=".85" />
              <stop offset="1" stopColor="#b9acff" stopOpacity=".8" />
            </linearGradient>
          </defs>
          <path className="fm-track-base" d="M100 46 H1100" />
          <path
            className="fm-track-progress"
            d={`M100 46 H${reachedX}`}
            stroke={
              run?.status === "failed"
                ? "#ff929b"
                : run?.status === "waiting_for_input"
                  ? "#ffd18a"
                  : "url(#fm-path)"
            }
          />
          {activeIndex >= 0 && (
            <circle className="fm-active-particle" r="4" fill="#a8f6fb">
              <animateMotion
                dur="1.6s"
                repeatCount="indefinite"
                path={`M${activeIndex === 0 ? 40 : 100 + (activeIndex - 1) * 200} 46 H${100 + activeIndex * 200}`}
              />
            </circle>
          )}
        </svg>
        <div className="fm-module-grid">
          {modules.map((m, index) => {
            const state = aggregate(run, m),
              chosen = selected === m.id;
            const done = m.stages.filter(
              (s) => stageStatus(run, s) === "succeeded",
            ).length;
            const failed = state === "failed";
            return (
              <button
                type="button"
                className={`fm-module ${state} ${chosen ? "selected" : ""}`}
                key={m.id}
                onClick={() => onSelect(m.id)}
                aria-pressed={chosen}
                aria-label={`${m.title}, ${statusLabel(state)}. Open module details.`}
              >
                <span className="fm-node-orbit">
                  <i className="fm-module-icon">{m.icon}</i>
                  <i className="fm-node-core" />
                </span>
                <span className="fm-module-number">
                  {m.number} <i />
                </span>
                <b className="fm-module-title">{m.title}</b>
                <small className="fm-module-subtitle">{m.subtitle}</small>
                <span className={`fm-module-status ${state}`}>
                  <i>
                    {failed
                      ? "!"
                      : state === "succeeded"
                        ? "✓"
                        : state === "waiting"
                          ? "Ⅱ"
                          : state === "running"
                            ? "◌"
                            : state === "idle"
                              ? "·"
                              : "○"}
                  </i>
                  {statusLabel(state)}
                </span>
                <span className="fm-module-progress">
                  {m.stages.length > 1
                    ? `${done}/${m.stages.length} steps`
                    : state === "succeeded"
                      ? "Output recorded"
                      : state === "idle"
                        ? "Ready when configured"
                        : state === "queued"
                          ? "Waiting on upstream"
                          : "Stage record"}
                </span>
                {state === "failed" && (
                  <span className="fm-failure-mark">Failure recorded</span>
                )}
                {activeIndex === index && (
                  <span className="fm-current-label">CURRENT STAGE</span>
                )}
              </button>
            );
          })}
        </div>
      </div>
      <div className="fm-deck-foot">
        <span>
          <b>
            {run?.mode === "project_draft"
              ? "PROJECT PREPARATION · NOT LAUNCHED"
              : run?.run_id
                ? `RUN ${run.run_id}`
                : "NO PROJECT SELECTED"}
          </b>
          {run?.updated_at && (
            <span> · UPDATED {formatTime(run.updated_at)}</span>
          )}
        </span>
        <span>
          Paths show data dependencies. Runtime advances one persisted stage at
          a time.
        </span>
      </div>
    </section>
  );
}

export function ModuleDetail({
  moduleId,
  run,
  result,
  events,
  onClose,
}: {
  moduleId: string;
  run: RunLike | null;
  result: ResultLike | null;
  events: EventLike[];
  onClose?: () => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const [motionPaused, setMotionPaused] = useState(false);
  const [selectedBranch, setSelectedBranch] = useState<number | null>(null);
  const [selectedRuntimeNode, setSelectedRuntimeNode] = useState<string | null>(
    null,
  );
  useEffect(() => {
    setSelectedBranch(null);
    setSelectedRuntimeNode(null);
  }, [moduleId, run?.run_id]);
  useEffect(() => {
    if (!onClose) return;
    const prior = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
      if (event.key === "Tab") {
        const pane = closeRef.current?.closest("aside");
        const items = pane?.querySelectorAll<HTMLElement>(
          'button,a[href],input,select,textarea,[tabindex="0"]',
        );
        if (!items?.length) return;
        const first = items[0],
          last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("keydown", key);
      document.body.style.overflow = previousOverflow;
      prior?.focus();
    };
  }, [Boolean(onClose)]);
  const module = modules.find((m) => m.id === moduleId);
  if (!module) return null;
  const state = aggregate(run, module),
    relevant = module.stages
      .map((id) => run?.stages.find((s) => s.id === id))
      .filter((x): x is ModuleStage => !!x);
  const scopedEvents = events.filter(
    (e) =>
      module.stages.includes(e.stage_id || "") ||
      (e.stage_id?.startsWith("node:") &&
        moduleForNodeId(e.stage_id) === module.id),
  );
  const models = result?.models || [],
    cards = result?.test_cards || [],
    release = result?.release,
    dataset = result?.dataset;
  const recordedGraph = result?.runtime_graph;
  const eventNodeIds = [
    ...new Set(
      scopedEvents
        .map((e) => e.stage_id)
        .filter((id): id is string => !!id && id.startsWith("node:")),
    ),
  ];
  const graphNodes: RuntimeNode[] = recordedGraph?.nodes?.length
    ? recordedGraph.nodes
    : eventNodeIds.map((id) => ({
        id,
        label:
          id.split(":").at(-1)?.split(".").at(-1)?.replaceAll("_", " ") || id,
        detail: scopedEvents.filter((e) => e.stage_id === id).at(-1)?.message,
      }));
  const graphEdges = recordedGraph?.edges || [];
  const runtime = runtimeGraphState(
    module.id,
    {
      nodes: graphNodes,
      edges: graphEdges,
      execution_mode: recordedGraph?.execution_mode,
    },
    scopedEvents,
  );
  const fallbackNodes: RuntimeNode[] = module.branches.map((label, index) => ({
    id: `${module.id}:branch:${index}`,
    label,
    detail: "Branch structure · no independent task execution asserted",
  }));
  const attentionStage = module.stages
    .map((id) => run?.stages.find((s) => s.id === id))
    .find(
      (s) =>
        s &&
        ["running", "failed", "waiting_for_input"].includes(s.status || ""),
    );
  const legacyStageNode: RuntimeNode[] =
    !runtime.nodes.length && attentionStage
      ? [
          {
            id: `stage:${attentionStage.id}`,
            label: attentionStage.name,
            status: attentionStage.status,
            detail: attentionStage.detail,
          },
        ]
      : [];
  const orbitNodes = runtime.nodes.length
    ? runtime.nodes
    : legacyStageNode.length
      ? [...legacyStageNode, ...fallbackNodes]
      : fallbackNodes;
  const orbitStates = runtime.nodes.length
    ? runtime.states
    : new Map(
        orbitNodes.map((node, index) => [
          node.id,
          node.status ||
            branchOutputState(
              module,
              index - legacyStageNode.length,
              result,
              events,
            ),
        ]),
      );
  const orbitEdges = runtime.edges.length
    ? runtime.edges
    : orbitNodes
        .filter((n) => n.parent && orbitNodes.some((p) => p.id === n.parent))
        .map((n) => ({ source: n.parent!, target: n.id }));
  return (
    <div
      className={onClose ? "fm-detail-backdrop" : "fm-detail-inline"}
      role={onClose ? "presentation" : undefined}
      onMouseDown={
        onClose
          ? (e) => {
              if (e.target === e.currentTarget) onClose();
            }
          : undefined
      }
    >
      <aside
        className={`fm-detail ${motionPaused ? "fm-motion-paused" : ""}`}
        role={onClose ? "dialog" : "region"}
        aria-modal={onClose ? true : undefined}
        aria-labelledby="fm-detail-title"
      >
        <div className="fm-detail-header">
          <div className="fm-detail-orbit">
            <span>{module.icon}</span>
          </div>
          <div className="fm-detail-heading">
            <span className="fm-eyebrow">MODULE {module.number} / FACTORY</span>
            <h2 id="fm-detail-title">{module.title}</h2>
            <p>{module.subtitle}</p>
          </div>
          <button
            className="fm-motion-control"
            type="button"
            aria-pressed={motionPaused}
            onClick={() => setMotionPaused((value) => !value)}
            aria-label={
              motionPaused
                ? "Resume workspace motion"
                : "Pause workspace motion"
            }
          >
            {motionPaused ? "▶ Resume motion" : "Ⅱ Pause motion"}
          </button>
          {onClose && (
            <button
              ref={closeRef}
              type="button"
              className="fm-close"
              onClick={onClose}
              aria-label="Close module details"
            >
              ×
            </button>
          )}
        </div>
        <div className="fm-detail-status">
          <span className={`fm-module-status ${state}`}>
            <i>
              {state === "failed"
                ? "!"
                : state === "succeeded"
                  ? "✓"
                  : state === "waiting"
                    ? "Ⅱ"
                    : state === "running"
                      ? "◌"
                      : "○"}
            </i>
            {statusLabel(state)}
          </span>
          <span className="fm-sequential">
            Dependency paths · overlap only from persisted node events
          </span>
        </div>
        <div className="fm-workspace-body">
          <div
            className="fm-branch-graph has-orbit"
            aria-label={`${module.title} branch graph`}
          >
            <div className="fm-graph-heading">
              <span>WORKFLOW CONSTELLATION</span>
              <small>Select a planet to inspect its work</small>
            </div>
            <RuntimeOrbitGraph
              title={module.title}
              nodes={orbitNodes}
              edges={orbitEdges}
              states={orbitStates}
              peak={runtime.peak}
              active={runtime.active}
              selected={selectedRuntimeNode}
              onSelect={setSelectedRuntimeNode}
              mode={
                runtime.nodes.length ? recordedGraph?.execution_mode : undefined
              }
            />
            <div className={`fm-branch-root ${state}`}>
              <b>{module.title}</b>
              <small>
                {module.stages.map((id) => stageDetail(run, id)).join(" → ")}
              </small>
            </div>
            <div className="fm-branch-stem" />
            <div className="fm-branch-list">
              {module.branches.map((label, i) => {
                const status = branchOutputState(module, i, result, events);
                return (
                  <button
                    type="button"
                    aria-pressed={selectedBranch === i}
                    className={`fm-branch ${status} ${selectedBranch === i ? "is-selected" : ""}`}
                    key={label}
                    onClick={() => setSelectedBranch(i)}
                  >
                    <span className="fm-branch-dot">
                      {status === "succeeded"
                        ? "✓"
                        : status === "failed"
                          ? "!"
                          : "·"}
                    </span>
                    <span>
                      <b>{label}</b>
                      <small>
                        {status === "queued"
                          ? "Planned output · awaiting persisted result"
                          : statusLabel(status) + " · recorded output"}
                      </small>
                    </span>
                    <em>{statusLabel(status)}</em>
                  </button>
                );
              })}
            </div>
            <div className="fm-merge-lines" aria-hidden="true" />
            <div className={`fm-merge-node ${state}`}>
              <span>◇</span>
              <div>
                <b>
                  {
                    (
                      {
                        planning: "Validated specification",
                        evidence: "Aligned evidence",
                        datasets: "Frozen dataset manifest",
                        training: "Comparable predictions",
                        testing: "Recorded test bundle",
                        release: "Versioned decision",
                      } as Record<string, string>
                    )[module.id]
                  }
                </b>
                <small>
                  {state === "succeeded"
                    ? "Output recorded; branch findings retained"
                    : state === "failed"
                      ? "Blocked by recorded failure"
                      : state === "waiting"
                        ? "Waiting for required input"
                        : "Branches meet here when this module completes"}
                </small>
              </div>
            </div>
            {selectedBranch !== null && (
              <div className="fm-node-selection" role="status">
                <b>{module.branches[selectedBranch]}</b>
                <p>
                  {module.id === "testing" && cards[selectedBranch]
                    ? cards[selectedBranch].detail
                    : module.id === "training" && models[selectedBranch]
                      ? `${models[selectedBranch].name} · ${models[selectedBranch].n_evaluation} shared evaluation rows · Brier ${models[selectedBranch].brier?.toFixed(4) ?? "unavailable"}`
                      : module.id === "release" && release
                        ? release.reason
                        : "This node represents a data path/output. Detailed module execution is recorded below; it is not an independently timed agent."}
                </p>
              </div>
            )}
            <small className="fm-branch-caption">
              Branch relationships describe work and outputs; they do not assert
              concurrent execution.
            </small>
          </div>
          <div
            className="fm-workspace-inspector"
            aria-label={`${module.title} records and findings`}
          >
            <div className="fm-detail-section">
              <span className="fm-eyebrow">PERSISTED STAGE RECORDS</span>
              {relevant.length ? (
                relevant.map((s) => (
                  <div
                    className={`fm-stage-record ${s.status || "queued"}`}
                    key={s.id}
                  >
                    <span className="fm-record-icon">
                      {s.status === "succeeded"
                        ? "✓"
                        : s.status === "failed"
                          ? "!"
                          : s.status === "running"
                            ? "◌"
                            : s.status === "waiting_for_input"
                              ? "Ⅱ"
                              : "·"}
                    </span>
                    <div>
                      <b>{s.name}</b>
                      <small>
                        <code>{s.id}</code> ·{" "}
                        {statusLabel(s.status || "queued")}
                      </small>
                      {s.detail && <p>{s.detail}</p>}
                      {s.status === "failed" && (
                        <p className="fm-error-copy">
                          {typeof s.error === "string"
                            ? s.error
                            : "Failure is recorded on this stage."}
                        </p>
                      )}
                    </div>
                    <time>{formatTime(s.finished_at || s.started_at)}</time>
                  </div>
                ))
              ) : (
                <p className="fm-empty">
                  No run stages have been persisted yet. Configure the mission
                  to create its plan.
                </p>
              )}
            </div>
            {module.id === "datasets" && dataset && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">FROZEN DATASET</span>
                <div className="fm-output-grid">
                  <div>
                    <b>{dataset.row_count ?? "—"}</b>
                    <small>ROWS</small>
                  </div>
                  <div>
                    <b>
                      {Object.values(dataset.split_counts || {}).reduce(
                        (a, b) => a + b,
                        0,
                      ) || "—"}
                    </b>
                    <small>SPLIT EXAMPLES</small>
                  </div>
                  <div className="fm-output-wide">
                    <b>{dataset.source_kind || "Source not available"}</b>
                    <small>
                      PROVENANCE · {dataset.sha256 || "checksum unavailable"}
                    </small>
                  </div>
                </div>
                <p className="fm-fineprint">
                  {dataset.limitations?.join(" · ") ||
                    "Dataset metadata comes from this run result."}
                </p>
              </div>
            )}
            {module.id === "training" && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">MEASURED CANDIDATES</span>
                {models.length ? (
                  models.map((m) => (
                    <div className="fm-output-row" key={m.id}>
                      <span>
                        <b>{m.name}</b>
                        <small>{m.n_evaluation} evaluation examples</small>
                      </span>
                      <span>
                        <small>BRIER</small>
                        <b>
                          {m.brier == null
                            ? "Not available"
                            : m.brier.toFixed(3)}
                        </b>
                      </span>
                      <span>
                        <small>ACCURACY</small>
                        <b>
                          {m.accuracy == null
                            ? "Not available"
                            : m.accuracy.toFixed(3)}
                        </b>
                      </span>
                    </div>
                  ))
                ) : (
                  <p className="fm-empty">
                    Candidate metrics are available after persisted model output
                    is written.
                  </p>
                )}
              </div>
            )}
            {module.id === "testing" && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">
                  TEST CARDS · RECORDED FINDINGS
                </span>
                {cards.length ? (
                  cards.map((c) => (
                    <div className={`fm-test-row ${c.status}`} key={c.id}>
                      <span className={`fm-test-symbol ${c.status}`}>
                        {c.status === "pass"
                          ? "✓"
                          : c.status === "fail"
                            ? "!"
                            : "·"}
                      </span>
                      <span>
                        <b>{c.name}</b>
                        <small>{c.detail}</small>
                        <code>{c.reproduction_command}</code>
                      </span>
                      <span className="fm-test-measure">
                        <b>
                          {c.value == null
                            ? "Not available"
                            : c.value.toFixed(3)}
                        </b>
                        <small>
                          {c.metric} · n={c.sample_count}
                        </small>
                      </span>
                    </div>
                  ))
                ) : (
                  <p className="fm-empty">
                    Measured blind spot checks appear when verification output
                    is persisted.
                  </p>
                )}
              </div>
            )}
            {module.id === "release" && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">RELEASE DECISION</span>
                {release ? (
                  <>
                    <div className={`fm-release-decision ${release.decision}`}>
                      {release.decision.replaceAll("_", " ")}
                    </div>
                    <p>{release.reason}</p>
                    <div className="fm-gates">
                      {release.gates.map((g) => (
                        <div key={g.name}>
                          <i className={g.status}>
                            {g.status === "pass"
                              ? "✓"
                              : g.status === "fail"
                                ? "!"
                                : "·"}
                          </i>
                          <span>
                            <b>{g.name}</b>
                            <small>{g.detail}</small>
                          </span>
                          <em>{g.status}</em>
                        </div>
                      ))}
                    </div>
                    <p className="fm-fineprint">
                      {release.limitations.join(" · ")}
                    </p>
                  </>
                ) : (
                  <p className="fm-empty">
                    No release decision is available until the pipeline writes a
                    result.
                  </p>
                )}
              </div>
            )}
            {module.id === "planning" && run?.run_id && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">RUN CONTEXT</span>
                <div className="fm-output-grid">
                  <div className="fm-output-wide">
                    <b>{run.run_id}</b>
                    <small>RUN IDENTIFIER</small>
                  </div>
                  <div>
                    <b>{run.mode || "—"}</b>
                    <small>EXECUTION MODE</small>
                  </div>
                  <div>
                    <b>
                      {run.retry_of
                        ? run.status === "succeeded"
                          ? "Recovered attempt"
                          : "Retry attempt"
                        : "Initial attempt"}
                    </b>
                    <small>ATTEMPT LINEAGE</small>
                  </div>
                </div>
              </div>
            )}
            {module.id === "evidence" && (
              <div className="fm-detail-section">
                <span className="fm-eyebrow">EVIDENCE COLLECTION</span>
                {scopedEvents.length ? (
                  scopedEvents.map((e) => (
                    <div className="fm-event" key={e.seq}>
                      <code>#{String(e.seq || 0).padStart(3, "0")}</code>
                      <span>{e.message || e.type || "Stage event"}</span>
                      <time>{formatTime(e.emitted_at)}</time>
                    </div>
                  ))
                ) : (
                  <p className="fm-empty">
                    Evidence events are shown here after the worker persists
                    them.
                  </p>
                )}
              </div>
            )}
            {module.id !== "evidence" &&
              scopedEvents.some((e) => e.stage_id?.startsWith("node:")) && (
                <div className="fm-detail-section">
                  <span className="fm-eyebrow">
                    NODE EVENT HISTORY / PERSISTED
                  </span>
                  {scopedEvents
                    .filter((e) => e.stage_id?.startsWith("node:"))
                    .slice(-16)
                    .reverse()
                    .map((e) => (
                      <div
                        className={`fm-event ${nodeEventState(e.type) || ""}`}
                        key={`${e.run_id || run?.run_id}:${e.seq}`}
                      >
                        <code>#{String(e.seq || 0).padStart(3, "0")}</code>
                        <span>
                          <b>{e.stage_id?.split(":").at(-1)}</b>
                          <small>{e.message || e.type || "Node event"}</small>
                        </span>
                        <time>{formatTime(e.emitted_at)}</time>
                      </div>
                    ))}
                </div>
              )}
            {state === "failed" && (
              <div className="fm-inline-error">
                <b>Recorded failure</b>
                <p>{fault(run, module)}</p>
              </div>
            )}
            {run?.retry_of && (
              <div className="fm-recovered-note">
                <b>Retry lineage retained</b>
                <span>
                  Prior run: <code>{run.retry_of}</code>. This module displays
                  the current attempt's persisted records.
                </span>
              </div>
            )}
          </div>
        </div>
        <div className="fm-detail-footer">
          <span>DATA SHAPE IS NOT A CLAIM OF OPERATIONAL READINESS</span>
          {onClose && (
            <button type="button" onClick={onClose}>
              Close details
            </button>
          )}
        </div>
      </aside>
    </div>
  );
}
