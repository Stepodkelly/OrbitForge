import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import { RoadRunReport } from "./RoadRunReport";
import { FactoryHome } from "./FactoryHome";
import { useModuleReplay } from "./ModuleReplay";
import { ModuleDeck, ModuleDetail, type RouteComparison } from "./FactoryModules";
import CoordinatorPanel from "./CoordinatorPanel";
import GeographicEvidence from "./GeographicEvidence";
import SpaceBackdrop from "./SpaceBackdrop";
import LabelReview from "./LabelReview";
import {
  projectWorkflow,
  trainedRoadRecipe,
  isRoadRecipe,
  type Project,
  type MissionSpec,
} from "./project-contract";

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
  dependencies?: string[];
  status?: string;
  detail?: string;
  started_at?: string | null;
  finished_at?: string | null;
};
type Spec = MissionSpec;

type Plan = {
  plan_id: string;
  spec: Spec;
  stages: Stage[];
  mode: string;
  limitations: string[];
};
type Run = {
  run_id: string;
  project_id?: string;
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
  route_comparison?: RouteComparison | null;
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
    development_brier?: number;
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
    operational_decision?: string;
    operational_reason?: string;
    evaluation_confusion?: {
      water_recall: number | null;
      nonwater_recall: number | null;
      true_positive: number;
      false_positive: number;
      true_negative: number;
      false_negative: number;
    };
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
  synthesis?: {
    status: string;
    mode: string;
    summary?: string;
    detail?: string;
    cited_card_ids?: string[];
    unresolved?: string[];
    recommended_next_action?: string;
  };
  repairs?: { action?: string; detail?: string; [key: string]: unknown }[];
  device?: {
    backend?: string;
    actual_device?: string;
    gradient_epochs?: number | null;
    detail?: string;
  };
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
const candidateChoices = [
  ["frequency-baseline", "Frequency baseline"],
  ["logistic-challenger", "Logistic"],
  ["random-forest", "Random forest"],
  ["gradient-boosting", "Gradient boosting"],
  ["neural-mlp", "Neural MLP"],
];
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
const runUrl = (id?: string, projectId?: string) => {
  const path = projectId ? "/projects/" + encodeURIComponent(projectId) : "/";
  const current = new URL(window.location.href);
  if (current.pathname === path && current.searchParams.get("run") === id)
    return;
  window.history.replaceState(
    {},
    "",
    path + (id ? "?run=" + encodeURIComponent(id) : ""),
  );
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
function recoveryDescription(record: Record<string, unknown>) {
  const action = String(record.action || record.type || "Recorded action");
  const subject = String(record.model_id || record.asset || "");
  if (action === "bounded_retrain_and_retest")
    return `${record.accepted ? "Accepted the retrained candidate." : "Kept the original candidate."} ${record.decision_reason || ""}`.trim();
  if (action === "branch_diagnostic")
    return "Expanded a measured diagnostic into a narrower slice; training data and model stayed unchanged.";
  if (action === "retry_with_capped_iteration_budget")
    return `${subject}: retried training with ${record.to} iterations. ${record.validated ? "Convergence and predictions verified." : "Validation did not pass."}`;
  if (action === "discard_failed_optional_candidate")
    return `${subject}: isolated a failed optional candidate. ${record.reason || ""}`;
  return `${subject ? subject + ": " : ""}${action.replaceAll("_", " ")}${record.attempts ? ` · ${record.attempts} attempts` : ""}${record.reason ? ` · ${record.reason}` : ""}`;
}
function App() {
  const [health, setHealth] = useState<"checking" | "online" | "offline">(
    "checking",
  );
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<
    "surface-water" | "canopy-stress" | "custom-csv" | "flood-benchmark"
  >("surface-water");
  const [name, setName] = useState("Surface water · pilot replay");
  const [brief, setBrief] = useState(
    "Estimate surface water across the pilot area using the evidence available at the selected issue time.",
  );
  const [seed, setSeed] = useState(42);
  const [sampleCount, setSampleCount] = useState(480);
  const [issueTime, setIssueTime] = useState(initialTime());
  const [stress, setStress] = useState<Spec["stress"]>("none");
  const [useAI, setUseAI] = useState(false);
  const [modelIds, setModelIds] = useState<string[]>(
    candidateChoices.map(([id]) => id),
  );
  const [neuralBackend, setNeuralBackend] = useState<"sklearn" | "torch">(
    "sklearn",
  );
  const [device, setDevice] = useState<"auto" | "cpu" | "mps" | "cuda">("auto");
  const [neuralEpochs, setNeuralEpochs] = useState(80);
  const [proposal, setProposal] = useState<{
    recipe_id: Exclude<Spec["recipe_id"], "amboseli-road-exposure" | typeof trainedRoadRecipe>;
    model_ids: string[];
    rationale: string;
    mode: string;
    information_needed: string[];
    unsupported_requirements: string[];
  } | null>(null);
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

  const [project, setProject] = useState<Project | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [previewId, setPreviewId] = useState("");
  const [previewResult, setPreviewResult] = useState<Result | null>(null);
  const [previewSnapshot, setPreviewSnapshot] = useState<Run | null>(null);
  const [previewEvents, setPreviewEvents] = useState<Event[]>([]);
  const [selectedModule, setSelectedModule] = useState("planning");
  const [editing, setEditing] = useState(false);
  const recipe = recipes.find((r) => r.id === selected);
  useEffect(() => {
    Promise.all([
      request<{ status: string; worker: string }>("/health"),
      request<{ recipes: Recipe[] }>("/recipes"),
      request<{ runs: Run[] }>("/runs"),
      request<{ projects: Project[] }>("/projects?workspace_only=true"),
    ])
      .then(([h, rr, rs, ps]) => {
        setHealth(
          h.status === "ok" && h.worker === "running" ? "online" : "offline",
        );
        setRecipes(rr.recipes);
        setRuns(rs.runs);
        setProjects(ps.projects);
        setPreviewId(ps.projects[0]?.project_id || "");
        void readLocation();
      })
      .catch((e) => {
        setHealth("offline");
        setError(e.message);
      });
    const pop = () => {
      void readLocation();
    };
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);
  useEffect(() => {
    if (!project) return;
    let alive = true;
    const refresh = () =>
      request<Project>("/projects/" + project.project_id)
        .then((p) => {
          if (alive) setProject(p);
        })
        .catch((e) => {
          if (alive) setError(e.message);
        });
    const timer = window.setInterval(refresh, 1500);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [project?.project_id]);
  useEffect(() => {
    if (project) return;
    let alive = true;
    const update = () =>
      request<{ projects: Project[] }>("/projects?workspace_only=true")
        .then((data) => {
          if (alive) {
            setProjects(data.projects);
            setPreviewId((id) =>
              data.projects.some((p) => p.project_id === id)
                ? id
                : data.projects[0]?.project_id || "",
            );
          }
        })
        .catch((e) => {
          if (alive) setError(e.message);
        });
    const timer = window.setInterval(update, 1500);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [project?.project_id]);
  const preview = projects.find((p) => p.project_id === previewId) || null;
  const previewRun =
    preview?.runs.find((r) => r.run_id === preview.latest_run_id) ||
    preview?.runs[0];
  const followed = project ? activeRun : previewRun;
  const inProject = !!project;
  useEffect(() => {
    const putEvents = inProject ? setEvents : setPreviewEvents;
    const putResult = inProject ? setResult : setPreviewResult;
    const putRun = inProject ? setActiveRun : setPreviewSnapshot;
    putEvents([]);
    putResult(null);
    if (!followed) return;
    const path = "/runs/" + encodeURIComponent(followed.run_id);
    let alive = true;
    let after = 0;
    let timer: number | undefined;
    if (inProject)
      runUrl(followed.run_id, followed.project_id || project?.project_id);
    const refresh = async () => {
      try {
        const snapshot = await request<Run>(path);
        const batch =
          snapshot.last_event_seq > after
            ? (
                await request<{ events: Event[] }>(
                  path + "/events?after=" + after,
                )
              ).events
            : [];
        if (!alive) return;
        if (batch.length) {
          after = batch[batch.length - 1].seq;
          putEvents((old) => old.concat(batch));
        }
        putRun(snapshot);
        if (snapshot.result_available) {
          const output = await request<Result>(path + "/results");
          if (!alive) return;
          putResult(output);
        }
        if (["succeeded", "failed"].includes(snapshot.status)) {
          if (inProject)
            request<{ runs: Run[] }>("/runs")
              .then((x) => {
                if (alive) {
                  setRuns(x.runs);
                  void refreshProjects();
                }
              })
              .catch(() => {});
          return;
        }
      } catch (e) {
        if (alive) setError(`Run refresh failed: ${(e as Error).message}`);
      }
      if (alive) timer = window.setTimeout(refresh, 350);
    };
    void refresh();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [followed?.run_id, inProject]);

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
      ...(selected === "flood-benchmark"
        ? {
            model_ids: modelIds,
            use_ai: useAI,
            neural_backend: neuralBackend,
            neural_epochs: neuralEpochs,
            device,
          }
        : {}),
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
      useAI,
      neuralBackend,
      neuralEpochs,
      device,
      modelIds,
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
    (selected !== "flood-benchmark" || modelIds.length >= 2) &&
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
      openRun(run);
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
      if (project) {
        const p = await request<Project>(
          "/projects/" + project.project_id + "/configure",
          { method: "POST", body: JSON.stringify(spec) },
        );
        setProject(p);
      }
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
  async function interpretBrief(live: boolean) {
    setBusy(true);
    setError("");
    try {
      const p = await request<NonNullable<typeof proposal>>(
        project ? `/projects/${project.project_id}/interpret` : "/interpret",
        {
          method: "POST",
          body: JSON.stringify({ brief, live, dataset_available: !!dataset }),
        },
      );
      setProposal(p);
      if (project)
        setProject(await request<Project>(`/projects/${project.project_id}`));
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
        body: JSON.stringify(
          project
            ? { project_id: project.project_id }
            : { plan_id: plan.plan_id },
        ),
      });
      openRun(run);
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
      openRun(run);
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
    setEditing(false);
    if (run.project_id && run.project_id !== project?.project_id)
      request<Project>("/projects/" + run.project_id)
        .then((p) => adoptProject(p, true))
        .catch((e) => setError(e.message));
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

  async function refreshProjects() {
    const data = await request<{ projects: Project[] }>(
      "/projects?workspace_only=true",
    );
    setProjects(data.projects);
  }
  function hydrate(p: Project) {
    const s = p.spec as Partial<Spec> | null;
    setName(s?.name || p.name);
    setBrief(s?.brief || p.brief);
    if (s?.recipe_id !== trainedRoadRecipe && s?.recipe_id !== "amboseli-road-exposure")
      setSelected(s?.recipe_id || "surface-water");
    setSeed(s?.seed ?? 42);
    setSampleCount(s?.sample_count ?? 480);
    setStress(s?.stress || "none");
    setUseAI(s?.use_ai || false);
    setModelIds(s?.model_ids || candidateChoices.map(([id]) => id));
    setNeuralBackend(s?.neural_backend || "sklearn");
    setNeuralEpochs(s?.neural_epochs || 80);
    setDevice(s?.device || "auto");
    setProposal(null);
    const t = new Date(s?.issue_time || "2026-01-20T00:00:00Z");
    setIssueTime(
      new Date(t.getTime() - t.getTimezoneOffset() * 60000)
        .toISOString()
        .slice(0, 16),
    );
    setTarget(s?.target_column || "");
    setFeatures(s?.feature_columns || []);
    setDataset(null);
    if (s?.dataset_id)
      request<{
        dataset_id: string;
        name: string;
        row_count: number;
        columns: string[];
      }>("/datasets/" + s.dataset_id)
        .then(setDataset)
        .catch((e) => setError(e.message));
  }
  function adoptProject(p: Project, hydrateForm = true) {
    setProject(p);
    if (hydrateForm) hydrate(p);
  }
  async function openProject(p: Project, runId?: string, push = true) {
    setPreviewId(p.project_id);
    if (push)
      window.history.pushState(
        {},
        "",
        "/projects/" + p.project_id + (runId ? "?run=" + runId : ""),
      );
    adoptProject(p);
    const r =
      p.runs.find((r) => r.run_id === runId) ||
      p.runs.find((r) => r.run_id === p.latest_run_id) ||
      p.runs[0];
    setActiveRun(r || null);
    setResult(null);
    setEvents([]);
    setSelectedCell(null);
    setSelectedModule("planning");
    setEditing(!r && !!p.spec);
    window.scrollTo(0, 0);
  }
  async function readLocation() {
    const url = new URL(window.location.href);
    const id = url.pathname.match(/^\/projects\/([^/]+)/)?.[1];
    const runId = url.searchParams.get("run");
    try {
      if (id) {
        await openProject(
          await request<Project>("/projects/" + encodeURIComponent(id)),
          runId || undefined,
          false,
        );
        const module = url.searchParams.get("module");
        if (
          module &&
          [
            "planning",
            "evidence",
            "datasets",
            "training",
            "testing",
            "release",
          ].includes(module)
        ) {
          setSelectedModule(module);
          requestAnimationFrame(() =>
            document.getElementById("project-workflow")?.scrollIntoView(),
          );
        }
      } else if (runId) {
        const r = await request<Run>("/runs/" + encodeURIComponent(runId));
        if (r.project_id)
          await openProject(
            await request<Project>("/projects/" + r.project_id),
            r.run_id,
            false,
          );
        else openRun(r);
      } else {
        setProject(null);
        setActiveRun(null);
        setResult(null);
        void refreshProjects();
      }
    } catch (e) {
      setError((e as Error).message);
    }
  }
  function goFactory() {
    window.history.pushState({}, "", "/");
    setProject(null);
    setActiveRun(null);
    setResult(null);
    setEvents([]);
    setEditing(false);
    void refreshProjects();
    window.scrollTo(0, 0);
  }
  async function createProject(projectName: string, projectBrief: string) {
    setBusy(true);
    setError("");
    try {
      const p = await request<Project>("/projects", {
        method: "POST",
        body: JSON.stringify({ name: projectName, brief: projectBrief }),
      });
      await refreshProjects();
      await openProject(p);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function launchRoadAssessment(trained: boolean) {
    setBusy(true);
    setError("");
    try {
      const launch = await request<{ project_id: string; run_id: string }>(trained ? "/workflows/amboseli-trained/runs" : "/workflows/amboseli/runs", { method: "POST" });
      const workspace = await request<Project>("/projects/" + encodeURIComponent(launch.project_id));
      await openProject(workspace, launch.run_id);
      setSelectedModule(trained ? "training" : "testing");
      void refreshProjects();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const onProjectUpdated = (p: Project) => {
    adoptProject(p);
    if (!activeRun && p.spec) setEditing(true);
    void refreshProjects();
  };
  const configure = () => {
    setEditing(true);
    window.setTimeout(
      () =>
        document
          .getElementById("mission-brief")
          ?.scrollIntoView({ behavior: "smooth" }),
      30,
    );
  };
  const selectModule = (id: string) => {
    setSelectedModule(id);
    setSelectedStage(
      (
        {
          planning: "spec",
          evidence: "ingest",
          datasets: "dataset",
          training: "train",
          testing: "verify",
          release: "release",
        } as Record<string, string>
      )[id] || "spec",
    );
  };

  const composer = (
    <section className="command-section" id="mission-brief">
      <div className="command-title">
        <span className="command-icon">⌘</span>
        <div>
          <span className="eyebrow">MISSION BRIEF</span>
          <h2>Define a mission</h2>
          <p>
            Review the request and its normalized specification before starting
            a run.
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
            onChange={(e) => {
              setSelected(e.target.value as typeof selected);
              if (e.target.value === "flood-benchmark") {
                setSampleCount(1200);
              }
            }}
          >
            {recipes.length ? (
              recipes.filter((r) => !isRoadRecipe(r.id)).map((r) => (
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
            <option value="sensor_dropout">
              {selected === "flood-benchmark"
                ? "Controlled radar dropout · test and repair"
                : "Sensor dropout (fixture)"}
            </option>
            <option value="degraded_candidate">Degraded candidate</option>
          </select>
          {selected === "flood-benchmark" && stress === "sensor_dropout" && (
            <small>
              On development data, any increase in Brier loss after hiding an
              optional radar feature triggers a repair investigation.
            </small>
          )}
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
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              className="button secondary"
              type="button"
              disabled={busy || brief.trim().length < 3}
              onClick={() => interpretBrief(true)}
            >
              Ask AI coordinator
            </button>
            <button
              className="button secondary"
              type="button"
              disabled={busy || brief.trim().length < 3}
              onClick={() => interpretBrief(false)}
            >
              Use local recipe rules
            </button>
          </div>
          {proposal && (
            <div className="plan-preview">
              <b>
                {proposal.mode.replaceAll("_", " ")} · proposed{" "}
                {proposal.recipe_id}
              </b>
              <p>{proposal.rationale}</p>
              <small>Candidate proposal: {proposal.model_ids.join(", ")}</small>
              {[
                ...proposal.information_needed,
                ...proposal.unsupported_requirements,
              ].map((s, i) => (
                <p key={i}>⚠ {s}</p>
              ))}
              <button
                type="button"
                className="button secondary"
                onClick={() => {
                  setSelected(proposal.recipe_id);
                  setModelIds(proposal.model_ids);
                  setSampleCount(1200);
                }}
              >
                Apply recipe to draft
              </button>
              <small>
                Review the draft below before launch. Unsupported requests are
                not executed.
              </small>
            </div>
          )}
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
          Sample count{" "}
          <span className="optional">
            {selected === "flood-benchmark" ? "REAL PIXELS" : "FIXTURE"}
          </span>
          <input
            type="number"
            value={sampleCount}
            min={120}
            max={2000}
            disabled={selected === "custom-csv"}
            onChange={(e) => setSampleCount(Number(e.target.value))}
          />
        </label>
        {selected === "flood-benchmark" && (
          <div className="csv-config">
            <b>Sen1Floods11 · public radar benchmark</b>
            <p>
              Downloads a bounded set of real radar / hand-label GeoTIFF pairs.
              Events stay disjoint between training, development and final
              evaluation. Choose up to five candidates, including a neural
              network. Development scores determine which candidate advances.
            </p>
            <div className="column-selects">
              <label className="field">
                Neural backend
                <select
                  value={neuralBackend}
                  onChange={(e) =>
                    setNeuralBackend(e.target.value as typeof neuralBackend)
                  }
                >
                  <option value="sklearn">CPU neural MLP</option>
                  <option value="torch">PyTorch gradient training</option>
                </select>
              </label>
              <label className="field">
                Compute device
                <select
                  value={device}
                  disabled={neuralBackend !== "torch"}
                  onChange={(e) => setDevice(e.target.value as typeof device)}
                >
                  <option value="auto">Auto-detect available device</option>
                  <option value="cpu">CPU</option>
                  <option value="mps">Apple GPU (MPS)</option>
                  <option value="cuda">NVIDIA GPU (CUDA)</option>
                </select>
              </label>
              <label className="field">
                Neural epochs
                <input
                  type="number"
                  min={10}
                  max={200}
                  value={neuralEpochs}
                  onChange={(e) => setNeuralEpochs(Number(e.target.value))}
                />
              </label>
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <input
                type="checkbox"
                checked={useAI}
                onChange={(e) => setUseAI(e.target.checked)}
              />
              Enable live small-model investigation team + larger coordinator
              synthesis
            </label>
            <small>
              Up to six worker calls and two coordinator calls per benchmark
              run. Shisa workers propose training and diagnostic choices. The
              OpenAI lead reviews them. Model connections are configured on the
              server.
            </small>
          </div>
        )}
        <label className="field">
          {selected === "flood-benchmark"
            ? "Reference time (metadata only)"
            : "Issue time"}
          <input
            type="datetime-local"
            value={issueTime}
            onChange={(e) => setIssueTime(e.target.value)}
          />
          {selected === "flood-benchmark" && (
            <small>
              Retrospective benchmark; this does not filter source/label
              availability. Acquisition dates are recorded in the source
              manifest.
            </small>
          )}
        </label>
        {selected === "flood-benchmark" && (
          <fieldset className="csv-config">
            <legend>
              Candidate workbench · baseline + at least one challenger
            </legend>
            <div className="feature-checks">
              {candidateChoices.map(([id, label]) => (
                <label key={id}>
                  <input
                    type="checkbox"
                    checked={modelIds.includes(id)}
                    disabled={id === "frequency-baseline"}
                    onChange={(e) =>
                      setModelIds(
                        e.target.checked
                          ? [...modelIds, id]
                          : modelIds.filter((m) => m !== id),
                      )
                    }
                  />
                  {label}
                </label>
              ))}
            </div>
            <small>
              Fits use a pool of at most three concurrent tasks. Winner
              selection uses development data; final evaluation does not tune
              the candidates.
            </small>
          </fieldset>
        )}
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
                  <span className="tiny-check">✓</span> {dataset.row_count} rows
                  received · {dataset.columns.length} columns · dataset{" "}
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
                      FEATURE COLUMNS · MAX 12 · FIRST SELECTED IS REQUIRED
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
                <LabelReview datasetId={dataset.dataset_id} />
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
                : selected === "flood-benchmark"
                  ? "Real public hand labels and georeferenced radar; benchmark and operational releases are evaluated separately."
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
            <button onClick={() => setError("")} aria-label="Dismiss error">
              ×
            </button>
          </div>
        )}
        {plan && (
          <div className="plan-preview">
            <div className="plan-head">
              <div>
                <span className="eyebrow">PLAN PREVIEW · NO RUN STARTED</span>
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
  );
  const trainedRoadRun = activeRun?.spec.recipe_id === trainedRoadRecipe;
  const isRoadRun = isRoadRecipe(activeRun?.spec.recipe_id);
  const roadReleased = isRoadRun && activeRun?.status === "succeeded" && result?.release.decision === "road_exposure_released";
  const animalAppUrl = roadReleased && project
    ? "http://127.0.0.1:5174/?" + new URLSearchParams({ factoryRun: activeRun.run_id, factoryProject: project.project_id })
    : null;
  const runReport = activeRun && isRoadRun ? (
    <RoadRunReport run={activeRun} result={result} />
  ) : activeRun ? (
    <main className="workspace" id="run-report">
      <div className="workspace-head">
        <div>
          <div className="eyebrow">
            <span className="eyebrow-dot" /> MISSION RUN /{" "}
            {activeRun.mode.replaceAll("_", " ").toUpperCase()}
          </div>
          <h2>Run · {activeRun.spec.name}</h2>
          <p>{activeRun.spec.brief}</p>
        </div>
        <div className="run-head-right">
          <div className="run-id">
            RUN <code>{activeRun.run_id}</code>
            <button
              className="copy-btn"
              aria-label="Copy run ID"
              onClick={() => navigator.clipboard?.writeText(activeRun.run_id)}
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
          {activeRun.mode === "public_benchmark"
            ? "Sen1Floods11 · public radar and hand labels"
            : activeRun.mode === "user_dataset"
              ? "Uploaded dataset · see label review"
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
        <section className="panel evidence-panel">
          <PanelTitle
            kicker="EVIDENCE WORKSPACE"
            title="Dataset evidence"
            trailing={result ? `${result.cells.length} CELLS` : "AWAITING DATA"}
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
          {result?.dataset.source_kind === "public_benchmark" ? (
            <GeographicEvidence
              cells={result.cells}
              layer={layer}
              onSelect={setSelectedCell}
              runId={activeRun.run_id}
              artifacts={result.artifacts}
            />
          ) : (
            <EvidenceGrid
              cells={result?.cells || []}
              layer={layer}
              selected={selectedCell}
              onSelect={setSelectedCell}
            />
          )}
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
              {result?.dataset.source_kind === "public_benchmark"
                ? "Real geographic samples + GeoTIFF outputs"
                : "Schematic grid · not a basemap"}
            </span>
          </div>
          <div className="issued-control">
            <span>
              {result?.dataset.source_kind === "public_benchmark"
                ? "REFERENCE TIME"
                : "ISSUE TIME"}
            </span>
            <div className="time-track">
              <span />
              <b>{date(activeRun.spec.issue_time)}</b>
            </div>
            <span className="mono">
              {result?.dataset.source_kind === "public_benchmark"
                ? "RETROSPECTIVE BENCHMARK"
                : "FIXTURE REPLAY"}
            </span>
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
                {node.detail || `Stage ${node.name} in the persisted pipeline.`}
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
                    ?.dependencies?.join(", ") || "See run graph"}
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
                <span className="eyebrow">
                  {m.id === result.release.model_id
                    ? "SELECTED ON DEVELOPMENT"
                    : "CANDIDATE MODEL"}
                </span>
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
                <p>
                  {m.development_brier != null
                    ? `Development Brier ${metric(m.development_brier)} · `
                    : ""}
                  {m.n_evaluation} evaluation examples
                </p>
                <a
                  href={`${API}/runs/${encodeURIComponent(activeRun.run_id)}/artifacts/${encodeURIComponent(m.artifact)}`}
                  download
                >
                  Model artifact ↗
                </a>
              </article>
            ))}
          </div>
          {result.device && (
            <div className="panel" style={{ padding: 20, marginBottom: 18 }}>
              <span className="eyebrow">ACTUAL NEURAL COMPUTE</span>
              <p>
                {result.device.backend} ·{" "}
                {result.device.actual_device || "unavailable"} ·{" "}
                {result.device.gradient_epochs ?? "unreported"} gradient epochs
              </p>
              <small>{result.device.detail}</small>
            </div>
          )}
          {result.synthesis && (
            <div className="panel" style={{ padding: 20, marginBottom: 18 }}>
              <span className="eyebrow">
                COORDINATOR SYNTHESIS · {result.synthesis.status}
              </span>
              <p>{result.synthesis.summary || result.synthesis.detail}</p>
              {result.synthesis.cited_card_ids?.length ? (
                <small>
                  Advisory model text. Computed cards remain authoritative.
                  Evidence: {result.synthesis.cited_card_ids.join(", ")}
                </small>
              ) : null}
              {result.synthesis.unresolved?.map((s, i) => (
                <p key={i}>⚠ {s}</p>
              ))}
              <p>{result.synthesis.recommended_next_action}</p>
            </div>
          )}
          {!!result.repairs?.length && (
            <div className="panel" style={{ padding: 20, marginBottom: 18 }}>
              <span className="eyebrow">INVESTIGATION & RECOVERY HISTORY</span>
              {result.repairs.map((r, i) => (
                <p key={i}>{recoveryDescription(r)}</p>
              ))}
            </div>
          )}
          <div className="test-grid">
            {result.test_cards.map((t) => (
              <article className="panel test-card" key={t.id}>
                <span className={`test-status ${t.status}`}>{t.status}</span>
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
              <small>Scope: {result.release.scope.replaceAll("_", " ")}</small>
              {result.release.operational_decision && (
                <p>
                  <b>
                    Operational release:{" "}
                    {result.release.operational_decision.replaceAll("_", " ")}
                  </b>
                  <br />
                  {result.release.operational_reason}
                </p>
              )}
              {result.release.evaluation_confusion && (
                <p>
                  Water recall:{" "}
                  {metric(result.release.evaluation_confusion.water_recall)} ·
                  Non-water recall:{" "}
                  {metric(result.release.evaluation_confusion.nonwater_recall)}
                  <br />
                  <small>
                    Evaluation counts:{" "}
                    {result.release.evaluation_confusion.true_positive} true
                    water, {result.release.evaluation_confusion.false_negative}{" "}
                    missed water,{" "}
                    {result.release.evaluation_confusion.false_positive} false
                    water.
                  </small>
                </p>
              )}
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
          <button className="button primary" disabled={busy} onClick={retry}>
            {busy ? "Retrying…" : "Retry as new run"}
          </button>
        </div>
      )}
      <footer className="workspace-footer">
        <span>ORBITFORGE / PROJECT</span>
        <button className="text-action" onClick={goFactory}>
          ← Factory home
        </button>
        <span>ENGINEERING EVIDENCE</span>
      </footer>
    </main>
  ) : null;
  const workflowRun = projectWorkflow(project, activeRun);
  const playback = useModuleReplay(trainedRoadRun ? "trained-road-journey" : selectedModule, workflowRun, events);
  const visibleModule = playback.visibleModule || selectedModule;
  const requiredPending =
    project?.requests.filter((r) => r.status === "pending" && r.required) || [];
  return (
    <div className="app-shell">
      <SpaceBackdrop />
      <header className="topbar">
        <a
          className="brand"
          href="/"
          onClick={(e) => {
            e.preventDefault();
            goFactory();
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
            className={!project ? "nav-link active" : "nav-link"}
            onClick={goFactory}
          >
            Factory
          </button>
          <button
            className={project ? "nav-link active" : "nav-link"}
            onClick={() =>
              project
                ? window.scrollTo(0, 0)
                : document
                    .getElementById("projects")
                    ?.scrollIntoView({ behavior: "smooth" })
            }
          >
            Projects <span className="nav-count">{projects.length || ""}</span>
          </button>
        </nav>
        <div
          className="system-state"
          role="status"
          aria-label={
            health === "online"
              ? "Systems online"
              : health === "offline"
                ? "API offline"
                : "Connecting"
          }
        >
          <span className={"pulse " + health} />
          <span>
            {health === "online"
              ? "SYSTEMS NOMINAL"
              : health === "offline"
                ? "API OFFLINE"
                : "CONNECTING"}
          </span>
          <span className="mode-pill">LOCAL FACTORY</span>
        </div>
      </header>
      {error && (
        <div className="global-error" role="alert">
          <span>{error}</span>
          <button
            aria-label="Dismiss notification"
            onClick={() => setError("")}
            style={{ background: "none", marginLeft: "auto" }}
          >
            ×
          </button>
        </div>
      )}
      {project ? (
        <main className="project-page">
          <div className="project-breadcrumb">
            <button onClick={goFactory}>← Factory home</button>
            <span>/</span>
            <span>Project workspace</span>
          </div>
          <header className="project-page-header">
            <div>
              <span className="eyebrow">PROJECT / MISSION CONTROL</span>
              <h1>{project.name}</h1>
              <p>
                {project.brief ||
                  "Give this project a direction. Every run and decision stays here."}
              </p>
            </div>
            <div className="project-header-actions">
              <span className={"project-status " + project.status}>
                {project.status.replaceAll("_", " ")}
              </span>
              {isRoadRun ? (
                <>
                  {animalAppUrl && <a className="button primary" href={animalAppUrl} target="_blank" rel="noreferrer">Open Save the Animals ↗</a>}
                  <button className="button secondary" disabled={busy} onClick={() => launchRoadAssessment(trainedRoadRun)}>Run assessment again</button>
                </>
              ) : <button className="button secondary" onClick={configure}>Configure next run ↗</button>}
              <span className="project-route-id">{project.project_id}</span>
            </div>
          </header>
          <div className="project-run-bar">
            <label>
              Viewing run
              <select
                aria-label="Viewing run"
                value={activeRun?.run_id || ""}
                onChange={(e) => {
                  const r = project.runs.find(
                    (r) => r.run_id === e.target.value,
                  );
                  if (r) openRun(r);
                }}
              >
                <option value="">No run selected</option>
                {project.runs.map((r, i) => (
                  <option value={r.run_id} key={r.run_id}>
                    {i === 0 ? "Latest · " : ""}
                    {shortId(r.run_id)} · {r.status.replaceAll("_", " ")}
                  </option>
                ))}
              </select>
            </label>
            <div className="project-section-nav">
              <button
                onClick={() =>
                  document
                    .getElementById("project-workflow")
                    ?.scrollIntoView({ behavior: "smooth" })
                }
              >
                Workflow
              </button>
              <button
                onClick={() =>
                  document
                    .getElementById("project-requests")
                    ?.scrollIntoView({ behavior: "smooth" })
                }
              >
                {isRoadRun ? "Mission brief" : "Coordinator"}{" "}
                {requiredPending.length ? "· " + requiredPending.length : ""}
              </button>
              <button
                onClick={() =>
                  document
                    .getElementById("run-report")
                    ?.scrollIntoView({ behavior: "smooth" })
                }
              >
                Run report & outputs
              </button>
            </div>
          </div>
          <div id="project-requests">
            {isRoadRun ? <div className="road-brief">
              <strong>{trainedRoadRun ? "Train and apply a March water detector" : "March road assessment"}</strong>
              <span>{trainedRoadRun
                ? "Train candidates on labeled radar, select a model on development events, and use its predictions on Amboseli radar to assess the roads. Compare the predicted and observed March routes on the map."
                : "Intersect each road with the bundled Sentinel-1 water cells. Compare Best and Strict routes to Sinet Delta before releasing this run’s measurements."}</span>
            </div> : <CoordinatorPanel
              project={project}
              onUpdated={onProjectUpdated}
              onConfigure={configure}
            />}
          </div>
          {activeRun?.status === "waiting_for_input" && (
            <div className="project-paused-band">
              <span>◷</span>
              <div>
                <strong>Waiting for your direction</strong>
                <p>
                  The dependent stage is paused. Answer the required coordinator
                  request above to resume.
                </p>
              </div>
            </div>
          )}
          <section className="project-workflow" id="project-workflow">
            <div className="project-workflow-heading">
              <div>
                <span className="eyebrow">THE WORK BEHIND YOUR PROJECT</span>
                <h2>Follow the flight path</h2>
              </div>
              <span className="project-workflow-note">
                Recorded stage progress.
                <br />
                {trainedRoadRun ? "Train candidates → predict March water → compare road exposure." : isRoadRun ? "Road measurements → independent checks → release decision." : activeRun?.spec.recipe_id === "flood-benchmark"
                  ? "Parallel candidates and diagnostic leads · recorded task overlap."
                  : "Branch structure · sequential fixture runtime."}
              </span>
            </div>
            <ModuleDeck
              run={playback.run}
              events={playback.events}
              selected={visibleModule}
              onSelect={id => {
                if (playback.replaying) playback.stop();
                selectModule(id);
              }}
            />
            <div className="project-module-detail">
              <ModuleDetail
                moduleId={visibleModule}
                run={playback.run}
                result={playback.replaying ? null : result}
                events={playback.events}
                timeline={
                  <>
                    {playback.controls}
                    {animalAppUrl && (!playback.replaying || visibleModule === "release") && (visibleModule === "testing" || visibleModule === "release" || (trainedRoadRun && visibleModule === "training")) && (
                      <div className="road-handoff">
                        <span>{trainedRoadRun ? "Model predictions" : `${result?.dataset.row_count} roads assessed`} · {result?.test_cards.filter(card => card.status === "pass").length}/{result?.test_cards.length} checks passed</span>
                        <a className="text-action" href={animalAppUrl} target="_blank" rel="noreferrer">View this run in Save the Animals ↗</a>
                      </div>
                    )}
                  </>
                }
                requests={project.requests}
              />
            </div>
          </section>
          {(editing || (!activeRun && !!project.spec)) && (
            <>
              {requiredPending.some(
                (r) => r.kind === "direction" || r.kind === "dataset",
              ) && (
                <div className="request-blocked-notice">
                  Complete the required input below. Valid configuration
                  resolves the input request before launch.
                </div>
              )}
              {composer}
            </>
          )}
          {!activeRun && !editing && (
            <section className="project-no-run">
              <span>✦</span>
              <div>
                <h3>A project ready for its first direction.</h3>
                <p>
                  Answer the coordinator request to choose evidence, then
                  configure and launch a run.
                </p>
              </div>
            </section>
          )}
          {runReport}
        </main>
      ) : (
        <FactoryHome
          runCount={runs.length}
          projects={projects}
          preview={preview}
          snapshot={
            previewSnapshot?.run_id === previewRun?.run_id
              ? previewSnapshot
              : null
          }
          result={previewResult}
          events={previewEvents}
          onPreview={setPreviewId}
          onOpen={(p) => {
            void openProject(p);
          }}
          onCreate={createProject}
          onSample={launchSample}
          onAssessRoads={launchRoadAssessment}
          busy={busy}
          online={health === "online"}
        />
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
