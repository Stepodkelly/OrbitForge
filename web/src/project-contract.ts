export const trainedRoadRecipe = "amboseli-trained-roads";
export const isRoadRecipe = (id?: string) => id === "amboseli-road-exposure" || id === trainedRoadRecipe;

export type MissionSpec = {
  name: string;
  brief: string;
  recipe_id:
    "surface-water" | "canopy-stress" | "custom-csv" | "flood-benchmark" | "amboseli-road-exposure" | typeof trainedRoadRecipe;
  seed: number;
  sample_count: number;
  issue_time: string;
  stress: "none" | "sensor_dropout" | "degraded_candidate";
  dataset_id?: string | null;
  target_column?: string | null;
  feature_columns?: string[] | null;
  model_ids?: string[] | null;
  neural_epochs?: number;
  neural_backend?: "sklearn" | "torch";
  device?: "auto" | "cpu" | "mps" | "cuda";
  use_ai?: boolean;
};
export type StageRecord = {
  id: string;
  name: string;
  dependencies?: string[];
  status?: string;
  detail?: string;
  started_at?: string | null;
  finished_at?: string | null;
};
export type RunRecord = {
  run_id: string;
  project_id?: string;
  plan_id: string;
  spec: MissionSpec;
  mode: string;
  status: string;
  created_at: string;
  updated_at: string;
  stages: StageRecord[];
  completed_stages: number;
  total_stages: number;
  last_event_seq: number;
  retry_of?: string | null;
  error: string | null;
  result_available: boolean;
};
export type CoordinatorRequest = {
  id: string;
  project_id: string;
  title: string;
  description: string;
  kind: "direction" | "dataset" | "review" | "configuration";
  required: boolean;
  stage_id: string;
  status: "pending" | "resolved";
  options: { id: string; label: string; description: string }[];
  answer: { option_id: string; note?: string } | null;
  created_at: string;
  resolved_at: string | null;
};
export type Project = {
  project_id: string;
  name: string;
  brief: string;
  spec: Record<string, unknown> | null;
  status: string;
  created_at: string;
  updated_at: string;
  latest_run_id: string | null;
  runs: RunRecord[];
  requests: CoordinatorRequest[];
};
export function projectWorkflow(
  project: Project | null,
  run: RunRecord | null,
) {
  if (run) return run;
  if (!project) return null;
  const pending = project.requests.filter(
    (r) => r.required && r.status === "pending",
  );
  const definitions = [
    ["spec", "Validate mission"],
    ["ingest", "Collect evidence"],
    ["align", "Align features"],
    ["dataset", "Freeze dataset & splits"],
    ["train", "Train candidates"],
    ["verify", "Test blind spots"],
    ["release", "Decide release"],
  ];
  return {
    run_id: "",
    status: pending.length ? "waiting_for_input" : "queued",
    mode: "project_draft",
    stages: definitions.map(([id, name]) => ({
      id,
      name,
      status: pending.some((r) => r.stage_id === id)
        ? "waiting_for_input"
        : "queued",
      detail:
        pending
          .filter((r) => r.stage_id === id)
          .map((r) => r.title)
          .join("; ") || "Planned stage · no run launched",
    })),
    completed_stages: 0,
    total_stages: 7,
    updated_at: project.updated_at,
    error: null,
    retry_of: null,
  };
}
