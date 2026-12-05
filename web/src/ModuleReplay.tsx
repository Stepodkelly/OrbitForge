import { useEffect, useState } from "react";
import type { EventLike, RunLike } from "./FactoryModules";
import { isRoadRecipe } from "./project-contract";
import "./module-replay.css";

const stagesByModule: Record<string, string[]> = {
  planning: ["spec"],
  evidence: ["ingest", "align"],
  datasets: ["dataset"],
  training: ["train"],
  testing: ["verify"],
  release: ["release"],
};

// Playback advances one persisted event per step. It never schedules factory work.
export function useModuleReplay(
  moduleId: string | null,
  run: RunLike | null,
  events: EventLike[],
) {
  const wholeRoadRun = moduleId === "trained-road-journey";
  const identity = (run?.run_id || "") + "/" + (moduleId || "");
  const [state, setState] = useState({
    identity: "",
    index: -1,
    playing: false,
  });
  let enclosingStage = "";
  const steps = events.flatMap((event, i) => {
    if (!event.stage_id?.startsWith("node:") && event.type === "running")
      enclosingStage = event.stage_id || "";
    if (wholeRoadRun)
      return ["train", "verify", "release"].includes(enclosingStage) ? [i] : [];
    const stage = event.stage_id?.replace(/^node:/, "").split(".")[0] || "";
    const isTestingBranch =
      moduleId === "testing" &&
      enclosingStage === "verify" &&
      event.stage_id?.startsWith("node:");
    const roadReleaseHandoff = moduleId === "testing" &&
      isRoadRecipe(run?.spec?.recipe_id) &&
      ["node:release.road-exposure", "node:release.trained-road-exposure"].includes(event.stage_id || "");
    return roadReleaseHandoff || isTestingBranch || stagesByModule[moduleId || ""]?.includes(stage)
      ? [i]
      : [];
  });
  const canReplay =
    !!run && ["succeeded", "failed"].includes(run.status) && steps.length > 1;
  const index = state.identity === identity && canReplay ? state.index : -1;
  const replaying = index >= 0 && index < steps.length;
  const playing = replaying && state.playing && index < steps.length - 1;
  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(
      () =>
        setState((s) => ({
          ...s,
          index: s.index + 1,
          playing: s.index + 1 < steps.length - 1,
        })),
      620,
    );
    return () => window.clearTimeout(timer);
  }, [playing, index, steps.length, identity]);
  useEffect(() => {
    setState({ identity, index: -1, playing: false });
  }, [identity]);
  const visibleEvents = replaying ? events.slice(0, steps[index] + 1) : events;
  let snapshot = run;
  if (run && replaying) {
    const stageEvents = new Map<string, EventLike>();
    for (const e of visibleEvents) {
      if (e.type === "recovered" && e.stage_id === "spec") stageEvents.clear();
      if (e.stage_id && !e.stage_id.startsWith("node:"))
        stageEvents.set(e.stage_id, e);
    }
    const stages = run.stages.map((s) => {
      const e = stageEvents.get(s.id);
      return {
        id: s.id,
        name: s.name,
        status: e?.type === "recovered" ? "queued" : e?.type || "queued",
        detail: e?.message || "",
        started_at: null,
        finished_at: null,
      };
    });
    const last = visibleEvents.at(-1);
    snapshot = {
      ...run,
      stages,
      completed_stages: stages.filter((s) => s.status === "succeeded" || s.status === "skipped").length,
      status:
        visibleEvents.length === events.length
          ? run.status
          : stages.some((s) => s.status === "waiting_for_input")
            ? "waiting_for_input"
            : stages.some((s) => s.status === "failed")
              ? "failed"
              : stages.some((s) => s.status !== "queued")
                ? "running"
                : "queued",
      error: null,
      updated_at: last?.emitted_at,
    };
  }
  const move = (i: number, play = false) =>
    setState({ identity, index: i, playing: play });
  const replayStage = replaying
    ? [...visibleEvents].reverse().find(event => event.type === "running" && event.stage_id && !event.stage_id.startsWith("node:"))?.stage_id
    : null;
  const visibleModule = wholeRoadRun && replayStage
    ? Object.keys(stagesByModule).find(key => stagesByModule[key].includes(replayStage))
    : null;
  const controls = canReplay && (
    <section className="module-replay" aria-label="Recorded event playback">
      <div className="module-replay-title">
        <span className="module-replay-mark" aria-hidden="true">
          ◷
        </span>
        <span>
          <strong>{replaying ? "Recorded playback" : "Run recording"}</strong>
          <small>
            {replaying
              ? `Event ${index + 1} of ${steps.length}`
              : `${steps.length} events ${wholeRoadRun ? "from training to release" : "in this module"}`}
          </small>
        </span>
      </div>
      {replaying && (
        <input
          type="range"
          aria-label="Recorded event position"
          min={1}
          max={steps.length}
          value={index + 1}
          onChange={(e) => move(Number(e.target.value) - 1)}
        />
      )}
      <div className="module-replay-actions">
        <button
          type="button"
          onClick={() => {
            if (!replaying || index === steps.length - 1) move(0, true);
            else move(index, !playing);
          }}
        >
          {!replaying
            ? (wholeRoadRun ? "Replay training to map" : "Replay module")
            : playing
              ? "Pause replay"
              : index === steps.length - 1
                ? "Replay again"
                : "Resume replay"}
        </button>
        {replaying && (
          <button type="button" onClick={() => move(-1)}>
            Exit replay
          </button>
        )}
      </div>
    </section>
  );
  return { run: snapshot, events: visibleEvents, replaying, controls, visibleModule, stop: () => move(-1) };
}
