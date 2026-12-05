"""Single supervised in-process worker for the local demonstration runtime."""

from __future__ import annotations
import json, logging, threading, time
from pathlib import Path
from .store import Store, STAGES
from .amboseli_pipeline import RECIPE_ID
from .amboseli_trained_pipeline import RECIPE_ID as TRAINED_RECIPE_ID

log = logging.getLogger(__name__)


class _WorkerStopping(BaseException):
    """Internal signal to leave a waiting checkpoint recoverable on shutdown."""


class Worker:
    def __init__(self, store: Store):
        self.store = store
        self._stop = threading.Event()
        self._thread = None

    @property
    def alive(self):
        return bool(self._thread and self._thread.is_alive())

    def start(self):
        if self.alive:
            return
        self.store.recover()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="orbitforge-worker", daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self):
        while not self._stop.is_set():
            try:
                job = self.store.next_run()
                if job:
                    self._run(*job)
                else:
                    self._stop.wait(0.25)
            except Exception:
                log.exception("Worker loop error")
                self._stop.wait(0.5)

    def _run(self, rid, spec):
        root = self.store.data_dir / "runs" / rid
        root.mkdir(parents=True, exist_ok=True)
        prior = sorted(root.glob("attempt-*"))
        out = root / f"attempt-{len(prior) + 1}"
        out.mkdir(parents=True, exist_ok=False)
        current = {"stage": "spec"}

        def emit(stage, status, detail):
            if (
                stage.startswith("node:")
                and len(stage) <= 160
                and status in {"running", "succeeded", "failed", "skipped"}
            ):
                self.store.node_event(rid, stage, status, str(detail)[:2000])
                return
            if stage not in {x[0] for x in STAGES} or status not in {
                "running",
                "succeeded",
                "failed",
                "skipped",
            }:
                raise ValueError("Pipeline emitted an invalid stage transition")
            current["stage"] = stage if status == "running" else current["stage"]
            if status in {"running", "succeeded"}:
                project_id = self.store.project_id_for_run(rid)
                pending = (
                    self.store.pending_required(project_id, stage_id=stage)
                    if project_id
                    else []
                )
                if pending:
                    titles = ", ".join(x["title"] for x in pending)
                    self.store.wait_for_request(
                        rid, stage, f"Waiting for required project input: {titles}"
                    )
                    while pending and not self._stop.wait(0.2):
                        pending = self.store.pending_required(
                            project_id, stage_id=stage
                        )
                    if self._stop.is_set():
                        raise _WorkerStopping()
                    self.store.resume_waiting(rid, stage)
                    if status == "running":
                        return
            self.store.transition(rid, stage, status, str(detail)[:2000])

        try:
            from .pipeline import (
                run_pipeline,
            )  # Deliberately lazy: API can start independently.

            enriched = dict(spec)
            enriched["_cache_dir"] = str(self.store.data_dir / "benchmark-cache")
            if spec.get("dataset_id"):
                rec = self.store.dataset(spec["dataset_id"])
                if not rec:
                    raise ValueError("Selected dataset no longer exists")
                enriched["_csv_path"] = rec["path"]
                enriched["_label_review"] = self.store.label_review(spec["dataset_id"])
            if spec.get("recipe_id") == RECIPE_ID:
                from .amboseli_pipeline import run_amboseli_pipeline

                enriched["_run_id"] = rid
                result = run_amboseli_pipeline(enriched, out, emit)
            elif spec.get("recipe_id") == TRAINED_RECIPE_ID:
                from .amboseli_trained_pipeline import run_trained_road_pipeline

                enriched["_run_id"] = rid
                result = run_trained_road_pipeline(enriched, out, emit)
            else:
                result = run_pipeline(enriched, out, emit)
            path = out / "result.json"
            tmp = out / "result.json.tmp"
            tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            self.store.finish(rid, "succeeded", result=True)
        except _WorkerStopping:
            # The waiting state is persisted. Startup recovery will replay the run.
            return
        except Exception as e:
            log.exception("Run %s failed", rid)
            if current["stage"]:
                try:
                    self.store.transition(
                        rid, current["stage"], "failed", str(e)[:2000]
                    )
                except Exception:
                    log.exception("Could not persist failed stage")
            self.store.finish(rid, "failed", error=str(e)[:2000])
