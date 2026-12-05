"""Single supervised in-process worker for the local demonstration runtime."""

from __future__ import annotations
import json, logging, threading, time
from pathlib import Path
from .store import Store, STAGES

log = logging.getLogger(__name__)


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
            if stage not in {x[0] for x in STAGES} or status not in {
                "running",
                "succeeded",
                "failed",
                "skipped",
            }:
                raise ValueError("Pipeline emitted an invalid stage transition")
            current["stage"] = stage if status == "running" else current["stage"]
            self.store.transition(rid, stage, status, str(detail)[:2000])

        try:
            from .pipeline import (
                run_pipeline,
            )  # Deliberately lazy: API can start independently.

            enriched = dict(spec)
            if spec.get("dataset_id"):
                rec = self.store.dataset(spec["dataset_id"])
                if not rec:
                    raise ValueError("Selected dataset no longer exists")
                enriched["_csv_path"] = rec["path"]
            result = run_pipeline(enriched, out, emit)
            path = out / "result.json"
            tmp = out / "result.json.tmp"
            tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            self.store.finish(rid, "succeeded", result=True)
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
