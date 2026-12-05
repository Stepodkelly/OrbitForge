"""SQLite-backed run registry and durable event log."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any

STAGES = [
    ("spec", "Validate mission"),
    ("ingest", "Collect evidence"),
    ("align", "Align features"),
    ("dataset", "Freeze dataset & splits"),
    ("train", "Train candidates"),
    ("verify", "Test blind spots"),
    ("release", "Decide release"),
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "registry.sqlite3"
        self._lock = threading.RLock()
        self._init()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init(self):
        with self.connect() as c:
            c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, spec TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, plan_id TEXT NOT NULL REFERENCES plans(id), spec TEXT NOT NULL,
              status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT, result_available INTEGER NOT NULL DEFAULT 0,
              idempotency_key TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS stages(run_id TEXT NOT NULL REFERENCES runs(id), id TEXT NOT NULL, name TEXT NOT NULL,
              status TEXT NOT NULL, started_at TEXT, finished_at TEXT, detail TEXT NOT NULL DEFAULT '', PRIMARY KEY(run_id,id));
            CREATE TABLE IF NOT EXISTS events(run_id TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL, emitted_at TEXT NOT NULL,
              stage_id TEXT NOT NULL, type TEXT NOT NULL, message TEXT NOT NULL, PRIMARY KEY(run_id,seq));
            CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, row_count INTEGER NOT NULL,
              columns_json TEXT NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL);
            """)
            if "retry_of" not in {
                row[1] for row in c.execute("PRAGMA table_info(runs)")
            }:
                c.execute(
                    "ALTER TABLE runs ADD COLUMN retry_of TEXT REFERENCES runs(id)"
                )

    def save_plan(self, pid: str, spec: dict):
        with self.connect() as c:
            c.execute(
                "INSERT INTO plans VALUES(?,?,?)", (pid, json.dumps(spec), utcnow())
            )

    def get_plan(self, pid: str):
        with self.connect() as c:
            row = c.execute("SELECT spec FROM plans WHERE id=?", (pid,)).fetchone()
        return json.loads(row[0]) if row else None

    def create_run(
        self,
        rid: str,
        pid: str,
        spec: dict,
        key: str | None = None,
        retry_of: str | None = None,
    ):
        now = utcnow()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            if key:
                found = c.execute(
                    "SELECT id FROM runs WHERE idempotency_key=?", (key,)
                ).fetchone()
                if found:
                    return found[0], False
            queued = c.execute(
                "SELECT COUNT(*) FROM runs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            if queued >= 3:
                raise RuntimeError("Run queue is full (maximum 3 active jobs)")
            c.execute(
                "INSERT INTO runs(id,plan_id,spec,status,created_at,updated_at,idempotency_key,retry_of) VALUES(?,?,?,?,?,?,?,?)",
                (rid, pid, json.dumps(spec), "queued", now, now, key, retry_of),
            )
            c.executemany(
                "INSERT INTO stages(run_id,id,name,status) VALUES(?,?,?,?)",
                [(rid, s, n, "queued") for s, n in STAGES],
            )
            c.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?)",
                (
                    rid,
                    1,
                    now,
                    "spec",
                    "queued",
                    f"Retry of {retry_of}; prior failure retained"
                    if retry_of
                    else "Run queued",
                ),
            )
        return rid, True

    def recover(self):
        """Requeue interrupted work; the pipeline is deterministic and can safely be replayed."""
        with self.connect() as c:
            rows = c.execute("SELECT id FROM runs WHERE status='running'").fetchall()
            for r in rows:
                rid = r[0]
                now = utcnow()
                c.execute(
                    "UPDATE runs SET status='queued',updated_at=?,error=NULL WHERE id=?",
                    (now, rid),
                )
                c.execute(
                    "UPDATE stages SET status='queued',started_at=NULL,finished_at=NULL,detail='Recovered after process restart' WHERE run_id=?",
                    (rid,),
                )
                self._event(
                    c,
                    rid,
                    "spec",
                    "recovered",
                    "Interrupted run requeued after restart; pipeline will replay from the beginning",
                )

    def next_run(self):
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT id FROM runs WHERE status='queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if not row:
                return None
            rid = row[0]
            now = utcnow()
            c.execute(
                "UPDATE runs SET status='running',updated_at=? WHERE id=?", (now, rid)
            )
            self._event(c, rid, "spec", "running", "Run started")
            c.execute(
                "UPDATE stages SET status='running',started_at=?,detail='Validating mission specification' WHERE run_id=? AND id='spec'",
                (now, rid),
            )
            spec = c.execute("SELECT spec FROM runs WHERE id=?", (rid,)).fetchone()[0]
            return rid, json.loads(spec)

    def _event(self, c, rid, stage, typ, msg):
        seq = c.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM events WHERE run_id=?", (rid,)
        ).fetchone()[0]
        c.execute(
            "INSERT INTO events VALUES(?,?,?,?,?,?)",
            (rid, seq, utcnow(), stage, typ, msg),
        )

    def transition(self, rid, stage, status, detail):
        now = utcnow()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(
                "UPDATE stages SET status=?,started_at=CASE WHEN ?='running' THEN COALESCE(started_at,?) ELSE started_at END, finished_at=CASE WHEN ? IN ('succeeded','failed','skipped') THEN ? ELSE finished_at END,detail=? WHERE run_id=? AND id=?",
                (status, status, now, status, now, detail, rid, stage),
            )
            c.execute("UPDATE runs SET updated_at=? WHERE id=?", (now, rid))
            self._event(c, rid, stage, status, detail)

    def finish(self, rid, status, error=None, result=False):
        now = utcnow()
        with self.connect() as c:
            c.execute(
                "UPDATE runs SET status=?,updated_at=?,error=?,result_available=? WHERE id=?",
                (status, now, error, int(result), rid),
            )
            self._event(
                c,
                rid,
                "release",
                status,
                error or ("Result persisted" if result else "Run failed"),
            )

    def add_dataset(self, rec):
        with self.connect() as c:
            c.execute(
                "INSERT INTO datasets VALUES(?,?,?,?,?,?,?)",
                (
                    rec["id"],
                    rec["name"],
                    rec["path"],
                    rec["row_count"],
                    json.dumps(rec["columns"]),
                    rec["sha256"],
                    utcnow(),
                ),
            )

    def dataset(self, did):
        with self.connect() as c:
            r = c.execute("SELECT * FROM datasets WHERE id=?", (did,)).fetchone()
        return dict(r) if r else None

    def snapshot(self, rid):
        with self.connect() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
            if not r:
                return None
            stages = [
                dict(x)
                for x in c.execute(
                    "SELECT id,name,status,started_at,finished_at,detail FROM stages WHERE run_id=? ORDER BY rowid",
                    (rid,),
                )
            ]
            seq = c.execute(
                "SELECT COALESCE(MAX(seq),0) FROM events WHERE run_id=?", (rid,)
            ).fetchone()[0]
        spec = json.loads(r["spec"])
        return {
            "run_id": r["id"],
            "plan_id": r["plan_id"],
            "retry_of": r["retry_of"],
            "spec": spec,
            "mode": "user_dataset"
            if spec.get("recipe_id") == "custom-csv"
            else "synthetic_fixture",
            "status": r["status"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "stages": stages,
            "completed_stages": sum(s["status"] == "succeeded" for s in stages),
            "total_stages": len(stages),
            "last_event_seq": seq,
            "error": r["error"],
            "result_available": bool(r["result_available"]),
        }

    def list_runs(self):
        with self.connect() as c:
            ids = [
                r[0]
                for r in c.execute(
                    "SELECT id FROM runs ORDER BY created_at DESC LIMIT 100"
                )
            ]
        return [self.snapshot(i) for i in ids]

    def events(self, rid, after):
        with self.connect() as c:
            return [
                dict(r)
                for r in c.execute(
                    "SELECT run_id,seq,emitted_at,stage_id,type,message FROM events WHERE run_id=? AND seq>? ORDER BY seq",
                    (rid, after),
                )
            ]

    def get_spec(self, rid):
        with self.connect() as c:
            r = c.execute("SELECT spec,plan_id FROM runs WHERE id=?", (rid,)).fetchone()
        return (json.loads(r[0]), r[1]) if r else None

    def run_plan_id(self, rid):
        with self.connect() as c:
            r = c.execute("SELECT plan_id FROM runs WHERE id=?", (rid,)).fetchone()
        return r[0] if r else None
