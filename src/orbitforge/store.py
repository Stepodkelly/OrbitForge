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
            CREATE TABLE IF NOT EXISTS label_reviews(dataset_id TEXT PRIMARY KEY REFERENCES datasets(id), review TEXT NOT NULL, reviewed_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, name TEXT NOT NULL, brief TEXT NOT NULL, spec TEXT, plan_id TEXT,
              status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, latest_run_id TEXT);
            CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id), title TEXT NOT NULL,
              description TEXT NOT NULL, kind TEXT NOT NULL, required INTEGER NOT NULL, stage_id TEXT NOT NULL, options TEXT NOT NULL,
              status TEXT NOT NULL, answer TEXT, created_at TEXT NOT NULL, resolved_at TEXT);
            """)
            if "retry_of" not in {
                row[1] for row in c.execute("PRAGMA table_info(runs)")
            }:
                c.execute(
                    "ALTER TABLE runs ADD COLUMN retry_of TEXT REFERENCES runs(id)"
                )
            if "project_id" not in {
                row[1] for row in c.execute("PRAGMA table_info(runs)")
            }:
                c.execute(
                    "ALTER TABLE runs ADD COLUMN project_id TEXT REFERENCES projects(id)"
                )
            # Backfill legacy runs into stable projects so old run links remain usable.
            rows = c.execute(
                "SELECT id,spec,created_at,updated_at,plan_id FROM runs WHERE project_id IS NULL"
            ).fetchall()
            for row in rows:
                spec = json.loads(row["spec"])
                project_id = "project-" + row["id"]
                c.execute(
                    "INSERT OR IGNORE INTO projects(id,name,brief,spec,plan_id,status,created_at,updated_at,latest_run_id) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        project_id,
                        spec.get("name", "Recovered mission"),
                        spec.get("brief", ""),
                        row["spec"],
                        row["plan_id"],
                        "active",
                        row["created_at"],
                        row["updated_at"],
                        row["id"],
                    ),
                )
                c.execute(
                    "UPDATE runs SET project_id=? WHERE id=?", (project_id, row["id"])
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

    def ensure_registered_project(self, project_id, plan_id, spec):
        now = utcnow()
        encoded = json.dumps(spec)
        with self.connect() as c:
            c.execute(
                "INSERT INTO plans VALUES(?,?,?) ON CONFLICT(id) DO NOTHING",
                (plan_id, encoded, now),
            )
            c.execute(
                """INSERT INTO projects(id,name,brief,spec,plan_id,status,created_at,updated_at)
                   VALUES(?,?,?,?,?,'ready',?,?) ON CONFLICT(id) DO NOTHING""",
                (project_id, spec["name"], spec["brief"], encoded, plan_id, now, now),
            )

    def create_run(
        self,
        rid: str,
        pid: str,
        spec: dict,
        key: str | None = None,
        retry_of: str | None = None,
        project_id: str | None = None,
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
                "SELECT COUNT(*) FROM runs WHERE status IN ('queued','running','waiting_for_input')"
            ).fetchone()[0]
            if queued >= 3:
                raise RuntimeError("Run queue is full (maximum 3 active jobs)")
            # Direct plan launches get their project in this same transaction so
            # the worker can never claim the run before its project link exists.
            if not project_id:
                project_id = __import__("uuid").uuid4().hex
                c.execute(
                    "INSERT INTO projects(id,name,brief,spec,plan_id,status,created_at,updated_at,latest_run_id) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        project_id,
                        spec.get("name", "Mission"),
                        spec.get("brief", ""),
                        json.dumps(spec),
                        pid,
                        "active",
                        now,
                        now,
                        rid,
                    ),
                )
            c.execute(
                "INSERT INTO runs(id,plan_id,spec,status,created_at,updated_at,idempotency_key,retry_of,project_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    rid,
                    pid,
                    json.dumps(spec),
                    "queued",
                    now,
                    now,
                    key,
                    retry_of,
                    project_id,
                ),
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
            if project_id:
                c.execute(
                    "UPDATE projects SET latest_run_id=?,status='active',updated_at=? WHERE id=?",
                    (rid, now, project_id),
                )
        return rid, True

    def recover(self):
        """Requeue interrupted work; the pipeline is deterministic and can safely be replayed."""
        with self.connect() as c:
            rows = c.execute(
                "SELECT id FROM runs WHERE status IN ('running','waiting_for_input')"
            ).fetchall()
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

    def node_event(self, rid, node, status, detail):
        """Concurrent node updates never mutate top-level stage progress."""
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            self._event(c, rid, node, status, detail)

    def save_label_review(self, dataset_id, review):
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO label_reviews VALUES(?,?,?)",
                (dataset_id, json.dumps(review), utcnow()),
            )

    def label_review(self, dataset_id):
        with self.connect() as c:
            row = c.execute(
                "SELECT review,reviewed_at FROM label_reviews WHERE dataset_id=?",
                (dataset_id,),
            ).fetchone()
        return (
            {**json.loads(row[0]), "reviewed_at": row[1]}
            if row
            else {"status": "unreviewed", "independently_validated": False}
        )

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
            c.execute(
                "UPDATE projects SET status=?,updated_at=? WHERE id=(SELECT project_id FROM runs WHERE id=?)",
                ("completed" if status == "succeeded" else "failed", now, rid),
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
            "project_id": r["project_id"],
            "spec": spec,
            "mode": "public_benchmark"
            if spec.get("recipe_id") == "flood-benchmark"
            else "user_dataset"
            if spec.get("recipe_id") == "custom-csv"
            else "public_road_exposure_replay"
            if spec.get("recipe_id") == "amboseli-road-exposure"
            else "public_trained_road_exposure"
            if spec.get("recipe_id") == "amboseli-trained-roads"
            else "synthetic_fixture",
            "status": r["status"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "stages": stages,
            "completed_stages": sum(
                s["status"] in {"succeeded", "skipped"} for s in stages
            ),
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

    def create_project(self, project_id, name, brief, request):
        now = utcnow()
        with self.connect() as c:
            c.execute(
                "INSERT INTO projects VALUES(?,?,?,?,?,?,?,?,?)",
                (project_id, name, brief, None, None, "planning", now, now, None),
            )
            self._insert_request(c, project_id, request)
        return self.project(project_id)

    def _insert_request(self, c, project_id, request):
        c.execute(
            "INSERT INTO requests(id,project_id,title,description,kind,required,stage_id,options,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                request["id"],
                project_id,
                request["title"],
                request["description"],
                request["kind"],
                int(request["required"]),
                request["stage_id"],
                json.dumps(request["options"]),
                "pending",
                utcnow(),
            ),
        )

    def add_request(self, project_id, request):
        with self.connect() as c:
            self._insert_request(c, project_id, request)
            c.execute(
                "UPDATE projects SET updated_at=? WHERE id=?", (utcnow(), project_id)
            )
        return self.project(project_id)

    def answer_request(self, project_id, request_id, answer):
        now = utcnow()
        with self.connect() as c:
            row = c.execute(
                "SELECT options,status FROM requests WHERE id=? AND project_id=?",
                (request_id, project_id),
            ).fetchone()
            if not row:
                return False
            existing = c.execute(
                "SELECT status,answer FROM requests WHERE id=?", (request_id,)
            ).fetchone()
            if existing["status"] == "resolved":
                if json.loads(existing["answer"] or "{}") == answer:
                    return self.project(project_id)
                return None
            options = json.loads(row["options"])
            if answer["option_id"] not in {o["id"] for o in options}:
                return None
            c.execute(
                "UPDATE requests SET status='resolved',answer=?,resolved_at=? WHERE id=?",
                (json.dumps(answer), now, request_id),
            )
            c.execute("UPDATE projects SET updated_at=? WHERE id=?", (now, project_id))
            # Direction choice seeds the project recipe. Custom CSV explicitly asks for a dataset.
            req = c.execute(
                "SELECT kind FROM requests WHERE id=?", (request_id,)
            ).fetchone()
            if req["kind"] == "direction" and answer["option_id"] in {
                "flood-benchmark",
                "surface-water",
                "canopy-stress",
                "custom-csv",
            }:
                project = c.execute(
                    "SELECT name,brief FROM projects WHERE id=?", (project_id,)
                ).fetchone()
                draft = {
                    "name": project["name"],
                    "brief": project["brief"],
                    "recipe_id": answer["option_id"],
                    "seed": 42,
                    "sample_count": 1200
                    if answer["option_id"] == "flood-benchmark"
                    else 240,
                    "issue_time": now,
                    "stress": "none",
                }
                if answer["option_id"] == "custom-csv":
                    draft.update(
                        {
                            "dataset_id": None,
                            "target_column": None,
                            "feature_columns": None,
                        }
                    )
                c.execute(
                    "UPDATE projects SET spec=?,status='planning' WHERE id=?",
                    (json.dumps(draft), project_id),
                )
                if answer["option_id"] == "custom-csv":
                    self._ensure_dataset_request(c, project_id)
            if req["kind"] == "dataset" and answer["option_id"] == "use-fixture":
                row = c.execute(
                    "SELECT spec FROM projects WHERE id=?", (project_id,)
                ).fetchone()
                if row[0]:
                    spec = json.loads(row[0])
                    spec.update(
                        {
                            "recipe_id": "surface-water",
                            "dataset_id": None,
                            "target_column": None,
                            "feature_columns": None,
                        }
                    )
                    c.execute(
                        "UPDATE projects SET spec=?,plan_id=NULL,status='planning' WHERE id=?",
                        (json.dumps(spec), project_id),
                    )
        return self.project(project_id)

    def _ensure_dataset_request(self, c, project_id):
        exists = c.execute(
            "SELECT 1 FROM requests WHERE project_id=? AND kind='dataset' AND status='pending'",
            (project_id,),
        ).fetchone()
        if not exists:
            self._insert_request(
                c,
                project_id,
                {
                    "id": __import__("uuid").uuid4().hex,
                    "title": "Choose a dataset",
                    "description": "Upload or select an approved dataset before configuring this mission.",
                    "kind": "dataset",
                    "required": True,
                    "stage_id": "ingest",
                    "options": [
                        {
                            "id": "configure-dataset",
                            "label": "Configure dataset",
                            "description": "Open dataset configuration.",
                        },
                        {
                            "id": "use-fixture",
                            "label": "Use water fixture",
                            "description": "Use the synthetic surface water fixture.",
                        },
                    ],
                },
            )

    def configure_project(self, project_id, spec, plan_id):
        now = utcnow()
        with self.connect() as c:
            c.execute(
                "UPDATE projects SET spec=?,plan_id=?,status='ready',updated_at=? WHERE id=?",
                (json.dumps(spec), plan_id, now, project_id),
            )
            # A validated configure request resolves configured direction/dataset questions.
            c.execute(
                "UPDATE requests SET status='resolved',answer=?,resolved_at=? WHERE project_id=? AND status='pending' AND kind='direction'",
                (
                    json.dumps(
                        {
                            "option_id": spec.get("recipe_id"),
                            "note": "Resolved by valid mission configuration",
                        }
                    ),
                    now,
                    project_id,
                ),
            )
            c.execute(
                "UPDATE requests SET status='resolved',answer=?,resolved_at=? WHERE project_id=? AND kind='dataset' AND status='pending'",
                (
                    json.dumps(
                        {
                            "option_id": "configure-dataset"
                            if spec.get("recipe_id")
                            in {"custom-csv", "flood-benchmark"}
                            else "use-fixture",
                            "note": "Resolved by validated dataset/source configuration"
                            if spec.get("recipe_id")
                            in {"custom-csv", "flood-benchmark"}
                            else "Preset recipe uses its fixture",
                        }
                    ),
                    now,
                    project_id,
                ),
            )
        return self.project(project_id)

    def project_row(self, project_id):
        with self.connect() as c:
            r = c.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        return dict(r) if r else None

    def project(self, project_id):
        row = self.project_row(project_id)
        if not row:
            return None
        with self.connect() as c:
            ids = [
                r[0]
                for r in c.execute(
                    "SELECT id FROM runs WHERE project_id=? ORDER BY created_at DESC",
                    (project_id,),
                )
            ]
            reqs = [
                dict(r)
                for r in c.execute(
                    "SELECT * FROM requests WHERE project_id=? ORDER BY created_at",
                    (project_id,),
                )
            ]
        requests = []
        for r in reqs:
            requests.append(
                {
                    "id": r["id"],
                    "project_id": project_id,
                    "title": r["title"],
                    "description": r["description"],
                    "kind": r["kind"],
                    "required": bool(r["required"]),
                    "stage_id": r["stage_id"],
                    "status": r["status"],
                    "options": json.loads(r["options"]),
                    "answer": json.loads(r["answer"]) if r["answer"] else None,
                    "created_at": r["created_at"],
                    "resolved_at": r["resolved_at"],
                }
            )
        snapshots = [self.snapshot(i) for i in ids]
        latest = snapshots[0] if snapshots else None
        pending_config = any(
            r["required"]
            and r["status"] == "pending"
            and r["kind"] in {"direction", "dataset", "configuration"}
            for r in requests
        )
        pending_review = any(
            r["required"] and r["status"] == "pending" and r["kind"] == "review"
            for r in requests
        )
        if latest and latest["status"] == "waiting_for_input":
            status = "waiting_for_input"
        elif pending_config and (
            not latest or latest["status"] in {"succeeded", "failed"}
        ):
            status = "waiting_for_input"
        elif pending_review and (not latest or latest["status"] == "succeeded"):
            status = "waiting_for_input"
        elif latest and latest["status"] in {"queued", "running"}:
            status = "active"
        elif latest and latest["status"] == "succeeded":
            status = "completed"
        elif latest and latest["status"] == "failed":
            status = "failed"
        elif row["spec"]:
            status = "ready"
        else:
            status = "planning"
        return {
            "project_id": project_id,
            "name": row["name"],
            "brief": row["brief"],
            "spec": json.loads(row["spec"]) if row["spec"] else None,
            "status": status,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "latest_run_id": row["latest_run_id"],
            "runs": snapshots,
            "requests": requests,
            "_plan_id": row["plan_id"],
        }

    def list_projects(self, workspace_only=False):
        # A launched sample and the CLI smoke checks have durable run links.
        # Keep those records out of the project shelf without deleting history.
        where = ""
        params = ()
        if workspace_only:
            where = """WHERE EXISTS (SELECT 1 FROM requests q WHERE q.project_id=p.id)
                       OR NOT (
                          (p.name=? AND p.brief=?)
                          OR (p.brief=? AND EXISTS (
                            SELECT 1 FROM runs r WHERE r.project_id=p.id AND r.idempotency_key LIKE 'smoke-%'
                          ))
                       )"""
            params = (
                "Surface water · sample factory run",
                "Train and verify a classifier from synthetic evidence available at the fixture issue time.",
                "Engineering replay to test the factory pipeline",
            )
        with self.connect() as c:
            ids = [
                r[0]
                for r in c.execute(
                    f"SELECT p.id FROM projects p {where} ORDER BY p.updated_at DESC LIMIT 100",
                    params,
                )
            ]
        return [self.project(i) for i in ids]

    def pending_required(self, project_id, stage_id=None, configuration_only=False):
        query = "SELECT id,title FROM requests WHERE project_id=? AND required=1 AND status='pending'"
        args = [project_id]
        if stage_id is not None:
            query += " AND stage_id=?"
            args.append(stage_id)
        if configuration_only:
            query += " AND kind IN ('configuration','direction','dataset')"
        with self.connect() as c:
            return [dict(r) for r in c.execute(query, args)]

    def wait_for_request(self, rid, stage_id, detail):
        now = utcnow()
        with self.connect() as c:
            c.execute(
                "UPDATE runs SET status='waiting_for_input',updated_at=? WHERE id=?",
                (now, rid),
            )
            c.execute(
                "UPDATE stages SET status='waiting_for_input',detail=? WHERE run_id=? AND id=?",
                (detail, rid, stage_id),
            )
            self._event(c, rid, stage_id, "waiting_for_input", detail)

    def resume_waiting(self, rid, stage_id):
        now = utcnow()
        with self.connect() as c:
            c.execute(
                "UPDATE runs SET status='running',updated_at=? WHERE id=?", (now, rid)
            )
            c.execute(
                "UPDATE stages SET status='running',started_at=COALESCE(started_at,?),detail='Required checkpoint answered; continuing' WHERE run_id=? AND id=?",
                (now, rid, stage_id),
            )
            self._event(
                c,
                rid,
                stage_id,
                "running",
                "Required checkpoint answered; stage resumed",
            )

    def project_id_for_run(self, rid):
        with self.connect() as c:
            r = c.execute("SELECT project_id FROM runs WHERE id=?", (rid,)).fetchone()
        return r[0] if r else None
