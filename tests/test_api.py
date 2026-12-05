import csv
import json
import sys
import types
import time

from fastapi.testclient import TestClient

from orbitforge.api import create_app


def spec(**overrides):
    value = {
        "name": "Flood replay",
        "brief": "Check the fixture",
        "recipe_id": "surface-water",
        "seed": 7,
        "sample_count": 120,
        "issue_time": "2026-12-05T00:00:00Z",
        "stress": "none",
    }
    value.update(overrides)
    return value


def wait_run(client, rid):
    for _ in range(100):
        snap = client.get(f"/api/v1/runs/{rid}").json()
        if snap["status"] in {"failed", "succeeded"}:
            return snap
        time.sleep(0.01)
    raise AssertionError("worker did not finish the run")


def test_plan_and_idempotent_run(tmp_path, monkeypatch):
    def pipeline(s, output_dir, emit):
        for stage in (
            "spec",
            "ingest",
            "align",
            "dataset",
            "train",
            "verify",
            "release",
        ):
            emit(stage, "running", "started")
            emit(stage, "succeeded", "done")
        return {"summary": "ok", "artifacts": []}

    monkeypatch.setitem(
        sys.modules, "orbitforge.pipeline", types.SimpleNamespace(run_pipeline=pipeline)
    )
    with TestClient(create_app(tmp_path)) as client:
        plan = client.post("/api/v1/plans", json=spec()).json()
        assert plan["stages"][0]["id"] == "spec"
        first = client.post(
            "/api/v1/runs",
            json={"plan_id": plan["plan_id"]},
            headers={"Idempotency-Key": "same"},
        )
        again = client.post(
            "/api/v1/runs",
            json={"plan_id": plan["plan_id"]},
            headers={"Idempotency-Key": "same"},
        )
        assert (
            first.status_code == 202
            and first.json()["run_id"] == again.json()["run_id"]
        )
        wait_run(client, first.json()["run_id"])
        assert (
            client.get(f"/api/v1/runs/{first.json()['run_id']}/results").json()[
                "summary"
            ]
            == "ok"
        )
        assert client.get(f"/api/v1/runs/{first.json()['run_id']}/events").json()[
            "events"
        ]


def test_idempotency_key_cannot_cross_plans(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        a = client.post("/api/v1/plans", json=spec()).json()
        b = client.post("/api/v1/plans", json=spec(name="Other replay")).json()
        assert (
            client.post(
                "/api/v1/runs",
                json={"plan_id": a["plan_id"]},
                headers={"Idempotency-Key": "reuse"},
            ).status_code
            == 202
        )
        conflict = client.post(
            "/api/v1/runs",
            json={"plan_id": b["plan_id"]},
            headers={"Idempotency-Key": "reuse"},
        )
        assert (
            conflict.status_code == 409
            and conflict.json()["detail"]["code"] == "idempotency_conflict"
        )


def test_csv_ingestion_and_bad_csv(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ok = client.post(
            "/api/v1/datasets",
            json={"name": "sample", "csv": "signal,label\n1,0\n2,1\n"},
        )
        assert ok.status_code == 200 and ok.json()["row_count"] == 2
        bad = client.post("/api/v1/datasets", json={"name": "bad", "csv": "a,b\n1\n"})
        assert bad.status_code == 400 and bad.json()["detail"]["code"] == "invalid_csv"
        upload = ok.json()
        plan = client.post(
            "/api/v1/plans",
            json=spec(
                recipe_id="custom-csv",
                dataset_id=upload["dataset_id"],
                target_column="label",
                feature_columns=["signal"],
            ),
        )
        assert plan.status_code == 200
        assert plan.json()["mode"] == "user_dataset"


def test_example_csv_and_timestamp_validation(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        sample = client.get("/api/v1/examples/classifier.csv")
        assert sample.status_code == 200
        assert len(sample.text.splitlines()) == 181
        assert sample.text.startswith("signal,temperature,outcome")
        invalid = client.post(
            "/api/v1/plans", json=spec(issue_time="2026-01-20T00:00:00")
        )
        assert invalid.status_code == 422
        assert invalid.json()["detail"]["code"] == "validation_error"


def test_unknown_run_and_failed_run_retry(tmp_path, monkeypatch):
    calls = {"n": 0}

    def pipeline(s, output_dir, emit):
        calls["n"] += 1
        if calls["n"] == 1:
            emit("spec", "running", "start")
            raise RuntimeError("planned failure")
        for stage in (
            "spec",
            "ingest",
            "align",
            "dataset",
            "train",
            "verify",
            "release",
        ):
            emit(stage, "succeeded", "ok")
        return {"summary": "ok", "artifacts": []}

    monkeypatch.setitem(
        sys.modules, "orbitforge.pipeline", types.SimpleNamespace(run_pipeline=pipeline)
    )
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/v1/runs/not-a-run").status_code == 404
        p = client.post("/api/v1/plans", json=spec()).json()
        original = client.post("/api/v1/runs", json={"plan_id": p["plan_id"]}).json()
        assert wait_run(client, original["run_id"])["status"] == "failed"
        new = client.post(f"/api/v1/runs/{original['run_id']}/retry").json()
        assert new["retry_of"] == original["run_id"]
        assert new["run_id"] != original["run_id"]
        assert wait_run(client, new["run_id"])["status"] == "succeeded"
