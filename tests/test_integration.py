"""Independent coordinator checks against the real API, worker and pipeline."""

import hashlib
import time

import pytest
from fastapi.testclient import TestClient

from orbitforge.api import create_app
from orbitforge.store import Store


def spec(**overrides):
    return {
        "name": "Integration mission",
        "brief": "Exercise the actual factory",
        "recipe_id": "surface-water",
        "seed": 42,
        "sample_count": 240,
        "issue_time": "2026-12-05T00:00:00Z",
        "stress": "none",
        **overrides,
    }


def launch(client, mission):
    plan = client.post("/api/v1/plans", json=mission)
    assert plan.status_code == 200, plan.text
    response = client.post("/api/v1/runs", json={"plan_id": plan.json()["plan_id"]})
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run = client.get(f"/api/v1/runs/{run_id}").json()
        if run["status"] not in {"queued", "running"}:
            assert run["status"] == "succeeded", run
            result = client.get(f"/api/v1/runs/{run_id}/results")
            assert result.status_code == 200, result.text
            return run, result.json()
        time.sleep(0.02)
    pytest.fail("Actual factory run did not finish within 30 seconds")


@pytest.mark.parametrize("recipe", ["surface-water", "canopy-stress"])
def test_actual_factory_persisted_across_api_restart(tmp_path, recipe):
    app = create_app(data_dir=tmp_path)
    with TestClient(app) as client:
        run, result = launch(client, spec(recipe_id=recipe))
        assert run["completed_stages"] == run["total_stages"] == 7
        assert result["release"]["decision"] == "insufficient_evidence"
        assert len(result["test_cards"]) >= 3
        assert len({m["n_evaluation"] for m in result["models"]}) == 1
        for artifact in result["artifacts"]:
            response = client.get(
                f"/api/v1/runs/{run['run_id']}/artifacts/{artifact['filename']}"
            )
            assert response.status_code == 200
            assert hashlib.sha256(response.content).hexdigest() == artifact["sha256"]
        events = client.get(f"/api/v1/runs/{run['run_id']}/events").json()["events"]
        assert len(events) >= 14
    with TestClient(create_app(data_dir=tmp_path)) as client:
        restored = client.get(f"/api/v1/runs/{run['run_id']}").json()
        assert restored["result_available"]
        assert restored["last_event_seq"] == run["last_event_seq"]
        assert client.get(f"/api/v1/runs/{run['run_id']}/results").json() == result


def test_interrupted_run_replays_without_overwriting_prior_attempt(tmp_path):
    store = Store(tmp_path)
    store.save_plan("recovery-plan", spec())
    store.create_run("interrupted-run", "recovery-plan", spec())
    assert store.next_run()[0] == "interrupted-run"
    old_attempt = tmp_path / "runs/interrupted-run/attempt-1"
    old_attempt.mkdir(parents=True)
    (old_attempt / "checkpoint.txt").write_text("old attempt remains immutable")
    with TestClient(create_app(data_dir=tmp_path)) as client:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = client.get("/api/v1/runs/interrupted-run").json()
            if run["status"] == "succeeded":
                break
            time.sleep(0.02)
        assert run["status"] == "succeeded", run
        assert (
            old_attempt / "checkpoint.txt"
        ).read_text() == "old attempt remains immutable"
        assert (tmp_path / "runs/interrupted-run/attempt-2/result.json").is_file()
        events = client.get("/api/v1/runs/interrupted-run/events").json()["events"]
        assert any(e["type"] == "recovered" for e in events)


def test_real_degraded_candidate_fails_gate(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as client:
        _, result = launch(client, spec(stress="degraded_candidate"))
        assert any(g["status"] == "fail" for g in result["release"]["gates"])
        assert result["release"]["decision"] != "promote"


def test_generic_user_dataset_path(tmp_path):
    rows = ["signal,noise,target"]
    rows.extend(f"{i % 17},{i % 5},{int(i % 17 > 8)}" for i in range(180))
    with TestClient(create_app(data_dir=tmp_path)) as client:
        upload = client.post(
            "/api/v1/datasets",
            json={"name": "Original toy fixture", "csv": "\n".join(rows)},
        )
        assert upload.status_code == 200, upload.text
        run, result = launch(
            client,
            spec(
                recipe_id="custom-csv",
                dataset_id=upload.json()["dataset_id"],
                target_column="target",
                feature_columns=["signal", "noise"],
            ),
        )
        assert result["dataset"]["row_count"] == 180
        assert result["dataset"]["feature_names"] == ["signal", "noise"]
        assert run["mode"] == "user_dataset"
        assert result["release"]["decision"] == "insufficient_evidence"
