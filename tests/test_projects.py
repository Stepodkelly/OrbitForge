import sys
import time
import types
import threading

from fastapi.testclient import TestClient

from orbitforge.api import create_app
from orbitforge.store import Store


def test_workspace_shelf_keeps_user_projects_and_hides_smoke_history(tmp_path):
    store = Store(tmp_path)
    store.save_plan("plan", mission())
    spec = {**mission(), "brief": "Engineering replay to test the factory pipeline"}
    store.create_run("smoke", "plan", spec, "smoke-12345")
    store.create_run("user", "plan", spec, "launch-12345")
    assert len(store.list_projects()) == 2
    shelf = store.list_projects(workspace_only=True)
    assert [p["latest_run_id"] for p in shelf] == ["user"]
    assert store.snapshot("smoke")["run_id"] == "smoke"


def test_waiting_job_counts_toward_queue_capacity(tmp_path):
    store = Store(tmp_path)
    store.save_plan("plan", mission())
    store.create_run("one", "plan", mission())
    store.wait_for_request("one", "train", "Required input")
    store.create_run("two", "plan", mission())
    store.create_run("three", "plan", mission())
    import pytest

    with pytest.raises(RuntimeError, match="queue is full"):
        store.create_run("four", "plan", mission())


def test_required_checkpoint_added_during_stage_blocks_completion(
    tmp_path, monkeypatch
):
    entered = threading.Event()
    finish = threading.Event()

    def pipeline(spec, output_dir, emit):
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
            if stage == "train":
                entered.set()
                assert finish.wait(3)
            emit(stage, "succeeded", "done")
        return {"summary": "done", "artifacts": []}

    monkeypatch.setitem(
        sys.modules, "orbitforge.pipeline", types.SimpleNamespace(run_pipeline=pipeline)
    )
    with TestClient(create_app(tmp_path)) as client:
        plan = client.post("/api/v1/plans", json=mission()).json()
        run = client.post("/api/v1/runs", json={"plan_id": plan["plan_id"]}).json()
        assert entered.wait(3)
        project = client.post(
            f"/api/v1/projects/{run['project_id']}/requests",
            json={
                "title": "Late training review",
                "description": "Review candidate before this stage completes",
                "stage_id": "train",
                "required": True,
                "options": [{"id": "continue", "label": "Continue"}],
            },
        ).json()
        req = next(
            r for r in project["requests"] if r["title"] == "Late training review"
        )
        finish.set()
        waiting = wait_for(
            client,
            f"/api/v1/runs/{run['run_id']}",
            lambda r: r["status"] == "waiting_for_input",
        )
        assert (
            next(s for s in waiting["stages"] if s["id"] == "train")["finished_at"]
            is None
        )
        client.post(
            f"/api/v1/projects/{run['project_id']}/requests/{req['id']}/answer",
            json={"option_id": "continue"},
        )
        completed = wait_for(
            client,
            f"/api/v1/runs/{run['run_id']}",
            lambda r: r["status"] == "succeeded",
        )
        assert completed["completed_stages"] == 7


def mission(**updates):
    value = {
        "name": "Project mission",
        "brief": "Project gate test",
        "recipe_id": "surface-water",
        "seed": 12,
        "sample_count": 120,
        "issue_time": "2026-12-05T00:00:00Z",
        "stress": "none",
    }
    value.update(updates)
    return value


def wait_for(client, path, predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = client.get(path).json()
        if predicate(value):
            return value
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {path}")


def complete_pipeline(spec, output_dir, emit):
    for stage in ("spec", "ingest", "align", "dataset", "train", "verify", "release"):
        emit(stage, "running", "started")
        emit(stage, "succeeded", "done")
    return {"summary": "done", "artifacts": []}


def test_project_direction_configure_dataset_and_metadata(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        created = client.post(
            "/api/v1/projects",
            json={"name": "New project", "brief": "Mission planning"},
        )
        assert created.status_code == 200
        p = created.json()
        assert p["spec"] is None and p["runs"] == []
        direction = p["requests"][0]
        assert direction["kind"] == "direction" and direction["status"] == "pending"
        p = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{direction['id']}/answer",
            json={"option_id": "custom-csv"},
        ).json()
        assert p["spec"]["recipe_id"] == "custom-csv" and p["spec"]["seed"] == 42
        dataset = next(r for r in p["requests"] if r["kind"] == "dataset")
        assert dataset["status"] == "pending" and dataset["required"]
        p = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{dataset['id']}/answer",
            json={"option_id": "configure-dataset"},
        ).json()
        assert (
            next(r for r in p["requests"] if r["id"] == dataset["id"])["status"]
            == "pending"
        )
        upload = client.post(
            "/api/v1/datasets", json={"name": "toy", "csv": "x,y\n1,0\n2,1\n"}
        ).json()
        meta = client.get(f"/api/v1/datasets/{upload['dataset_id']}")
        assert meta.status_code == 200 and meta.json()["sha256"] == upload["sha256"]
        configured = client.post(
            f"/api/v1/projects/{p['project_id']}/configure",
            json=mission(
                recipe_id="custom-csv",
                dataset_id=upload["dataset_id"],
                target_column="y",
                feature_columns=["x"],
            ),
        )
        assert configured.status_code == 200, configured.text
        assert configured.json()["spec"]["dataset_id"] == upload["dataset_id"]
        assert all(r["status"] == "resolved" for r in configured.json()["requests"])
        assert (
            client.get("/api/v1/projects").json()["projects"][0]["project_id"]
            == p["project_id"]
        )


def test_fixture_fallback_and_resolved_answers_are_immutable(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Fallback project", "brief": "Choose a route"},
        ).json()
        direction = p["requests"][0]
        selected = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{direction['id']}/answer",
            json={"option_id": "custom-csv"},
        )
        assert selected.status_code == 200
        dataset = next(r for r in selected.json()["requests"] if r["kind"] == "dataset")
        chosen = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{dataset['id']}/answer",
            json={"option_id": "use-fixture"},
        )
        assert chosen.status_code == 200
        configured = client.post(
            f"/api/v1/projects/{p['project_id']}/configure", json=mission()
        )
        assert configured.status_code == 200, configured.text
        same = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{direction['id']}/answer",
            json={"option_id": "custom-csv"},
        )
        assert same.status_code == 200
        changed = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{direction['id']}/answer",
            json={"option_id": "surface-water", "note": "changed"},
        )
        assert changed.status_code == 409


def test_project_can_change_direction_for_future_runs(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "orbitforge.pipeline",
        types.SimpleNamespace(run_pipeline=complete_pipeline),
    )
    with TestClient(create_app(tmp_path)) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Evolving project", "brief": "Keep run history"},
        ).json()
        d = p["requests"][0]
        p = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{d['id']}/answer",
            json={"option_id": "surface-water"},
        ).json()
        p = client.post(
            f"/api/v1/projects/{p['project_id']}/configure", json=mission()
        ).json()
        launch = client.post(
            "/api/v1/runs", json={"project_id": p["project_id"]}
        ).json()
        completed = wait_for(
            client,
            f"/api/v1/runs/{launch['run_id']}",
            lambda x: x["status"] == "succeeded",
        )
        future = client.post(
            f"/api/v1/projects/{p['project_id']}/configure",
            json=mission(recipe_id="canopy-stress"),
        )
        assert future.status_code == 200, future.text
        latest = client.get(f"/api/v1/projects/{p['project_id']}").json()
        assert latest["spec"]["recipe_id"] == "canopy-stress"
        assert latest["runs"][0]["run_id"] == completed["run_id"]
        assert latest["runs"][0]["spec"]["recipe_id"] == "surface-water"


def test_required_checkpoint_waits_resumes_and_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "orbitforge.pipeline",
        types.SimpleNamespace(run_pipeline=complete_pipeline),
    )
    app = create_app(tmp_path)
    with TestClient(app) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Gate project", "brief": "Wait for review"},
        ).json()
        configured = client.post(
            f"/api/v1/projects/{p['project_id']}/configure", json=mission()
        ).json()
        gate = client.post(
            f"/api/v1/projects/{p['project_id']}/requests",
            json={
                "title": "Review evidence",
                "description": "Confirm source coverage before ingestion.",
                "stage_id": "ingest",
                "kind": "review",
                "required": True,
                "options": [
                    {"id": "accept", "label": "Accept"},
                    {"id": "hold", "label": "Hold"},
                ],
            },
        ).json()
        request = gate["requests"][-1]
        launched = client.post("/api/v1/runs", json={"project_id": p["project_id"]})
        assert launched.status_code == 202, launched.text
        rid = launched.json()["run_id"]
        waiting = wait_for(
            client, f"/api/v1/runs/{rid}", lambda x: x["status"] == "waiting_for_input"
        )
        assert waiting["stages"][1]["status"] == "waiting_for_input"
    # Lifespan shutdown leaves the waiting checkpoint persisted, not failed.
    store = Store(tmp_path)
    assert store.snapshot(rid)["status"] == "waiting_for_input"
    with TestClient(create_app(tmp_path)) as client:
        resumed = wait_for(
            client, f"/api/v1/runs/{rid}", lambda x: x["status"] == "waiting_for_input"
        )
        assert resumed["status"] == "waiting_for_input"
        answer = client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{request['id']}/answer",
            json={"option_id": "accept", "note": "Coverage checked"},
        )
        assert answer.status_code == 200
        finished = wait_for(
            client,
            f"/api/v1/runs/{rid}",
            lambda x: x["status"] in {"succeeded", "failed"},
        )
        assert (
            finished["status"] == "succeeded"
            and finished["project_id"] == p["project_id"]
        )
        events = client.get(f"/api/v1/runs/{rid}/events").json()["events"]
        assert any(e["type"] == "recovered" for e in events)
        assert any(e["type"] == "waiting_for_input" for e in events)
        assert any("resumed" in e["message"] for e in events)
        project = client.get(f"/api/v1/projects/{p['project_id']}").json()
        assert len(project["runs"]) == 1 and project["latest_run_id"] == rid


def test_direct_run_auto_project_retry_link_and_frozen_spec(tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky(spec, output_dir, emit):
        calls["n"] += 1
        if calls["n"] == 1:
            emit("spec", "running", "begin")
            raise RuntimeError("demonstration failure")
        return complete_pipeline(spec, output_dir, emit)

    monkeypatch.setitem(
        sys.modules, "orbitforge.pipeline", types.SimpleNamespace(run_pipeline=flaky)
    )
    with TestClient(create_app(tmp_path)) as client:
        plan = client.post("/api/v1/plans", json=mission()).json()
        original = client.post("/api/v1/runs", json={"plan_id": plan["plan_id"]}).json()
        fail = wait_for(
            client,
            f"/api/v1/runs/{original['run_id']}",
            lambda x: x["status"] == "failed",
        )
        assert fail["project_id"]
        p = client.get(f"/api/v1/projects/{fail['project_id']}").json()
        assert len(p["runs"]) == 1
        assert p["latest_run_id"] == original["run_id"]
        retried = client.post(f"/api/v1/runs/{original['run_id']}/retry").json()
        assert (
            retried["project_id"] == fail["project_id"]
            and retried["retry_of"] == original["run_id"]
        )
        assert (
            wait_for(
                client,
                f"/api/v1/runs/{retried['run_id']}",
                lambda x: x["status"] == "succeeded",
            )["spec"]
            == fail["spec"]
        )
        p = client.get(f"/api/v1/projects/{fail['project_id']}").json()
        assert len(p["runs"]) == 2 and p["latest_run_id"] == retried["run_id"]


def test_integrations_report_presence_only(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-return-this")
    monkeypatch.setenv("SHISA_API_KEY", "also-do-not-return-this")
    monkeypatch.delenv("SPACE_ID", raising=False)
    with TestClient(create_app(tmp_path)) as client:
        body = client.get("/api/v1/integrations").json()
        assert "do-not-return-this" not in str(body)
        assert "also-do-not-return-this" not in str(body)
        assert all(x["required"] is False for x in body["integrations"])
        assert any(
            x["id"] == "openai" and x["status"] == "available"
            for x in body["integrations"]
        )
        assert any(
            x["id"] == "shisa" and x["status"] == "available"
            for x in body["integrations"]
        )
        assert body["ai"]["cheap_provider"] == "shisa"
        assert body["ai"]["max_calls_per_run"] == 8
        assert body["hosting"]["provider"] == "local"
        assert body["hosting"]["credential_required_for_local_runs"] is False


def test_integrations_detect_hugging_face_space_without_token(tmp_path, monkeypatch):
    monkeypatch.setenv("SPACE_ID", "owner/private-space")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with TestClient(create_app(tmp_path)) as client:
        body = client.get("/api/v1/integrations").json()
    assert body["hosting"]["provider"] == "huggingface_spaces"
    assert body["hosting"]["status"] == "running_in_space"
    assert body["hosting"]["space_detected"] is True
    assert "owner/private-space" not in str(body)


def test_real_pipeline_wait_shutdown_does_not_fabricate_failed_stages(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        project = client.post(
            "/api/v1/projects",
            json={
                "name": "Real paused pipeline",
                "brief": "Keep shutdown separate from failure",
            },
        ).json()
        pid = project["project_id"]
        client.post(f"/api/v1/projects/{pid}/configure", json=mission())
        project = client.post(
            f"/api/v1/projects/{pid}/requests",
            json={
                "title": "Review before training",
                "description": "Continue the frozen plan when reviewed.",
                "stage_id": "train",
                "kind": "review",
                "required": True,
                "options": [
                    {"id": "continue", "label": "Continue", "description": "Proceed"}
                ],
            },
        ).json()
        req = next(r for r in project["requests"] if r["kind"] == "review")
        run = client.post("/api/v1/runs", json={"project_id": pid}).json()
        rid = run["run_id"]
        wait_for(
            client, f"/api/v1/runs/{rid}", lambda r: r["status"] == "waiting_for_input"
        )
    store = Store(tmp_path)
    assert (
        next(s for s in store.snapshot(rid)["stages"] if s["id"] == "train")["status"]
        == "waiting_for_input"
    )
    assert not any(e["type"] == "failed" for e in store.events(rid, 0))
    with TestClient(create_app(tmp_path)) as client:
        wait_for(
            client, f"/api/v1/runs/{rid}", lambda r: r["status"] == "waiting_for_input"
        )
        client.post(
            f"/api/v1/projects/{pid}/requests/{req['id']}/answer",
            json={"option_id": "continue"},
        )
        final = wait_for(
            client,
            f"/api/v1/runs/{rid}",
            lambda r: r["status"] in {"failed", "succeeded"},
            timeout=15,
        )
        assert final["status"] == "succeeded"
        assert client.get(f"/api/v1/runs/{rid}/results").json()["artifacts"]


def test_valid_mission_does_not_bypass_separate_configuration_decision(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        project = client.post(
            "/api/v1/projects",
            json={"name": "Configuration boundary", "brief": "Require explicit review"},
        ).json()
        pid = project["project_id"]
        decision = client.post(
            f"/api/v1/projects/{pid}/requests",
            json={
                "title": "Confirm external source permission",
                "description": "This is a separate required decision.",
                "stage_id": "ingest",
                "kind": "configuration",
                "required": True,
                "options": [
                    {
                        "id": "approve",
                        "label": "Approved",
                        "description": "Source reviewed",
                    }
                ],
            },
        ).json()
        req = next(r for r in decision["requests"] if r["kind"] == "configuration")
        configured = client.post(f"/api/v1/projects/{pid}/configure", json=mission())
        assert configured.status_code == 200
        remaining = next(
            r for r in configured.json()["requests"] if r["id"] == req["id"]
        )
        assert remaining["status"] == "pending"
        blocked = client.post("/api/v1/runs", json={"project_id": pid})
        assert blocked.status_code == 400
        answered = client.post(
            f"/api/v1/projects/{pid}/requests/{req['id']}/answer",
            json={"option_id": "approve"},
        )
        assert answered.status_code == 200
        assert (
            next(r for r in answered.json()["requests"] if r["id"] == req["id"])[
                "status"
            ]
            == "resolved"
        )
