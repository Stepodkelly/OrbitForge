import json
import urllib.error
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from orbitforge.agents import (
    PipelineProposal,
    ProviderUnavailable,
    plan_from_brief,
    structured_call,
    synthesize,
)
from orbitforge.api import create_app


def test_missing_credential_and_local_planner_are_honest(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderUnavailable, match="not configured"):
        plan_from_brief("Map flood water")
    plan = plan_from_brief("Map flood water", live=False)
    assert plan["recipe_id"] == "flood-benchmark"
    assert plan["mode"] == "local_registered_recipe_rules"
    assert plan_from_brief("Build a music website", live=False)[
        "unsupported_requirements"
    ]


def test_structured_response_request_and_error_redaction(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-never-log")
    payload = {
        "recipe_id": "flood-benchmark",
        "rationale": "radar",
        "model_ids": ["frequency-baseline", "logistic-challenger"],
        "information_needed": [],
        "unsupported_requirements": [],
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, _):
            return json.dumps(
                {
                    "status": "completed",
                    "output": [
                        {
                            "content": [
                                {"type": "output_text", "text": json.dumps(payload)}
                            ]
                        }
                    ],
                }
            ).encode()

    with patch("urllib.request.urlopen", return_value=Response()) as send:
        result = plan_from_brief("Map flood water")
        assert result["mode"] == "live_openai"
        request = send.call_args.args[0]
        body = json.loads(request.data)
        assert body["text"]["format"]["strict"] is True and body["store"] is False
        assert "test-secret" not in request.data.decode()
    error = urllib.error.HTTPError(
        "https://api.openai.com", 401, "test-secret-never-log", {}, None
    )
    with patch("urllib.request.urlopen", side_effect=error):
        with pytest.raises(ProviderUnavailable) as caught:
            structured_call(PipelineProposal, "test", {})
        assert "test-secret" not in str(caught.value)


def test_synthesis_rejects_invented_evidence(monkeypatch):
    from orbitforge.agents import EvidenceSynthesis

    monkeypatch.setattr(
        "orbitforge.agents.structured_call",
        lambda *a, **k: EvidenceSynthesis(
            summary="claimed",
            cited_card_ids=["fabricated"],
            unresolved=[],
            recommended_next_action="review",
        ),
    )
    events = []
    result = synthesize([{"id": "measured"}], lambda *e: events.append(e))
    assert result["status"] == "unavailable"
    assert events[-1][1] == "failed"


def test_api_benchmark_plan_label_review_and_node_events(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(create_app(tmp_path)) as client:
        assert (
            client.post(
                "/api/v1/interpret", json={"brief": "Map flood water"}
            ).status_code
            == 503
        )
        assert (
            client.post(
                "/api/v1/interpret", json={"brief": "Map flood water", "live": False}
            ).json()["recipe_id"]
            == "flood-benchmark"
        )
        upload = client.post(
            "/api/v1/datasets", json={"name": "labels", "csv": "x,y\n1,0\n2,1\n"}
        ).json()
        did = upload["dataset_id"]
        review = client.post(
            f"/api/v1/datasets/{did}/review",
            json={
                "source": "https://example.org/source",
                "license": "CC BY 4.0",
                "reviewer": "Test reviewer",
                "method": "Manually compared sample labels with source records",
                "attestation": "I reviewed label provenance; this is not independent operational validation",
            },
        ).json()["label_review"]
        assert (
            review["status"] == "reviewer_attested"
            and review["independently_validated"] is False
        )
        assert review["dataset_sha256"] == upload["sha256"]
        spec = {
            "name": "Real flood",
            "brief": "Map flood water",
            "recipe_id": "flood-benchmark",
            "seed": 42,
            "sample_count": 1200,
            "issue_time": "2026-12-05T00:00:00Z",
        }
        plan = client.post("/api/v1/plans", json=spec)
        assert plan.status_code == 200 and plan.json()["mode"] == "public_benchmark"
        store = client.app.state.store
    # Exercise persisted events after the API worker is stopped; offline tests
    # must never accidentally enqueue a real public download in the background.
    rid, _ = store.create_run(
        "node-event-test", plan.json()["plan_id"], plan.json()["spec"]
    )
    store.node_event(rid, "node:train.neural-mlp", "running", "real training")
    assert store.events(rid, 0)[-1]["stage_id"] == "node:train.neural-mlp"
    assert store.snapshot(rid)["completed_stages"] == 0


def test_unsupported_project_brief_creates_required_review(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Bounded plan", "brief": "Build a music website"},
        ).json()
        response = client.post(
            f"/api/v1/projects/{p['project_id']}/interpret",
            json={"brief": "Build a music website", "live": False},
        )
        assert (
            response.status_code == 200 and response.json()["unsupported_requirements"]
        )
        project = client.get(f"/api/v1/projects/{p['project_id']}").json()
        requests = [
            r
            for r in project["requests"]
            if r["title"] == "Review coordinator information needs"
        ]
        assert (
            len(requests) == 1
            and requests[0]["required"]
            and requests[0]["stage_id"] == "spec"
        )
        client.post(
            f"/api/v1/projects/{p['project_id']}/interpret",
            json={"brief": "Build a music website", "live": False},
        )
        assert (
            len(client.get(f"/api/v1/projects/{p['project_id']}").json()["requests"])
            == 2
        )


def test_reviewed_draft_can_revise_recipe_without_rewriting_decision(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        p = client.post(
            "/api/v1/projects",
            json={"name": "Revised project", "brief": "Review new direction"},
        ).json()
        old = p["requests"][0]
        client.post(
            f"/api/v1/projects/{p['project_id']}/requests/{old['id']}/answer",
            json={"option_id": "surface-water"},
        )
        spec = {
            "name": "Revised benchmark",
            "brief": "Map radar water",
            "recipe_id": "flood-benchmark",
            "seed": 42,
            "sample_count": 1200,
            "issue_time": "2026-12-05T00:00:00Z",
        }
        configured = client.post(
            f"/api/v1/projects/{p['project_id']}/configure", json=spec
        )
        assert configured.status_code == 200, configured.text
        directions = [
            r for r in configured.json()["requests"] if r["kind"] == "direction"
        ]
        assert len(directions) == 2
        assert (
            directions[0]["id"] == old["id"]
            and directions[0]["answer"]["option_id"] == "surface-water"
        )
        assert (
            directions[1]["answer"]["option_id"] == "flood-benchmark"
            and directions[1]["status"] == "resolved"
        )
