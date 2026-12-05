import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from orbitforge import amboseli
from orbitforge.amboseli_pipeline import EXPECTED_ROADS
from orbitforge.api import create_app


@pytest.mark.parametrize("accept", [True, False])
def test_amboseli_registered_run_and_release(tmp_path, monkeypatch, accept):
    edges = [
        "base_to_ridge",
        "ridge_to_bypass",
        "bypass_to_eastern",
        "eastern_to_sinet",
    ]
    inputs = SimpleNamespace(
        roads={
            "features": [
                {"properties": {"id": edge}} for edge in sorted(EXPECTED_ROADS)
            ]
        },
        input_checksums={name: "a" * 64 for name in amboseli.INPUT_FILENAMES},
        source_window={
            "key": "duringFlooding",
            "start": "2026-03-09",
            "end": "2026-03-20",
        },
        mask_provenance={"scene_ids": ["recorded-scene"]},
    )
    monkeypatch.setattr(amboseli, "load_replay", lambda: inputs)

    def score(replay, run_id, *, progress):
        return {
            "schema_version": "orbitforge.road-exposure.v1",
            "run_id": run_id,
            "source_window": replay.source_window,
            "input_checksums": replay.input_checksums,
            "nearby_radius_m": 160,
            "roads": [
                {
                    "road_id": edge,
                    "direct_probable_cells": 0,
                    "direct_possible_cells": 1,
                    "nearby_cells": 1,
                    "max_likelihood": 0.5,
                    "satellite_penalty_m": 1,
                    "blocked_best": False,
                    "blocked_strict": True,
                }
                for edge in sorted(EXPECTED_ROADS)
            ],
        }

    together = threading.Barrier(2, timeout=3)

    def measure(_, payload):
        together.wait()
        return [
            {
                **road,
                "length_m": 100,
                "direct_probable_overlap_m": 0,
                "direct_possible_overlap_m": 20,
                "direct_any_overlap_m": 20,
                "within_160m_overlap_m": 100,
            }
            for road in payload["roads"]
        ]

    def evaluate(*_):
        together.wait()
        return {
            "best_available": {
                "status": "route_found",
                "distance_meters": 9006 if accept else 22,
                "safety_class": "unsafe",
                "edge_ids": edges,
            },
            "strict_clear": {"status": "no_ground_route", "edge_ids": []},
        }

    monkeypatch.setattr(amboseli, "build_road_exposure", score)
    monkeypatch.setattr(amboseli, "compute_road_measurements", measure)
    monkeypatch.setattr(amboseli, "evaluate_routes", evaluate)
    with TestClient(create_app(tmp_path)) as client:
        origin = "http://127.0.0.1:5174"
        launch = "/api/workflows/amboseli/runs"
        headers = {"Idempotency-Key": "same-request", "Origin": origin}
        preflight = client.options(
            launch,
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Idempotency-Key",
            },
        )
        assert preflight.status_code == 200
        response = client.post(launch, headers=headers)
        assert response.status_code == 202
        assert response.headers["access-control-allow-origin"] == origin
        assert client.post(launch, headers=headers).json() == response.json()
        run_id = response.json()["run_id"]
        prefix = f"/api/v1/runs/{run_id}"
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            snap = client.get(prefix).json()
            if snap["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)
        assert snap["status"] == "succeeded", snap
        assert snap["completed_stages"] == 7
        assert (
            next(stage for stage in snap["stages"] if stage["id"] == "train")["status"]
            == "skipped"
        )
        result = client.get(f"{prefix}/results").json()
        assert [card["status"] for card in result["test_cards"]] == [
            "pass",
            "pass",
            "pass",
            "pass" if accept else "fail",
        ]
        events = client.get(f"{prefix}/events").json()["events"]
        join = next(
            event
            for event in events
            if event["stage_id"] == "node:release.road-exposure"
        )
        assert len(json.loads(join["message"])["parent_ids"]) == 5

        exposure = f"/api/runs/{run_id}/road-exposure"
        response = client.get(exposure, headers={"Origin": origin})
        download = f"{prefix}/artifacts/road-exposure.json"
        if accept:
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin
            assert response.json()["run_id"] == run_id
            assert client.get(download).content == response.content
            artifact = tmp_path / "runs" / run_id / "attempt-1" / "road-exposure.json"
            artifact.write_bytes(artifact.read_bytes() + b" ")
            assert (
                client.get(exposure).json()["detail"]["code"]
                == "road_exposure_integrity"
            )
            assert client.get(download).status_code == 500
            artifact.unlink()
            assert client.get(exposure).status_code == 500
            assert client.get(exposure).json()["detail"]["code"] == "road_exposure_integrity"
        else:
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "road_exposure_withheld"
            assert client.get(download).status_code == 409
            findings = client.get(f"{prefix}/artifacts/replay-findings.json").json()
            assert findings["route_policies"]["best_available"]["distance_meters"] == 22
