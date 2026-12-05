import hashlib
import json
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from orbitforge import amboseli, benchmark_pipeline
from orbitforge.amboseli_pipeline import EXPECTED_ROADS
from orbitforge.amboseli_trained_pipeline import RECIPE_ID
from orbitforge.api import create_app


@pytest.mark.parametrize("failure", [None, "benchmark", "coverage", "candidate"])
def test_trained_run_uses_fitted_model_and_withholds_on_failed_gate(
    tmp_path, monkeypatch, failure
):
    portable = {
        "feature_names": ["vv_db", "vh_db", "vv_minus_vh_db"],
        "schema_version": "test",
    }
    model_bytes = json.dumps(portable).encode()
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    window = {"key": "duringFlooding", "start": "2026-03-09", "end": "2026-03-20"}
    source_checksums = {name: "a" * 64 for name in amboseli.INPUT_FILENAMES}
    radar_checksums = {"march-rtc.json": "b" * 64, "march-rtc.tif": "c" * 64}
    reference = amboseli.ReplayInputs(
        roads={
            "features": [
                {"properties": {"id": road_id, "from": "base", "to": "incident"}}
                for road_id in sorted(EXPECTED_ROADS)
            ]
        },
        locations={
            "base": {"id": "base"},
            "incidents": [{"id": "marsh_report", "nearestNodeId": "incident"}],
        },
        mask={"source": "reference"},
        replay_cells={},
        input_checksums=source_checksums,
        source_window=window,
        mask_provenance={},
    )
    radar = SimpleNamespace(provenance={"input_checksums": radar_checksums})
    loads = []
    calls = []

    def train(spec, output, emit):
        assert spec["recipe_id"] == "flood-benchmark"
        assert (spec["seed"], spec["sample_count"], spec["neural_epochs"]) == (
            42,
            1200,
            80,
        )
        assert (spec["device"], spec["neural_backend"]) == ("cpu", "torch")
        for stage in [
            "spec",
            "ingest",
            "align",
            "dataset",
            "train",
            "verify",
            "release",
        ]:
            emit(stage, "running", "test")
            emit(stage, "succeeded", "test")
        emit(
            "node:release.decision", "succeeded", '{"detail":"test benchmark decision"}'
        )
        (output / "model.json").write_bytes(model_bytes)
        return {
            "dataset": {"id": "test-benchmark"},
            "test_cards": [],
            "models": [
                {"id": model_id, "artifact": "model.json"}
                for model_id in spec["model_ids"]
                if failure != "candidate" or model_id != "neural-mlp"
            ],
            "device": {
                "backend": "torch",
                "actual_device": "cpu",
                "gradient_epochs": 80,
            },
            "release": {
                "id": "benchmark-release",
                "decision": "benchmark_withheld"
                if failure == "benchmark"
                else "benchmark_pass",
                "model_id": "logistic-challenger",
                "model_sha256": model_hash,
                "gates": [
                    {
                        "name": "bench",
                        "status": "fail" if failure == "benchmark" else "pass",
                    }
                ],
                "reason": "test benchmark",
            },
            "runtime_graph": {"nodes": [], "edges": []},
        }

    def load_radar():
        loads.append("load")
        return radar

    def score(radar_input, model, replay, _):
        assert radar_input is radar and model == portable and replay is reference
        calls.append("scored")
        return {
            "mask": {"source": "model"},
            "summary": {
                "valid_cells": 1,
                "unknown_cells": 1,
                "total_cells": 2,
                "per_road_coverage": [
                    {
                        "road_id": road_id,
                        "valid_fraction": 1,
                        "corridor_valid_fraction": 0.9 if failure == "coverage" else 1,
                    }
                    for road_id in EXPECTED_ROADS
                ],
            },
            "predictions": {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[1, 1], [0, 1], [0, 0], [1, 1]]],
                        },
                        "properties": {
                            "cellId": str(index),
                            "probability": probability,
                            "classification": "unknown"
                            if probability is None
                            else "dry",
                            "window": "duringFlooding",
                        },
                    }
                    for index, probability in enumerate([0.2, None])
                ],
            },
        }

    def exposure(inputs, run_id):
        row_is_wet = inputs.mask["source"] == "reference"
        return {
            "schema_version": "orbitforge.road-exposure.v1",
            "run_id": run_id,
            "source_window": window,
            "input_checksums": source_checksums,
            "nearby_radius_m": 160,
            "roads": [
                {
                    "road_id": road_id,
                    "direct_probable_cells": int(row_is_wet),
                    "direct_possible_cells": 0,
                    "nearby_cells": 0,
                    "max_likelihood": 0.2,
                    "satellite_penalty_m": 0,
                    "blocked_best": row_is_wet,
                    "blocked_strict": row_is_wet,
                }
                for road_id in sorted(EXPECTED_ROADS)
            ],
        }

    def routes(_, artifact):
        blocked = artifact["roads"][0]["blocked_best"]
        route = {
            "status": "no_ground_route" if blocked else "route_found",
            "distance_meters": 0 if blocked else 100,
            "edge_ids": [] if blocked else [artifact["roads"][0]["road_id"]],
            "safety_class": "no_route" if blocked else "safe",
            "cost_m": None if blocked else 100,
        }
        return {"best_available": route, "strict_clear": route}

    monkeypatch.setattr(benchmark_pipeline, "run_benchmark_pipeline", train)
    monkeypatch.setattr(amboseli, "load_replay", lambda: reference)
    monkeypatch.setattr(amboseli, "build_road_exposure", exposure)
    monkeypatch.setattr(amboseli, "evaluate_routes", routes)
    monkeypatch.setitem(
        sys.modules,
        "orbitforge.march_radar",
        SimpleNamespace(load_march_radar=load_radar, score_march_radar=score),
    )
    with TestClient(create_app(tmp_path)) as client:
        launch = "/api/v1/workflows/amboseli-trained/runs"
        key = {"Idempotency-Key": "trained-roads"}
        response = client.post(launch, headers=key)
        assert response.status_code == 202
        assert response.json()["project_id"] == RECIPE_ID
        assert client.post(launch, headers=key).json() == response.json()
        run_id = response.json()["run_id"]
        prefix = f"/api/v1/runs/{run_id}"
        for _ in range(200):
            snapshot = client.get(prefix).json()
            if snapshot["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)
        assert snapshot["status"] == "succeeded", snapshot
        assert snapshot["completed_stages"] == 7
        assert (
            next(stage for stage in snapshot["stages"] if stage["id"] == "train")[
                "status"
            ]
            == "succeeded"
        )
        result = client.get(f"{prefix}/results").json()
        artifact_url = f"{prefix}/road-exposure"
        artifact_response = client.get(artifact_url)
        if failure is not None:
            assert result["release"]["decision"] == "road_exposure_withheld"
            assert artifact_response.status_code == 409
            assert (
                artifact_response.json()["detail"]["code"] == "road_exposure_withheld"
            )
            assert (
                loads == calls == []
                if failure in {"benchmark", "candidate"}
                else loads == ["load"] and calls == ["scored"]
            )
            assert any(card["status"] == "fail" for card in result["test_cards"])
            if failure == "coverage":
                findings = client.get(
                    f"{prefix}/artifacts/march-road-findings.json"
                ).json()
                assert set(findings["road_ids_with_unknown_coverage"]) == EXPECTED_ROADS
            return

        assert artifact_response.status_code == 200
        artifact = artifact_response.json()
        assert artifact["schema_version"] == "orbitforge.road-exposure.v2"
        assert (
            artifact["model"]["sha256"]
            == artifact["predictions"]["model_sha256"]
            == model_hash
        )
        assert artifact["predictions"]["run_id"] == run_id
        assert (
            artifact["predictions"]["features"][1]["properties"]["flood_probability"]
            is None
        )
        assert not artifact["roads"][0]["blocked_best"]
        assert artifact["reference_roads"][0]["blocked_best"]
        assert (
            result["route_comparison"]["model"]["best_available"]["distance_meters"]
            == 100
        )
        assert (
            result["route_comparison"]["reference"]["strict_clear"]["status"]
            == "no_ground_route"
        )
        portable_path = tmp_path / "runs" / run_id / "attempt-1" / "model.json"
        portable_path.write_bytes(model_bytes + b" ")
        assert (
            client.get(artifact_url).json()["detail"]["code"]
            == "road_exposure_integrity"
        )
