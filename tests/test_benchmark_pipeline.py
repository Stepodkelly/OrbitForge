"""Offline orchestration checks; generated arrays are test fixtures, never demo data."""

import hashlib
import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from orbitforge.pipeline import run_pipeline


def fixture_bundle():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int)
    splits = np.array(["train"] * 200 + ["development"] * 100 + ["evaluation"] * 100)
    groups = np.array(["a"] * 100 + ["b"] * 100 + ["c"] * 100 + ["d"] * 100)
    y[-100:] = 0  # Degenerate evaluation must be withheld despite high accuracy.
    coords = np.column_stack((np.linspace(30, 31, 400), np.linspace(100, 101, 400)))
    scene = {
        "scene_id": "offline-fixture",
        "event": "d",
        "split": "evaluation",
        "features": x[-100:].reshape(10, 10, 3),
        "valid_mask": np.ones((10, 10), bool),
        "sensor_valid_mask": np.ones((10, 10), bool),
        "transform": from_origin(100, 31, 0.01, 0.01),
        "crs": "EPSG:4326",
        "bounds": (100, 30.9, 100.1, 31),
    }
    return {
        "feature_names": ["vv_db", "vh_db", "vv_minus_vh_db"],
        "X": x,
        "y": y,
        "splits": splits,
        "groups": groups,
        "coords": coords,
        "row_ids": [f"test-{i}" for i in range(400)],
        "source_manifest": {"dataset": "offline-generated-test-fixture", "repairs": []},
        "scenes": [scene],
        "limitations": ["Generated test fixture; no scientific claim."],
    }


def test_real_pipeline_contract_and_degenerate_evaluation_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    events = []
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "sample_count": 400,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "use_ai": False,
        },
        tmp_path,
        lambda *e: events.append(e),
    )
    assert result["release"]["decision"] == "benchmark_withheld"
    assert result["release"]["operational_decision"] == "insufficient_evidence"
    gates = {g["name"]: g["status"] for g in result["release"]["gates"]}
    assert gates["both_class_coverage"] == "inconclusive"
    assert gates["evaluation_event_coverage"] == "inconclusive"
    assert gates["portable_export_matches_trained_predictor"] == "pass"
    assert result["release"]["evaluation_confusion"]["water_recall"] is None
    assert result["synthesis"]["status"] == "disabled"
    ids = {n["id"] for n in result["runtime_graph"]["nodes"]}
    assert "node:train.logistic-challenger" in ids
    assert all(
        e["source"] in ids or e["source"].startswith("stage:")
        for e in result["runtime_graph"]["edges"]
    )
    edge_pairs = [(e["source"], e["target"]) for e in result["runtime_graph"]["edges"]]
    assert len(edge_pairs) == len(set(edge_pairs))
    selection_event = next(
        event
        for event in events
        if event[0] == "node:train.selection" and event[1] == "running"
    )
    selection_payload = json.loads(selection_event[2])
    assert selection_payload["parent_ids"]
    assert all(parent in ids for parent in selection_payload["parent_ids"])
    assert len({m["n_evaluation"] for m in result["models"]}) == 1
    for a in result["artifacts"]:
        raw = (tmp_path / a["filename"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == a["sha256"]
    raster = next(a for a in result["artifacts"] if a["filename"].endswith(".tif"))
    with rasterio.open(tmp_path / raster["filename"]) as dataset:
        assert str(dataset.crs) == "EPSG:4326"
        assert dataset.shape == (10, 10)
        assert np.isfinite(dataset.read(1)).all()
    split = json.loads((tmp_path / "split.json").read_text())
    assert split["evaluation_used_for_selection"] is False


def test_missing_key_is_not_reported_as_live_agents(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    events = []
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "use_ai": True,
        },
        tmp_path,
        lambda *e: events.append(e),
    )
    assert result["synthesis"]["status"] == "unavailable"
    assert not any("ai-" in event[0] for event in events)


def test_exported_model_mismatch_blocks_release(tmp_path, monkeypatch):
    from orbitforge.workbench import train_candidates

    def corrupt_export(*args, **kwargs):
        trained = train_candidates(*args, **kwargs)
        selected = next(m for m in trained["models"] if m["id"] == trained["winner_id"])
        path = args[5] / selected["artifact"]
        model = json.loads(path.read_text())
        assert model["kind"] == "standardized_logistic_regression"
        model["intercept"] += 100
        path.write_text(json.dumps(model))
        return trained

    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    monkeypatch.setattr("orbitforge.workbench.train_candidates", corrupt_export)
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
        },
        tmp_path,
        lambda *e: None,
    )
    gate = next(
        g
        for g in result["release"]["gates"]
        if g["name"] == "portable_export_matches_trained_predictor"
    )
    assert (
        gate["status"] == "fail"
        and result["release"]["decision"] == "benchmark_withheld"
    )


def test_inconclusive_required_diagnostics_cannot_pass_release(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    monkeypatch.setattr(
        "orbitforge.blindspots.investigate",
        lambda *a, **k: {
            "test_cards": [
                {
                    "id": "spatial-diagnostic",
                    "name": "Spatial diagnostic unavailable",
                    "lead": "spatial",
                    "status": "inconclusive",
                    "sample_count": 0,
                    "metric": "diagnostic_completed",
                    "value": None,
                    "baseline": None,
                    "detail": "Diagnostic raised an error",
                    "reproduction_command": "uv run pytest",
                }
            ],
            "nodes": [],
            "edges": [],
            "findings": [],
            "repairs": [],
        },
    )
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
        },
        tmp_path,
        lambda *e: None,
    )
    gate = next(
        g
        for g in result["release"]["gates"]
        if g["name"] == "required_diagnostics_completed"
    )
    assert (
        gate["status"] == "inconclusive"
        and result["release"]["decision"] == "benchmark_withheld"
    )


def test_controlled_sensor_dropout_records_real_finding_repair_and_retest(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    events = []
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "sample_count": 400,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "stress": "sensor_dropout",
        },
        tmp_path,
        lambda *event: events.append(event),
    )
    loop = json.loads((tmp_path / "repair-loop.json").read_text())
    assert loop["finding"]["type"] == "measured_anomaly"
    assert loop["finding"]["kind"] == "feature_dropout"
    assert loop["finding"]["delta"] > 0
    assert loop["repair"]["status"] == "succeeded"
    assert loop["retest"]["test_cards"]
    assert loop["accepted"]
    assert loop["evaluation_used_for_repair_or_acceptance"] is False
    assert all(
        not check_id.startswith("retest-") for check_id in loop["resolved_check_ids"]
    )
    assert set(loop["resolved_check_ids"]) <= {
        "robustness-optional-dropout",
        *[
            card["replay_of"]
            for card in loop["retest"]["test_cards"]
            if card.get("replay_of")
        ],
    }
    retest = next(
        c
        for c in loop["retest"]["test_cards"]
        if c.get("replay_scope") == "targeted_finding"
    )
    assert retest["status"] == "pass"
    assert any(event[0] == "node:repair.sensor-dropout-vh_db" for event in events)
    assert any(event[0] == "node:retest.1.robustness" for event in events)
    graph_ids = {node["id"] for node in result["runtime_graph"]["nodes"]}
    assert "node:release.decision" in graph_ids
    assert "node:repair.sensor-dropout-vh_db" in graph_ids
    assert json.loads((tmp_path / "training-design.json").read_text())[
        "baseline_forced"
    ]


def test_repair_spatial_retest_failure_remains_release_blocking(tmp_path, monkeypatch):
    from orbitforge.blindspots import investigate as real_investigate

    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )

    def spatial_failure_on_retest(*args, **kwargs):
        result = real_investigate(*args, **kwargs)
        if kwargs.get("node_prefix") == "retest.1":
            card = next(c for c in result["test_cards"] if c["lead"] == "spatial")
            card["status"] = "fail"
            card["detail"] = (
                "Injected regression fixture: repaired candidate spatial slice failure."
            )
        return result

    monkeypatch.setattr("orbitforge.blindspots.investigate", spatial_failure_on_retest)
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "sample_count": 400,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "stress": "sensor_dropout",
        },
        tmp_path,
        lambda *event: None,
    )
    assert result["repair_loop"]["accepted"]
    diagnostic_gate = next(
        g
        for g in result["release"]["gates"]
        if g["name"] == "development_diagnostic_failures"
    )
    assert diagnostic_gate["status"] == "fail"
    assert any(
        "spatial" in c["id"] and c["status"] == "fail" for c in result["test_cards"]
    )


def test_live_join_events_match_deduplicated_runtime_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "orbitforge.benchmark.prepare_flood_benchmark", lambda *a: fixture_bundle()
    )
    monkeypatch.setattr("orbitforge.agents.configuration", lambda: {"configured": True})
    monkeypatch.setattr(
        "orbitforge.agents.investigation_provider",
        lambda _emit: lambda _lead, _summary: [],
    )

    def design(spec, emit):
        for index in range(1, 4):
            node = f"node:train.design.reviewer-{index}"
            emit(node, "running", "review")
            emit(node, "succeeded", "reviewed")
        node = "node:train.design.selection"
        emit(node, "running", "select")
        emit(node, "succeeded", "selected")
        return {
            "status": "completed",
            "selected_model_ids": ["logistic-challenger"],
            "hyperparameters": {},
            "rationale": "fixture",
            "provider": "test",
            "proposals": [],
        }

    def synthesis(_cards, emit):
        node = "node:verify.synthesis"
        emit(node, "running", "synthesis")
        emit(node, "succeeded", "synthesized")
        return {"status": "completed", "detail": "fixture"}

    monkeypatch.setattr("orbitforge.agents.design_training", design)
    monkeypatch.setattr("orbitforge.agents.synthesize", synthesis)
    events = []
    result = run_pipeline(
        {
            "recipe_id": "flood-benchmark",
            "seed": 12,
            "sample_count": 400,
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "use_ai": True,
            "stress": "sensor_dropout",
        },
        tmp_path,
        lambda *event: events.append(event),
    )
    graph = result["runtime_graph"]
    by_id = {node["id"]: node for node in graph["nodes"]}
    edge_pairs = [(edge["source"], edge["target"]) for edge in graph["edges"]]
    assert len(edge_pairs) == len(set(edge_pairs))
    payloads = {
        event[0]: json.loads(event[2])
        for event in events
        if event[0].startswith("node:") and event[2].startswith("{")
    }
    for node_id in (
        "node:train.design.selection",
        "node:train.selection",
        "node:verify.synthesis",
    ):
        assert node_id in payloads
        payload = payloads[node_id]
        assert payload["parent_ids"]
        assert all(parent in by_id for parent in payload["parent_ids"])
        assert all(
            {"source": parent, "target": node_id} in graph["edges"]
            for parent in payload["parent_ids"]
        )
    assert any(
        parent.startswith("node:retest.1.")
        for parent in payloads["node:verify.synthesis"]["parent_ids"]
    )
