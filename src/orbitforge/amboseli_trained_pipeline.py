"""Train, verify, export and apply a portable model to the March Amboseli AOI."""

import json
import math
import re
from dataclasses import replace

from . import amboseli_pipeline as replay_pipeline

RECIPE_ID = "amboseli-trained-roads"
PROJECT_ID = RECIPE_ID
PLAN_ID = "registered-amboseli-trained-roads-v1"
MODE = "public_trained_road_exposure"
SCHEMA = "orbitforge.road-exposure.v2"
RELEASED = replay_pipeline.RELEASED
WITHHELD = replay_pipeline.WITHHELD
ARTIFACT_NAME = replay_pipeline.ARTIFACT_NAME
SPEC = {
    "name": "Amboseli trained roads",
    "brief": (
        "Train flood-water models on Sen1Floods11 with event-disjoint evaluation. Apply the "
        "verified portable winner to March 2026 Sentinel-1 radar over Amboseli and compare "
        "model-derived exposure with the observed reference. Withhold the artifact if "
        "benchmark, input, coverage or policy checks fail."
    ),
    "recipe_id": RECIPE_ID,
    "issue_time": "2026-03-21T00:00:00Z",
    "seed": 42,
    "sample_count": 1200,
    "stress": "none",
    "model_ids": [
        "frequency-baseline",
        "logistic-challenger",
        "random-forest",
        "neural-mlp",
    ],
    "neural_backend": "torch",
    "device": "cpu",
    "neural_epochs": 80,
    "use_ai": False,
}
LIMITATIONS = [
    "Retrospective output for March 9–20, 2026, using local radar and a model trained on a public historical benchmark.",
    "Cross-region transfer and the reference product do not establish independent local accuracy or field passability.",
    "Predictions estimate surface water, including permanent water. They do not establish flood cause, depth or road conditions.",
    "The observed product is provided separately for comparison. It supplies no model inputs, training labels or thresholds.",
]


def release_metadata_is_valid(payload, run_id):
    from .amboseli import INPUT_FILENAMES

    if payload.get("schema_version") != SCHEMA or payload.get("run_id") != run_id:
        return False
    reference = {
        **payload,
        "schema_version": replay_pipeline.SCHEMA,
        "input_checksums": {
            name: payload["input_checksums"][name] for name in INPUT_FILENAMES
        },
        "roads": payload["reference_roads"],
    }
    model = payload["model"]
    predictions = payload["predictions"]
    coverage = payload["coverage"]
    return (
        replay_pipeline.release_metadata_is_valid(reference, run_id)
        and {row["road_id"] for row in reference["roads"]}
        == replay_pipeline.EXPECTED_ROADS
        and len(payload["roads"]) == len(replay_pipeline.EXPECTED_ROADS)
        and {row["road_id"] for row in payload["roads"]}
        == replay_pipeline.EXPECTED_ROADS
        and all(
            replay_pipeline._exposure_row_is_valid(row)
            and row["valid_coverage_fraction"] == 1
            and row["unknown_coverage_fraction"] == 0
            and row["corridor_valid_fraction"] == 1
            for row in payload["roads"]
        )
        and all(_is_sha256(digest) for digest in payload["input_checksums"].values())
        and {"march-rtc.json", "march-rtc.tif"} <= payload["input_checksums"].keys()
        and isinstance(model["id"], str)
        and _is_sha256(model["sha256"])
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,122}\.json", model["filename"])
        and predictions["type"] == "FeatureCollection"
        and _predictions_are_valid(predictions["features"], coverage)
        and predictions["model_sha256"] == model["sha256"]
        and predictions["run_id"] == run_id
    )


def _predictions_are_valid(features, coverage):
    if not _coverage_is_valid(coverage) or len(features) != coverage["total_cells"]:
        return False
    valid_count = 0
    cell_ids = set()
    for feature in features:
        properties = feature["properties"]
        probability = properties["flood_probability"]
        identifier = properties["cellId"]
        if (
            feature["type"] != "Feature"
            or feature["geometry"]["type"] not in {"Polygon", "MultiPolygon"}
            or not isinstance(identifier, str)
            or not identifier
            or identifier in cell_ids
            or properties["window"] != "duringFlooding"
            or properties["probability"] != probability
        ):
            return False
        if probability is not None and (
            type(probability) not in {int, float} or not 0 <= probability <= 1
        ):
            return False
        cell_ids.add(identifier)
        valid_count += probability is not None
    return valid_count == coverage["valid_cells"]


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _coverage(summary):
    total = summary["total_cells"]
    valid = summary["valid_cells"]
    coverage = {
        "valid_cells": valid,
        "unknown_cells": summary["unknown_cells"],
        "total_cells": total,
        "valid_fraction": valid / total if total else 0,
    }
    source = summary.get("source", {})
    native_count = source.get("native_total_samples", 0)
    if native_count:
        coverage["native_data_mask_valid_fraction"] = (
            source["native_data_mask_valid_samples"] / native_count
        )
        coverage["native_positive_pair_fraction"] = (
            source["native_positive_pair_samples"] / native_count
        )
    return coverage


def _coverage_is_valid(coverage):
    counts = tuple(
        coverage[name] for name in ("valid_cells", "unknown_cells", "total_cells")
    )
    valid, unknown, total = counts
    return (
        all(type(count) is int and count >= 0 for count in counts)
        and valid > 0
        and total == valid + unknown
        and math.isclose(coverage["valid_fraction"], valid / total, abs_tol=1e-6)
    )


def _route_policy_consistent(routes, artifact, inputs):
    exposure = {row["road_id"]: row for row in artifact["roads"]}
    edges = {
        feature["properties"]["id"]: feature["properties"]
        for feature in inputs.roads["features"]
    }
    from .amboseli import _endpoints

    origin, destination = _endpoints(inputs)
    for mode, block_key in (
        ("best_available", "blocked_best"),
        ("strict_clear", "blocked_strict"),
    ):
        route = routes[mode]
        if route["status"] == "no_ground_route":
            if (
                route["edge_ids"]
                or route["distance_meters"] != 0
                or route["cost_m"] is not None
            ):
                return False
            continue
        if (
            route["status"] != "route_found"
            or not route["edge_ids"]
            or route["distance_meters"] <= 0
            or route["cost_m"] < route["distance_meters"]
        ):
            return False
        current = origin
        for road_id in route["edge_ids"]:
            road = edges.get(road_id)
            if road is None or exposure[road_id][block_key]:
                return False
            endpoints = (road["from"], road["to"])
            if current not in endpoints:
                return False
            current = endpoints[1] if current == endpoints[0] else endpoints[0]
        if current != destination:
            return False
    return not (
        routes["best_available"]["status"] == "no_ground_route"
        and routes["strict_clear"]["status"] == "route_found"
    )


def run_trained_road_pipeline(spec, out, emit):
    from .amboseli import build_road_exposure, evaluate_routes, load_replay
    from .benchmark_pipeline import run_benchmark_pipeline
    from .pipeline import _json_bytes, _sha

    run_id = spec["_run_id"]
    nodes = {}

    def benchmark_event(stage, status, detail):
        if stage == "node:release.decision":
            node(
                "verify.benchmark-release",
                "Apply benchmark gates",
                ["stage:verify"],
                status,
                json.loads(detail)["detail"],
            )
            return
        if stage == "release" and status in {"running", "succeeded"}:
            return
        if stage == "verify" and status == "succeeded":
            return
        emit(stage, status, detail)

    def node(key, label, parents, status, detail):
        identity = f"node:{key}"
        kind = (
            "release-decision"
            if key.startswith("release.")
            else "trained-road-evaluation"
        )
        message = {
            "node_id": identity,
            "label": label,
            "parent_id": parents[0],
            "parent_ids": parents,
            "kind": kind,
            "depth": 0,
            "detail": str(detail)[:1200],
            "status": status,
        }
        emit(identity, status, json.dumps(message))
        nodes[identity] = {
            "id": identity,
            "label": label,
            "parent": parents[0],
            "parents": parents,
            "kind": kind,
            "depth": 0,
            "detail": message["detail"],
            "status": status,
        }
        return identity

    def save(filename, payload):
        (out / filename).write_bytes(_json_bytes(payload))

    def record(key, label, parents, function):
        identity = node(key, label, parents, "running", f"Running {label.lower()}.")
        try:
            data, detail, count = function()
            status = "pass"
        except Exception as error:  # noqa: BLE001 - Preserve failed findings and withhold.
            data, detail, count = None, f"{type(error).__name__}: {error}", 0
            status = "fail"
        node(key, label, parents, "succeeded" if status == "pass" else "failed", detail)
        cards.append(
            {
                "id": key,
                "name": label,
                "lead": "trained road replay",
                "status": status,
                "metric": "check passed",
                "value": int(status == "pass"),
                "baseline": 1,
                "detail": detail,
                "sample_count": count,
                "reproduction_command": "POST /api/v1/workflows/amboseli-trained/runs",
            }
        )
        return data, identity

    raw_benchmark_spec = {**spec, "recipe_id": "flood-benchmark"}
    benchmark = run_benchmark_pipeline(raw_benchmark_spec, out, benchmark_event)
    benchmark_release = benchmark["release"]
    save("benchmark-release.json", benchmark_release)
    if (out / "mission.json").is_file():
        (out / "mission.json").replace(out / "benchmark-mission.json")
    save(
        "mission.json",
        {key: value for key, value in spec.items() if not key.startswith("_")},
    )
    cards = []
    model_id = benchmark_release["model_id"]

    def verify_model():
        if (
            benchmark_release["decision"] != "benchmark_pass"
            or not benchmark_release["gates"]
            or not all(gate["status"] == "pass" for gate in benchmark_release["gates"])
        ):
            raise ValueError(
                "Benchmark gates withheld the fitted model before March inference"
            )
        completed_models = {model["id"] for model in benchmark["models"]}
        missing_models = set(spec["model_ids"]) - completed_models
        if missing_models:
            raise ValueError(
                "Required training branches did not complete: "
                + ", ".join(sorted(missing_models))
            )
        device = benchmark["device"]
        if (device["backend"], device["actual_device"], device["gradient_epochs"]) != (
            spec["neural_backend"],
            spec["device"],
            spec["neural_epochs"],
        ):
            raise ValueError(
                "Neural candidate did not complete the registered PyTorch CPU training"
            )
        winner = next(model for model in benchmark["models"] if model["id"] == model_id)
        filename = winner["artifact"]
        path = (out / filename).resolve()
        if path.parent != out.resolve() or path.suffix != ".json":
            raise ValueError(
                "Selected model must be a portable JSON artifact from this run"
            )
        raw = path.read_bytes()
        digest = _sha(raw)
        if digest != benchmark_release["model_sha256"]:
            raise ValueError(
                "Portable model SHA-256 differs from the benchmark release"
            )
        payload = json.loads(raw)
        supported_features = {"vv_db", "vh_db", "vv_minus_vh_db"}
        names = payload.get("feature_names")
        if (
            not names
            or not set(names) <= supported_features
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "Selected model does not have a compatible March radar feature schema"
            )
        return (
            (payload, {"id": model_id, "sha256": digest, "filename": filename}),
            f"Verified {len(spec['model_ids'])} completed training branches, {device['gradient_epochs']} PyTorch CPU epochs, and portable {model_id} SHA-256 and VV/VH features.",
            len(names),
        )

    def load_inputs():
        from .march_radar import load_march_radar

        reference = load_replay()
        radar = load_march_radar()
        return (
            (reference, radar),
            "Loaded March VV/VH radar and checksum-verified the separate observed reference.",
            len(reference.input_checksums),
        )

    def infer():
        from .march_radar import score_march_radar

        reference, radar = inputs
        result = score_march_radar(radar, model[0], reference, out)
        count = result["summary"]["valid_cells"]
        return (
            result,
            f"Ran {model_id} on aligned March radar and scored {count} valid cells.",
            count,
        )

    def measure_roads():
        reference, _ = inputs
        observed = build_road_exposure(reference, run_id)
        inferred = build_road_exposure(
            replace(reference, mask=inference["mask"]), run_id
        )
        summary = inference["summary"]
        coverage = _coverage(summary)
        road_coverage = {row["road_id"]: row for row in summary["per_road_coverage"]}
        if not _coverage_is_valid(coverage):
            raise ValueError("Invalid or empty March model coverage")
        for row in inferred["roads"]:
            valid_fraction = road_coverage[row["road_id"]]["valid_fraction"]
            row["valid_coverage_fraction"] = valid_fraction
            row["unknown_coverage_fraction"] = 1 - valid_fraction
            row["corridor_valid_fraction"] = road_coverage[row["road_id"]][
                "corridor_valid_fraction"
            ]
        missing = [
            row["road_id"]
            for row in inferred["roads"]
            if row["valid_coverage_fraction"] != 1
            or row["corridor_valid_fraction"] != 1
        ]
        save(
            "march-road-findings.json",
            {
                "model_roads": inferred["roads"],
                "reference_roads": observed["roads"],
                "coverage": coverage,
                "road_ids_with_unknown_coverage": missing,
            },
        )
        if missing:
            raise ValueError(
                "Incomplete March radar coverage on roads or their 160 m corridors: "
                + ", ".join(missing)
            )
        passed, count, detail, _ = replay_pipeline._test_road_ids(reference, inferred)
        if not passed:
            raise ValueError(detail)
        return (
            (inferred, observed),
            f"Measured water overlap with all {count} registered roads. Road and 160 m corridor coverage complete.",
            count,
        )

    def evaluate_route_policies():
        reference, _ = inputs
        inferred, observed = measured_roads
        routes = {
            "model": evaluate_routes(reference, inferred),
            "reference": evaluate_routes(reference, observed),
        }
        if not all(
            _route_policy_consistent(routes[mode], source, reference)
            for mode, source in zip(routes, measured_roads, strict=True)
        ):
            raise ValueError(
                "A route violated registered path or exclusion policy invariants"
            )
        save("march-route-findings.json", routes)
        detail = " ".join(
            f"{mode.title()} best: {items['best_available']['status']} ({items['best_available']['distance_meters']} m); strict: {items['strict_clear']['status']}."
            for mode, items in routes.items()
        )
        return routes, detail, 4

    model, model_node = record(
        "verify.portable-model",
        "Verify portable model",
        ["node:verify.benchmark-release"],
        verify_model,
    )
    inputs = inference = measured_roads = routes = None
    parents = [model_node]
    if model is not None:
        inputs, inputs_node = record(
            "verify.march-inputs",
            "Load March radar and reference evidence",
            [model_node],
            load_inputs,
        )
        parents.append(inputs_node)
    if inputs is not None:
        inference, inference_node = record(
            "verify.march-inference",
            "Apply exported model to March radar",
            [model_node, inputs_node],
            infer,
        )
        parents.append(inference_node)
    if inference is not None:
        measured_roads, roads_node = record(
            "verify.road-exposure",
            "Measure model-derived road exposure",
            [inference_node],
            measure_roads,
        )
        parents.append(roads_node)
    if measured_roads is not None:
        routes, route_node = record(
            "verify.route-policies",
            "Check route policy invariants",
            [roads_node],
            evaluate_route_policies,
        )
        parents.append(route_node)

    def build_payload():
        reference, radar = inputs
        inferred, observed = measured_roads
        summary = inference["summary"]
        predictions = inference["predictions"]
        for feature in predictions["features"]:
            properties = feature["properties"]
            properties["flood_probability"] = properties["probability"]
        predictions = {
            **predictions,
            "run_id": run_id,
            "model_sha256": model[1]["sha256"],
        }
        payload = {
            **inferred,
            "schema_version": SCHEMA,
            "input_checksums": {
                **reference.input_checksums,
                **radar.provenance["input_checksums"],
            },
            "reference_roads": observed["roads"],
            "predictions": predictions,
            "model": model[1],
            "coverage": _coverage(summary),
            "routes": routes,
            "radar_provenance": radar.provenance,
            "inference_policy": summary.get("inference_policy", {}),
            "inference_summary": {
                key: summary[key]
                for key in (
                    "grid_resolution_m",
                    "probability_histogram",
                    "predicted_water_cells",
                    "per_road_coverage",
                    "raster_sha256",
                    "aggregation",
                    "score_meaning",
                )
                if key in summary
            },
            "benchmark_release_id": benchmark_release["id"],
        }
        if not release_metadata_is_valid(payload, run_id):
            raise ValueError(
                "The assembled release failed the trained road artifact contract"
            )
        return (
            payload,
            "Bound verified model, March radar, observed comparison and grid predictions to this run.",
            len(inferred["roads"]),
        )

    payload = None
    if routes is not None:
        payload, binding_node = record(
            "verify.artifact-integrity",
            "Verify trained artifact provenance",
            [route_node],
            build_payload,
        )
        parents.append(binding_node)
    emit(
        "verify",
        "succeeded",
        f"Measured benchmark and March checks; {sum(c['status'] == 'pass' for c in cards)} of {len(cards)} trained-road checks passed.",
    )
    emit(
        "release",
        "running",
        "Apply measured benchmark, model, March coverage and road policy gates.",
    )
    release_key = "release.trained-road-exposure"
    node(
        release_key,
        "Decide trained road exposure release",
        ["stage:release", *parents],
        "running",
        "Deciding bounded artifact eligibility.",
    )
    accepted = payload is not None
    gates = [
        {
            "name": "Public benchmark release",
            "status": "pass"
            if benchmark_release["decision"] == "benchmark_pass"
            else "fail",
            "detail": benchmark_release["reason"],
        },
        *(
            {"name": card["name"], "status": card["status"], "detail": card["detail"]}
            for card in cards
        ),
    ]
    release = {
        "decision": RELEASED if accepted else WITHHELD,
        "reason": (
            f"All {len(gates)} required benchmark and March checks passed."
            if accepted
            else "The trained road artifact is withheld because a required gate did not pass."
        ),
        "model_id": model_id,
        "model_sha256": benchmark_release["model_sha256"],
        "benchmark_decision": benchmark_release["decision"],
        "benchmark_release_id": benchmark_release["id"],
        "scope": "amboseli_march_2026_trained_model_demonstration",
        "policy_version": "amboseli-trained-roads/v1",
        "limitations": LIMITATIONS,
        "operational_decision": "insufficient_evidence",
        "operational_reason": "Independent local road conditions and field passability were not validated.",
        "gates": gates,
    }

    def metadata(path):
        raw = path.read_bytes()
        return {
            "filename": path.name,
            "sha256": _sha(raw),
            "size_bytes": len(raw),
            "media_type": {
                ".geojson": "application/geo+json",
                ".png": "image/png",
                ".tif": "image/tiff; application=geotiff",
                ".csv": "text/csv",
                ".pt": "application/octet-stream",
            }.get(path.suffix, "application/json"),
        }

    if accepted:
        path = out / ARTIFACT_NAME
        path.write_text(
            json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        release["artifact"] = metadata(path)
    release["id"] = (
        "rel-" + _sha(_json_bytes({"run_id": run_id, "release": release}))[:20]
    )
    save("release.json", release)
    all_cards = benchmark["test_cards"] + cards
    save("test-cards.json", all_cards)
    node(
        release_key,
        "Decide trained road exposure release",
        ["stage:release", *parents],
        "succeeded" if accepted else "failed",
        release["reason"],
    )
    old_graph = benchmark["runtime_graph"]
    old_edges = [
        edge
        for edge in old_graph["edges"]
        if "node:release.decision" not in (edge["source"], edge["target"])
    ]
    graph = {
        "nodes": [
            entry
            for entry in old_graph["nodes"]
            if entry["id"] != "node:release.decision"
        ]
        + list(nodes.values()),
        "edges": old_edges
        + [
            {"source": parent, "target": entry["id"]}
            for entry in nodes.values()
            for parent in entry["parents"]
        ],
        "execution_mode": "parallel_benchmark_candidates_then_verified_march_inference",
    }
    save("runtime-graph.json", graph)
    artifacts = [
        metadata(path)
        for path in sorted(out.iterdir())
        if path.is_file() and path.name != "manifest.json"
    ]
    save(
        "manifest.json",
        {
            "schema_version": "factory-manifest/v2",
            "dataset_id": benchmark["dataset"]["id"],
            "release_id": release["id"],
            "artifacts": artifacts,
            "limitations": LIMITATIONS,
        },
    )
    emit("release", "succeeded", release["reason"])
    return {
        **benchmark,
        "dataset": {**benchmark["dataset"], "source_kind": MODE},
        "release": release,
        "runtime_graph": graph,
        "test_cards": all_cards,
        "artifacts": [*artifacts, metadata(out / "manifest.json")],
        "summary": release["reason"],
        "route_comparison": routes,
        "march_inference": None
        if inference is None
        else {
            "radar_provenance": inputs[1].provenance,
            "coverage": _coverage(inference["summary"]),
        },
    }
