"""Registered retrospective road-exposure replay and measured release policy."""

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor

RECIPE_ID = "amboseli-road-exposure"
PROJECT_ID = "amboseli-road-exposure"
PLAN_ID = "registered-amboseli-road-exposure-v1"
ARTIFACT_NAME = "road-exposure.json"
SCHEMA = "orbitforge.road-exposure.v1"
RELEASED = "road_exposure_released"
WITHHELD = "road_exposure_withheld"
EXPECTED_ROADS = frozenset(
    {
        "base_to_central",
        "central_to_eastern",
        "eastern_to_sinet",
        "base_to_ridge",
        "ridge_to_bypass",
        "bypass_to_eastern",
        "central_to_north",
        "north_to_causeway",
        "eastern_to_north",
        "base_to_hill",
        "central_to_west",
    }
)
SPEC = {
    "name": "Amboseli road exposure",
    "brief": (
        "Replay March 2026 satellite road exposure for Amboseli. Verify that the best-available "
        "policy finds the 9,006 m route flagged unsafe and strict-clear finds no ground route. "
        "Withhold the derived artifact if required evidence or any measured release check fails."
    ),
    "recipe_id": RECIPE_ID,
    "seed": 0,
    "sample_count": 120,
    "issue_time": "2026-03-21T00:00:00Z",
    "stress": "none",
    "use_ai": False,
}
LIMITATIONS = [
    "Retrospective evidence for the registered March 2026 window.",
    "Satellite-derived exposure and route policy checks do not establish field passability.",
    "The replay uses fixed evidence and deterministic scoring. No model fitting was performed.",
]


def release_metadata_is_valid(payload, run_id):
    from .amboseli import EXPECTED_SOURCE_WINDOW, INPUT_FILENAMES, SOURCE_WINDOW

    checksums = payload.get("input_checksums")
    roads = payload.get("roads")
    window = payload.get("source_window")
    if not isinstance(window, dict) or window.get("key") != SOURCE_WINDOW:
        return False
    valid_window = (window.get("start"), window.get("end")) == EXPECTED_SOURCE_WINDOW
    return (
        payload.get("schema_version") == SCHEMA
        and payload.get("run_id") == run_id
        and valid_window
        and payload.get("nearby_radius_m") == 160
        and isinstance(checksums, dict)
        and checksums.keys() == set(INPUT_FILENAMES)
        and all(
            isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha)
            for sha in checksums.values()
        )
        and isinstance(roads, list)
        and bool(roads)
        and all(_exposure_row_is_valid(row) for row in roads)
        and len({row["road_id"] for row in roads}) == len(roads)
    )


def _exposure_row_is_valid(row):
    if not isinstance(row, dict):
        return False
    road_id = row.get("road_id")
    likelihood = row.get("max_likelihood")
    return (
        isinstance(road_id, str)
        and bool(road_id)
        and all(
            type(row.get(key)) is int and row[key] >= 0
            for key in (
                "direct_probable_cells",
                "direct_possible_cells",
                "nearby_cells",
                "satellite_penalty_m",
            )
        )
        and type(likelihood) in {int, float}
        and 0 <= likelihood <= 1
        and row.get("blocked_best") is (row["direct_probable_cells"] > 0)
        and row.get("blocked_strict")
        is bool(row["direct_probable_cells"] or row["direct_possible_cells"])
    )


def _test_provenance(inputs, payload, run_id):
    from .amboseli import EXPECTED_SOURCE_WINDOW, INPUT_FILENAMES

    passed = (
        release_metadata_is_valid(payload, run_id)
        and inputs.input_checksums.keys() == set(INPUT_FILENAMES)
        and payload["input_checksums"] == inputs.input_checksums
        and payload["source_window"] == inputs.source_window
        and bool(inputs.mask_provenance.get("scene_ids"))
    )
    start, end = EXPECTED_SOURCE_WINDOW
    return (
        passed,
        len(inputs.input_checksums),
        (
            f"{len(inputs.input_checksums)} of {len(INPUT_FILENAMES)} expected inputs read. "
            f"Checked checksums, scene references and the {start} to {end} source window."
        ),
        None,
    )


def _test_road_ids(inputs, payload):
    source_ids = [feature["properties"]["id"] for feature in inputs.roads["features"]]
    output_ids = [row["road_id"] for row in payload["roads"]]
    missing = EXPECTED_ROADS - set(output_ids)
    surplus = set(output_ids) - EXPECTED_ROADS
    passed = set(source_ids) == set(output_ids) == EXPECTED_ROADS and len(
        source_ids
    ) == len(output_ids) == len(EXPECTED_ROADS)
    detail = f"Compared {len(output_ids)} result IDs and {len(source_ids)} input IDs against {len(EXPECTED_ROADS)} registered roads."
    if missing:
        detail += " Missing roads: " + ", ".join(sorted(missing)) + "."
    if surplus:
        detail += " Unexpected roads: " + ", ".join(sorted(surplus)) + "."
    if not passed and not missing and not surplus:
        detail += " Source IDs differ or duplicate road IDs are present."
    return passed, len(output_ids), detail, None


def _test_coverage(inputs, payload, compute_road_measurements):
    rows = compute_road_measurements(inputs, payload)
    exposure = {row["road_id"]: row for row in payload["roads"]}
    measurements = (
        "direct_probable_overlap_m",
        "direct_possible_overlap_m",
        "direct_any_overlap_m",
        "within_160m_overlap_m",
    )
    passed = (
        len(rows) == len(exposure)
        and {row["road_id"] for row in rows} == exposure.keys()
        and all(
            math.isfinite(row["length_m"])
            and row["length_m"] > 0
            and all(
                math.isfinite(row[key]) and 0 <= row[key] <= row["length_m"] + 0.01
                for key in measurements
            )
            and row["direct_any_overlap_m"] + 0.01
            >= max(row[key] for key in measurements[:2])
            for row in rows
        )
    )
    return (
        passed,
        len(rows),
        "Measured direct and buffered road overlaps and checked their bounds against road lengths.",
        rows,
    )


def _test_routes(inputs, payload, evaluate_routes):
    routes = evaluate_routes(inputs, payload)
    best, strict = routes["best_available"], routes["strict_clear"]
    exposure = {row["road_id"]: row for row in payload["roads"]}
    expected = [
        "base_to_ridge",
        "ridge_to_bypass",
        "bypass_to_eastern",
        "eastern_to_sinet",
    ]
    passed = (
        best["status"] == "route_found"
        and best["safety_class"] == "unsafe"
        and best["distance_meters"] == 9006
        and best["edge_ids"] == expected
        and all(
            edge in exposure and not exposure[edge]["blocked_best"] for edge in expected
        )
        and strict["status"] == "no_ground_route"
        and not strict["edge_ids"]
    )
    detail = (
        f"Best available: {best['status']}, {best['distance_meters']} m, "
        f"{best['safety_class']}. Strict clear: {strict['status']}."
    )
    return passed, len(routes), detail, routes


def run_amboseli_pipeline(spec, output_dir, emit):
    from .amboseli import (
        build_road_exposure,
        compute_road_measurements,
        evaluate_routes,
        load_replay,
    )
    from .pipeline import STAGES, _json_bytes, _sha

    stages = dict(STAGES)
    remaining = set(stages)
    active = "spec"
    nodes = {}
    artifacts = []

    def start(stage, detail):
        nonlocal active
        active = stage
        emit(stage, "running", detail)

    def finish(stage, status, detail):
        emit(stage, status, detail)
        remaining.remove(stage)

    def node_event(key, label, parents, status, detail, kind="replay-check"):
        identity = f"node:{key}"
        metadata = {
            "node_id": identity,
            "label": label,
            "kind": kind,
            "status": status,
            "parent_id": parents[0],
            "parent_ids": parents,
            "detail": detail,
            "depth": 0,
        }
        emit(identity, status, json.dumps(metadata))
        nodes[identity] = {
            "id": identity,
            "label": label,
            "status": status,
            "detail": detail,
            "parent": parents[0],
            "parents": parents,
            "kind": metadata["kind"],
            "depth": 0,
        }

    def save(name, payload):
        data = _json_bytes(payload)
        (output_dir / name).write_bytes(data)
        artifact = {
            "filename": name,
            "sha256": _sha(data),
            "size_bytes": len(data),
            "media_type": "application/json",
        }
        artifacts.append(artifact)
        return artifact

    def check(key, label, function):
        node_event(key, label, ["stage:verify"], "running", f"Running {label.lower()}.")
        try:
            passed, sample_count, detail, output = function()
        except Exception as exc:  # noqa: BLE001 - Retain the failed check and withhold release.
            passed, sample_count, output = False, 0, None
            detail = f"{type(exc).__name__}: {exc}"
        node_event(
            key, label, ["stage:verify"], "succeeded" if passed else "failed", detail
        )
        return {
            "id": key,
            "name": label,
            "lead": "deterministic replay",
            "status": "pass" if passed else "fail",
            "metric": "check passed",
            "value": int(passed),
            "baseline": 1,
            "sample_count": sample_count,
            "detail": detail,
            "reproduction_command": "POST /api/workflows/amboseli/runs",
        }, output

    try:
        start("spec", "Validate the registered, fixed March 2026 road exposure replay.")
        run_id = spec["_run_id"]
        finish("spec", "succeeded", "Registered evidence and route policies selected.")
        start("ingest", "Read and checksum the frozen road, mask and replay inputs.")
        inputs = load_replay()
        save(
            "source-manifest.json",
            {
                "checksum_algorithm": "sha256",
                "input_checksums": inputs.input_checksums,
                "source_window": inputs.source_window,
                "mask_provenance": inputs.mask_provenance,
            },
        )
        finish(
            "ingest", "succeeded", f"Loaded {len(inputs.input_checksums)} input files."
        )
        start(
            "align",
            "Align roads, satellite mask and replay evidence for geometric scoring.",
        )
        previous_road = None

        def road_progress(road_id, exposure):
            nonlocal previous_road
            key = f"align.{road_id}"
            label = road_id.replace("_", " ").title()
            parents = ["stage:align"]
            if previous_road:
                parents.append(f"node:align.{previous_road}")
            if exposure is None:
                node_event(
                    key,
                    label,
                    parents,
                    "running",
                    "Measure road interaction with the March flood mask.",
                    kind="road-alignment",
                )
                return
            probable = exposure["direct_probable_cells"]
            possible = exposure["direct_possible_cells"]
            nearby = exposure["nearby_cells"]
            strict = (
                "Strict excludes this road because it intersects flood-mask cells."
                if exposure["blocked_strict"]
                else "Strict has no direct satellite exclusion for this road."
            )
            detail = f"{probable} direct probable, {possible} direct possible, {nearby} additional cells within 160 m. {strict}"
            node_event(key, label, parents, "succeeded", detail, kind="road-alignment")
            previous_road = road_id

        payload = build_road_exposure(inputs, run_id, progress=road_progress)
        finish(
            "align",
            "succeeded",
            f"Scored exposure along {len(payload['roads'])} roads.",
        )
        start("dataset", "Freeze the derived road exposure and its source checksums.")
        data_hash = _sha(
            _json_bytes(
                {key: value for key, value in payload.items() if key != "run_id"}
            )
        )
        finish("dataset", "succeeded", "Frozen road exposure supplied to each check.")
        finish(
            "train",
            "skipped",
            "Deterministic geometry replay. No candidates are trained.",
        )
        start(
            "verify",
            "Run provenance, road coverage and route-policy checks concurrently.",
        )
        checks = [
            (
                "verify.road-ids",
                "Road ID coverage",
                lambda: _test_road_ids(inputs, payload),
            ),
            (
                "verify.provenance",
                "Input coverage and provenance",
                lambda: _test_provenance(inputs, payload, run_id),
            ),
            (
                "verify.coverage",
                "Road overlap geometry",
                lambda: _test_coverage(inputs, payload, compute_road_measurements),
            ),
            (
                "verify.routes",
                "Best Available and Strict Clear replay",
                lambda: _test_routes(inputs, payload, evaluate_routes),
            ),
        ]
        with ThreadPoolExecutor(max_workers=len(checks)) as executor:
            futures = [executor.submit(check, *args) for args in checks]
            results = [future.result() for future in futures]
        cards = [card for card, _ in results]
        save("test-cards.json", cards)
        save(
            "replay-findings.json",
            {"road_overlap": results[2][1], "route_policies": results[3][1]},
        )
        accepted = all(card["status"] == "pass" for card in cards)
        passed_count = sum(card["status"] == "pass" for card in cards)
        finish(
            "verify",
            "succeeded",
            f"Checks completed. {passed_count} of {len(cards)} passed.",
        )
        start(
            "release", "Join the measured checks and apply the replay release policy."
        )
        decision_key = "release.road-exposure"
        parents = ["stage:release", *(f"node:{key}" for key, _, _ in checks)]
        node_event(
            decision_key,
            "Road exposure release gate",
            parents,
            "running",
            "Apply required checks.",
            kind="release-decision",
        )
        release = {
            "decision": RELEASED if accepted else WITHHELD,
            "reason": (
                f"All {len(cards)} registered replay checks passed."
                if accepted
                else f"Only {passed_count} of {len(cards)} required replay checks passed."
            ),
            "model_id": None,
            "scope": "amboseli_march_2026_retrospective_replay",
            "policy_version": "amboseli-replay/v1",
            "limitations": LIMITATIONS,
            "operational_decision": "insufficient_evidence",
            "operational_reason": "Field conditions and road passability were not independently validated.",
            "gates": [
                {
                    "name": card["name"],
                    "status": card["status"],
                    "detail": card["detail"],
                }
                for card in cards
            ],
        }
        if accepted:
            release["artifact"] = save(ARTIFACT_NAME, payload)
        release["id"] = (
            "rel-" + _sha(_json_bytes({"run_id": run_id, "release": release}))[:20]
        )
        save("release.json", release)
        node_event(
            decision_key,
            "Road exposure release gate",
            parents,
            "succeeded" if accepted else "failed",
            release["reason"],
            kind="release-decision",
        )
        graph = {
            "nodes": sorted(nodes.values(), key=lambda node: node["id"]),
            "edges": [
                {"source": parent, "target": node["id"]}
                for node in nodes.values()
                for parent in node["parents"]
            ],
            "execution_mode": "sequential_stages_with_parallel_replay_checks",
        }
        save("runtime-graph.json", graph)
        dataset_id = "ds-" + data_hash[:20]
        save(
            "manifest.json",
            {
                "schema_version": "factory-manifest/v2",
                "dataset_id": dataset_id,
                "release_id": release["id"],
                "artifacts": list(artifacts),
                "limitations": LIMITATIONS,
            },
        )
        finish("release", "succeeded", release["reason"])
        return {
            "dataset": {
                "id": dataset_id,
                "sha256": data_hash,
                "row_count": len(payload["roads"]),
                "feature_names": [],
                "split_counts": {},
                "source_kind": "public_road_exposure_replay",
                "limitations": LIMITATIONS,
            },
            "models": [],
            "cells": [],
            "test_cards": cards,
            "release": release,
            "artifacts": artifacts,
            "runtime_graph": graph,
            "summary": f"Amboseli March 2026 replay. {release['reason']}",
        }
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        for stage in stages:
            if stage in remaining:
                emit(stage, "failed" if stage == active else "skipped", message)
        raise
