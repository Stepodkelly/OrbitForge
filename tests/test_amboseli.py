from __future__ import annotations

import hashlib
import json

import pytest
from shapely.geometry import box, mapping

from orbitforge.amboseli import (
    INPUT_FILENAMES,
    MASK_FILENAME,
    build_road_exposure,
    compute_road_measurements,
    evaluate_routes,
    load_replay,
)


def _feature(properties, geometry):
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def _collection(*features):
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture
def inputs_dir(tmp_path):
    start = [37.24, -2.66]
    end = [37.25, -2.66]
    locations = {
        "base": {"id": "base"},
        "incidents": [{"id": "marsh_report", "nearestNodeId": "incident"}],
        "nodes": [
            {"id": "base", "coordinates": start},
            {"id": "incident", "coordinates": end},
        ],
    }
    road = _feature(
        {
            "id": "access",
            "from": "base",
            "to": "incident",
            "condition": "uncertain_track",
        },
        {"type": "LineString", "coordinates": [start, end]},
    )
    footprints = [
        ("first", "possible_flood", 0.41, (37.241, -2.661, 37.244, -2.659)),
        ("overlap", "possible_flood", 0.49, (37.243, -2.661, 37.245, -2.659)),
        ("near", "probable_flood", 0.68, (37.247, -2.659, 37.248, -2.658)),
        ("far", "probable_flood", 0.99, (37.247, -2.657, 37.248, -2.656)),
    ]
    mask = _collection(
        *(
            _feature(
                {
                    "cellId": name,
                    "classification": classification,
                    "window": "duringFlooding",
                    "floodProbability": probability,
                },
                mapping(box(*bounds)),
            )
            for name, classification, probability, bounds in footprints
        )
    )
    forecast = _collection(
        _feature(
            {
                "cellId": "replay-cell",
                "stateAtIssue": "dry",
                "forecast72hRainMm": 0,
                "previous30dRainMm": 0,
                "historicalFloodFrequency": 0,
                "distanceToCurrentFloodM": 0,
                "floodedNeighborFraction": 0,
                "handMeters": 0,
                "observationAgeDays": 0,
            },
            mapping(box(37.241, -2.661, 37.244, -2.659)),
        )
    )
    mask_bytes = json.dumps(mask).encode()
    manifest = {
        "masks": [
            {
                "window": "duringFlooding",
                "status": "generated",
                "href": f"data/amboseli/{MASK_FILENAME}",
                "observedAt": "2026-03-16T00:00:00Z",
                "sceneIds": ["test-observation"],
                "method": {"id": "test-method"},
                "featureCount": len(footprints),
                "checksum": f"sha256:{hashlib.sha256(mask_bytes).hexdigest()}",
            }
        ]
    }
    documents = {
        "roads.geojson": _collection(road),
        "locations.json": locations,
        "scene.json": {
            "observationWindows": {
                "duringFlooding": {"start": "2026-03-09", "end": "2026-03-20"}
            }
        },
        "sentinel1-flood-mask-manifest.json": manifest,
        "v2-replay-cells.geojson": forecast,
    }
    for filename, document in documents.items():
        (tmp_path / filename).write_text(json.dumps(document))
    (tmp_path / MASK_FILENAME).write_bytes(mask_bytes)
    return tmp_path


def test_satellite_exposure_and_union_measurement(inputs_dir):
    inputs = load_replay(inputs_dir)
    events = []
    artifact = build_road_exposure(
        inputs,
        "fixture-run",
        progress=lambda road_id, row: events.append((road_id, row)),
    )
    assert events == [("access", None), ("access", artifact["roads"][0])]
    assert artifact["schema_version"] == "orbitforge.road-exposure.v1"
    assert artifact["run_id"] == "fixture-run"
    assert artifact["nearby_radius_m"] == 160
    assert artifact["input_checksums"].keys() == set(INPUT_FILENAMES)
    assert artifact["roads"] == [
        {
            "road_id": "access",
            "direct_probable_cells": 0,
            "direct_possible_cells": 2,
            "nearby_cells": 1,
            "max_likelihood": 0.68,
            "satellite_penalty_m": 1511,
            "blocked_best": False,
            "blocked_strict": True,
        }
    ]
    [measurement] = compute_road_measurements(inputs, artifact)
    assert measurement["direct_probable_overlap_m"] == 0
    assert measurement["direct_possible_overlap_m"] == pytest.approx(444.3, abs=0.1)
    assert (
        measurement["direct_any_overlap_m"] == measurement["direct_possible_overlap_m"]
    )
    assert (
        measurement["direct_any_overlap_m"]
        < measurement["within_160m_overlap_m"]
        < measurement["length_m"]
    )


def test_forecast_and_uncertain_track_increase_cost_and_wet_forecast_blocks(inputs_dir):
    inputs = load_replay(inputs_dir)
    artifact = build_road_exposure(inputs, "fixture-run")
    routes = evaluate_routes(inputs, artifact)
    assert routes["best_available"] == {
        "status": "route_found",
        "safety_class": "unsafe",
        "distance_meters": 1111,
        "edge_ids": ["access"],
        "cost_m": 3923,
    }
    assert routes["strict_clear"]["status"] == "no_ground_route"

    properties = inputs.replay_cells["features"][0]["properties"]
    properties.update(
        stateAtIssue="wet",
        daysFloodedMin=8,
        historicalResidenceMedianDays=30,
        forecast72hRainMm=90,
    )
    assert (
        evaluate_routes(inputs, artifact)["best_available"]["status"]
        == "no_ground_route"
    )


def test_rejects_mask_changed_after_manifest(inputs_dir):
    mask_path = inputs_dir / MASK_FILENAME
    mask_path.write_bytes(mask_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="disagrees with its source manifest"):
        load_replay(inputs_dir)


def test_real_march_replay_matches_reference_turf():
    try:
        inputs = load_replay()
    except ValueError as error:
        if str(error).startswith("Missing or unreadable"):
            pytest.skip("Local March fixture files are unavailable")
        raise
    artifact = build_road_exposure(inputs, "reference-parity")
    # Independent expected values from SaveTheAnimals routing/sentinelMasks/v2Engine.
    assert len(artifact["roads"]) == 11
    observed = {
        row["road_id"]: (
            row["direct_probable_cells"],
            row["direct_possible_cells"],
            row["nearby_cells"],
            row["max_likelihood"],
            row["satellite_penalty_m"],
        )
        for row in artifact["roads"]
        if row["satellite_penalty_m"]
    }
    assert observed == {
        "central_to_eastern": (3, 6, 30, 0.543, 7567),
        "eastern_to_sinet": (0, 6, 29, 0.57, 1930),
        "ridge_to_bypass": (0, 2, 2, 0.49, 1812),
        "bypass_to_eastern": (0, 1, 8, 0.511, 2503),
        "central_to_north": (1, 0, 16, 0.629, 5347),
        "eastern_to_north": (1, 2, 8, 0.574, 6537),
    }
    assert evaluate_routes(inputs, artifact) == {
        "best_available": {
            "status": "route_found",
            "safety_class": "unsafe",
            "distance_meters": 9006,
            "edge_ids": [
                "base_to_ridge",
                "ridge_to_bypass",
                "bypass_to_eastern",
                "eastern_to_sinet",
            ],
            "cost_m": 31133,
        },
        "strict_clear": {
            "status": "no_ground_route",
            "safety_class": "no_route",
            "distance_meters": 0,
            "edge_ids": [],
            "cost_m": None,
        },
    }
