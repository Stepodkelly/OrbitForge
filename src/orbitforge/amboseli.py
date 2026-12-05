"""Deterministic road exposure and flood routing for the Amboseli March replay."""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from pyproj import Transformer
from shapely import transform, union_all
from shapely.geometry import LineString, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

SOURCE_WINDOW = "duringFlooding"
EXPECTED_SOURCE_WINDOW = ("2026-03-09", "2026-03-20")
MASK_FILENAME = "sentinel1-flood-mask-during.geojson"
INPUT_FILENAMES = (
    "roads.geojson",
    "locations.json",
    "scene.json",
    "sentinel1-flood-mask-manifest.json",
    MASK_FILENAME,
    "v2-replay-cells.geojson",
)
SCHEMA_VERSION = "orbitforge.road-exposure.v1"
NEARBY_RADIUS_M = 160
EARTH_RADIUS_M = 6_371_008.8
MARSH_INCIDENT = "marsh_report"


@dataclass(frozen=True)
class ReplayInputs:
    roads: dict
    locations: dict
    mask: dict
    replay_cells: dict
    input_checksums: dict[str, str]
    source_window: dict
    mask_provenance: dict


def load_replay(input_root: Path | None = None) -> ReplayInputs:
    """Read the source fixture once and verify the March mask against its manifest."""
    root = Path(
        input_root
        or os.environ.get("ORBITFORGE_AMBOSELI_INPUT_DIR", "data/raw/amboseli")
    )
    documents = {}
    checksums = {}
    for filename in INPUT_FILENAMES:
        try:
            raw = (root / filename).read_bytes()
        except OSError as error:
            raise ValueError(
                f"Missing or unreadable Amboseli replay input: {filename}"
            ) from error
        try:
            documents[filename] = json.loads(raw)
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"Invalid Amboseli replay JSON: {filename}") from error
        if not isinstance(documents[filename], dict):
            raise TypeError(
                f"Amboseli replay input must contain a JSON object: {filename}"
            )
        checksums[filename] = hashlib.sha256(raw).hexdigest()

    mask = documents[MASK_FILENAME]
    try:
        records = [
            record
            for record in documents["sentinel1-flood-mask-manifest.json"]["masks"]
            if record["window"] == SOURCE_WINDOW
        ]
        if len(records) != 1:
            raise ValueError
        record = records[0]
        scene_window = documents["scene.json"]["observationWindows"][SOURCE_WINDOW]
        start, end = scene_window["start"], scene_window["end"]
        observed = datetime.fromisoformat(record["observedAt"]).date()
        if (start, end) != EXPECTED_SOURCE_WINDOW or not (
            date.fromisoformat(start) <= observed <= date.fromisoformat(end)
        ):
            raise ValueError
        if (
            record["status"] != "generated"
            or record["href"] != f"data/amboseli/{MASK_FILENAME}"
            or record["featureCount"] != len(mask["features"])
            or record["checksum"] != f"sha256:{checksums[MASK_FILENAME]}"
        ):
            raise ValueError
        if not record["sceneIds"] or not record["method"]["id"]:
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(
            "March mask disagrees with its source manifest or observation window"
        ) from error

    inputs = ReplayInputs(
        roads=documents["roads.geojson"],
        locations=documents["locations.json"],
        mask=mask,
        replay_cells=documents["v2-replay-cells.geojson"],
        input_checksums=checksums,
        source_window={"key": SOURCE_WINDOW, "start": start, "end": end},
        mask_provenance={
            "observed_at": record["observedAt"],
            "scene_ids": record["sceneIds"],
            "method": record["method"]["id"],
            "feature_count": record["featureCount"],
        },
    )
    try:
        _validate_inputs(inputs)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Invalid March road graph, mask, or forecast-cell fixture"
        ) from error
    return inputs


def _validate_inputs(inputs: ReplayInputs) -> None:
    nodes = {
        node["id"]: tuple(node["coordinates"]) for node in inputs.locations["nodes"]
    }
    origin, destination = _endpoints(inputs)
    if (
        len(nodes) != len(inputs.locations["nodes"])
        or origin not in nodes
        or destination not in nodes
    ):
        raise ValueError("Invalid replay endpoints or duplicate nodes")
    for collection, geometry_type, key in (
        (inputs.roads, "LineString", "id"),
        (inputs.mask, "Polygon", "cellId"),
        (inputs.replay_cells, "Polygon", "cellId"),
    ):
        if collection["type"] != "FeatureCollection" or not collection["features"]:
            raise ValueError("Replay feature collections must be nonempty")
        ids = set()
        for feature in collection["features"]:
            properties = feature["properties"]
            geometry = shape(feature["geometry"])
            if (
                feature["type"] != "Feature"
                or not properties[key]
                or properties[key] in ids
                or geometry.geom_type != geometry_type
                or geometry.has_z
                or not geometry.is_valid
                or geometry.is_empty
            ):
                raise ValueError("Invalid replay geometry or feature ID")
            ids.add(properties[key])
            if collection is inputs.roads:
                if (
                    tuple(geometry.coords[0]) != nodes[properties["from"]]
                    or tuple(geometry.coords[-1]) != nodes[properties["to"]]
                    or properties["condition"] not in {"known_road", "uncertain_track"}
                ):
                    raise ValueError(
                        "Road endpoints or condition disagree with the replay graph"
                    )
            elif collection is inputs.mask:
                if (
                    properties["window"] != SOURCE_WINDOW
                    or properties["classification"]
                    not in {"possible_flood", "probable_flood"}
                    or not 0 <= properties["floodProbability"] <= 1
                ):
                    raise ValueError("Invalid March mask classification or likelihood")
            else:
                if properties["stateAtIssue"] not in {"dry", "wet"}:
                    raise ValueError("Invalid forecast issue state")
                if not math.isfinite(_forecast_probability(properties)):
                    raise ValueError("Invalid forecast inputs")


def _endpoints(inputs: ReplayInputs) -> tuple[str, str]:
    incident = next(
        (
            item
            for item in inputs.locations["incidents"]
            if item["id"] == MARSH_INCIDENT
        ),
        None,
    )
    if incident is None:
        raise ValueError("March Sinet Delta incident missing")
    return inputs.locations["base"]["id"], incident["nearestNodeId"]


def _rounded(value: float, digits: int = 0) -> float | int:
    """Use the reference's Math.round rather than rounding ties to even."""
    factor = 10**digits
    result = math.floor(value * factor + 0.5)
    return result / factor if digits else result


def _road_length(line: LineString) -> int:
    """Turf length uses the mean Earth radius and rounds after summing segments."""
    meters = 0.0
    for (lon_a, lat_a), (lon_b, lat_b) in itertools.pairwise(line.coords):
        haversine = (
            math.sin(math.radians(lat_b - lat_a) / 2) ** 2
            + math.cos(math.radians(lat_a))
            * math.cos(math.radians(lat_b))
            * math.sin(math.radians(lon_b - lon_a) / 2) ** 2
        )
        meters += 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(haversine)))
    return int(_rounded(meters))


def _projection(bounds: tuple) -> tuple[Transformer, Transformer]:
    west, south, east, north = bounds
    local = (
        f"+proj=aeqd +lat_0={(south + north) / 2} +lon_0={(west + east) / 2} "
        f"+R={EARTH_RADIUS_M} +units=m"
    )
    return (
        Transformer.from_crs("EPSG:4326", local, always_xy=True),
        Transformer.from_crs(local, "EPSG:4326", always_xy=True),
    )


def _buffer_cell(cell: BaseGeometry) -> BaseGeometry:
    # The source uses Turf's cell-centered spherical azimuthal equidistant
    # projection and eight buffer segments per quadrant.
    forward, inverse = _projection(cell.bounds)
    buffered = transform(cell, forward.transform, interleaved=False).buffer(
        NEARBY_RADIUS_M, quad_segs=8
    )
    return transform(buffered, inverse.transform, interleaved=False)


def _reference_geometry(inputs: ReplayInputs) -> tuple[list, list, list]:
    roads = [shape(feature["geometry"]) for feature in inputs.roads["features"]]
    cells = [shape(feature["geometry"]) for feature in inputs.mask["features"]]
    buffers = [_buffer_cell(cell) for cell in cells]
    return roads, cells, buffers


def build_road_exposure(
    inputs: ReplayInputs,
    run_id: str,
    *,
    progress: Callable[[str, dict | None], None] | None = None,
) -> dict:
    """Derive the March satellite-only road policy directly from the mask geometry."""
    roads, cells, buffers = _reference_geometry(inputs)
    cell_tree, buffer_tree = STRtree(cells), STRtree(buffers)
    properties = [feature["properties"] for feature in inputs.mask["features"]]
    exposure = []
    for feature, road in zip(inputs.roads["features"], roads, strict=True):
        road_id = feature["properties"]["id"]
        if progress is not None:
            progress(road_id, None)
        direct = set(cell_tree.query(road, predicate="intersects"))
        nearby = set(buffer_tree.query(road, predicate="intersects")) - direct
        probable_count = sum(
            properties[index]["classification"] == "probable_flood" for index in direct
        )
        possible_count = len(direct) - probable_count
        max_likelihood = max(
            (properties[index]["floodProbability"] for index in direct | nearby),
            default=0,
        )
        satellite_penalty = _rounded(
            _road_length(road) * max_likelihood * (4 if probable_count else 2)
        )
        row = {
            "road_id": road_id,
            "direct_probable_cells": probable_count,
            "direct_possible_cells": possible_count,
            "nearby_cells": len(nearby),
            "max_likelihood": _rounded(max_likelihood, 3),
            "satellite_penalty_m": satellite_penalty,
            "blocked_best": probable_count > 0,
            "blocked_strict": bool(probable_count or possible_count),
        }
        exposure.append(row)
        if progress is not None:
            progress(road_id, row)
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "source_window": inputs.source_window,
        "input_checksums": inputs.input_checksums,
        "nearby_radius_m": NEARBY_RADIUS_M,
        "roads": exposure,
    }


def compute_road_measurements(inputs: ReplayInputs, artifact: dict) -> list[dict]:
    """Measure distinct road length inside raw cell footprints and 160 m buffers."""
    roads, cells, buffers = _reference_geometry(inputs)
    cell_tree, buffer_tree = STRtree(cells), STRtree(buffers)
    exposure = {row["road_id"]: row for row in artifact["roads"]}
    result = []
    for feature, road in zip(inputs.roads["features"], roads, strict=True):
        road_id = feature["properties"]["id"]
        projected, _ = _projection(road.bounds)
        projected_road = transform(road, projected.transform, interleaved=False)
        direct = cell_tree.query(road, predicate="intersects")
        near = buffer_tree.query(road, predicate="intersects")
        by_class = defaultdict(list)
        for index in direct:
            classification = inputs.mask["features"][index]["properties"][
                "classification"
            ]
            by_class[classification].append(cells[index])

        result.append(
            {
                **exposure[road_id],
                "length_m": _rounded(projected_road.length, 3),
                "direct_probable_overlap_m": _clipped_length(
                    projected_road, projected, by_class["probable_flood"]
                ),
                "direct_possible_overlap_m": _clipped_length(
                    projected_road, projected, by_class["possible_flood"]
                ),
                "direct_any_overlap_m": _clipped_length(
                    projected_road, projected, [cells[i] for i in direct]
                ),
                "within_160m_overlap_m": _clipped_length(
                    projected_road, projected, [buffers[i] for i in near]
                ),
            }
        )
    return result


def _clipped_length(
    road: BaseGeometry, projection: Transformer, geometries: list[BaseGeometry]
) -> float:
    footprint = transform(
        union_all(geometries), projection.transform, interleaved=False
    )
    return _rounded(road.intersection(footprint).length, 3)


def _forecast_probability(p: dict) -> float:
    if p["stateAtIssue"] == "wet":
        score = (
            -0.95
            + p["forecast72hRainMm"] * 0.01
            + p["floodedNeighborFraction"] * 0.95
            + p["daysFloodedMin"] * 0.08
            + p["historicalResidenceMedianDays"] * 0.035
            - p["handMeters"] * 0.18
            - p["observationAgeDays"] * 0.04
        )
    else:
        score = (
            -2.8
            + p["forecast72hRainMm"] * 0.024
            + p["previous30dRainMm"] * 0.005
            + p["historicalFloodFrequency"] * 1.65
            + p["floodedNeighborFraction"] * 1.05
            - p["distanceToCurrentFloodM"] * 0.0011
            - p["handMeters"] * 0.22
            - p["observationAgeDays"] * 0.04
        )
    if not math.isfinite(score):
        raise ValueError("Non-finite forecast score")
    return _rounded(1 / (1 + math.exp(-max(-700, min(700, score)))), 3)


@dataclass(frozen=True)
class RouteEdge:
    id: str
    origin: str
    destination: str
    distance_meters: int
    cost: int
    blocked_best: bool
    blocked_strict: bool
    direct_overlap: bool
    caution: bool


def evaluate_routes(inputs: ReplayInputs, artifact: dict) -> dict:
    """Solve both March routes from geometry, frozen replay forecasts, and published exposure."""
    exposure = {row["road_id"]: row for row in artifact["roads"]}
    cells = inputs.replay_cells["features"]
    cell_tree = STRtree([shape(cell["geometry"]) for cell in cells])
    risks = [_forecast_probability(cell["properties"]) for cell in cells]
    graph = defaultdict(list)
    for feature in inputs.roads["features"]:
        road = feature["properties"]
        line = shape(feature["geometry"])
        length = _road_length(line)
        touched = cell_tree.query(line, predicate="intersects")
        forecast = max((risks[index] for index in touched), default=0)
        observed_water = any(
            cells[index]["properties"]["stateAtIssue"] == "wet" for index in touched
        )
        forecast_block = forecast >= 0.65 and observed_water
        satellite = exposure[road["id"]]
        uncertain_track = road["condition"] == "uncertain_track"
        edge = RouteEdge(
            id=road["id"],
            origin=road["from"],
            destination=road["to"],
            distance_meters=length,
            cost=length * (2 if uncertain_track else 1)
            + satellite["satellite_penalty_m"]
            + _rounded(length * forecast * 3),
            blocked_best=forecast_block or satellite["blocked_best"],
            blocked_strict=forecast_block or satellite["blocked_strict"],
            direct_overlap=bool(
                satellite["direct_probable_cells"] or satellite["direct_possible_cells"]
            ),
            caution=uncertain_track
            or forecast >= 0.38
            or satellite["nearby_cells"] > 0,
        )
        graph[edge.origin].append(edge)
        graph[edge.destination].append(edge)
    origin, destination = _endpoints(inputs)
    return {
        mode: _solve_route(graph, origin, destination, strict=mode == "strict_clear")
        for mode in ("best_available", "strict_clear")
    }


def _solve_route(graph: dict, origin: str, destination: str, *, strict: bool) -> dict:
    insertion_order = itertools.count()
    queue = [(0, next(insertion_order), origin, ())]
    costs = {origin: 0}
    while queue:
        cost, _, node, path = heapq.heappop(queue)
        if cost != costs[node]:
            continue
        if node == destination:
            safety_class = "safe"
            if any(edge.direct_overlap for edge in path):
                safety_class = "unsafe"
            elif any(edge.caution for edge in path):
                safety_class = "caution"
            return {
                "status": "route_found",
                "safety_class": safety_class,
                "distance_meters": sum(edge.distance_meters for edge in path),
                "edge_ids": [edge.id for edge in path],
                "cost_m": cost,
            }
        for edge in graph.get(node, ()):
            blocked = edge.blocked_strict if strict else edge.blocked_best
            if blocked:
                continue
            next_node = edge.destination if edge.origin == node else edge.origin
            next_cost = cost + edge.cost
            if next_cost < costs.get(next_node, math.inf):
                costs[next_node] = next_cost
                heapq.heappush(
                    queue, (next_cost, next(insertion_order), next_node, (*path, edge))
                )

    return {
        "status": "no_ground_route",
        "safety_class": "no_route",
        "distance_meters": 0,
        "edge_ids": [],
        "cost_m": None,
    }
