"""Score an orthorectified March Sentinel-1 observation for preliminary routing."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform_bounds
from shapely import transform, union_all
from shapely.geometry import shape

from .amboseli import NEARBY_RADIUS_M, SOURCE_WINDOW, ReplayInputs
from .geodata import FEATURE_NAMES, PROBABILITY_NODATA, features_from_bands
from .scoring import score

BUNDLE_FILENAME = "march-rtc.tif"
PROVENANCE_FILENAME = "march-rtc.json"
CATALOG_ITEM_ID = (
    "S1A_IW_GRDH_1SDV_20260316T154747_20260316T154812_063654_080064_6B83_COG"
)
CATALOG_URL = (
    "https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-grd/items/"
    + CATALOG_ITEM_ID
)
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
POSSIBLE_THRESHOLD = 0.40
PROBABLE_THRESHOLD = 0.70
BLOCK_SIZE = 6


@dataclass(frozen=True)
class MarchRadar:
    bands_db: np.ndarray
    transform: Affine
    crs: str
    provenance: dict


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _validate_provenance(provenance: dict) -> None:
    """Bind the receipt to the expected burst, product processing and units."""
    query = provenance["process_request"]
    (dataset,) = query["input"]["data"]
    processing = dataset["processing"]
    filters = dataset["dataFilter"]
    acquisition_at = provenance["acquired_at"]
    if (
        provenance["product_id"] != CATALOG_ITEM_ID
        or provenance["source_catalog_url"] != CATALOG_URL
        or provenance["process_url"] != PROCESS_URL
        or provenance["backscatter_coefficient"] != "SIGMA0_ELLIPSOID"
        or provenance["units"] != "linear_power"
        or provenance["bands"] != ["VV", "VH", "dataMask"]
        or provenance["pixel_size_m"] != 10
        or provenance["crs"] != "EPSG:32737"
        or dataset["type"] != "sentinel-1-grd"
        or processing["backCoeff"] != "SIGMA0_ELLIPSOID"
        or processing["orthorectify"] is not True
        or processing["demInstance"] != "COPERNICUS_30"
        or filters["polarization"] != "DV"
        or filters["acquisitionMode"] != "IW"
        or filters["orbitDirection"] != "ASCENDING"
        or not acquisition_at.startswith("2026-03-16T15:47:")
        or filters["timeRange"]
        != {"from": "2026-03-16T15:45:00Z", "to": "2026-03-16T15:50:00Z"}
    ):
        raise ValueError(
            "Unexpected acquisition, backscatter processing or band metadata"
        )


def _aggregate_bands(bands: np.ndarray, data_mask: np.ndarray) -> np.ndarray:
    """Average unmasked 10 m linear power over each complete 60 m block then convert to dB."""
    _, height, width = bands.shape
    blocks = bands.reshape(
        2, height // BLOCK_SIZE, BLOCK_SIZE, width // BLOCK_SIZE, BLOCK_SIZE
    )
    sample_valid = (
        (data_mask == 1) & np.isfinite(bands).all(axis=0) & (bands >= 0).all(axis=0)
    )
    block_valid = sample_valid.reshape(
        height // BLOCK_SIZE, BLOCK_SIZE, width // BLOCK_SIZE, BLOCK_SIZE
    ).all(axis=(1, 3))
    mean_power = blocks.mean(axis=(2, 4), dtype=np.float64)
    block_valid &= (mean_power > 0).all(axis=0)
    bands_db = np.full(mean_power.shape, np.nan, dtype=np.float32)
    bands_db[:, block_valid] = 10 * np.log10(mean_power[:, block_valid])
    return bands_db


def load_march_radar(input_root: Path | None = None) -> MarchRadar:
    """Read the clipped Copernicus product and independently verify its receipt."""
    root = Path(
        input_root
        or os.environ.get("ORBITFORGE_AMBOSELI_INPUT_DIR", "data/raw/amboseli")
    )
    try:
        receipt_bytes = (root / PROVENANCE_FILENAME).read_bytes()
        provenance = json.loads(receipt_bytes)
        _validate_provenance(provenance)
        raster_sha256 = file_sha256(root / BUNDLE_FILENAME)
        if raster_sha256 != provenance["raster_sha256"]:
            raise ValueError("Radar checksum differs from the source receipt")
        with rasterio.open(root / BUNDLE_FILENAME) as source:
            query = provenance["process_request"]
            if (
                source.crs is None
                or source.crs.to_string() != provenance["crs"]
                or source.count != 3
                or source.dtypes != ("float32", "float32", "float32")
                or (source.transform.a, source.transform.e) != (10, -10)
                or source.transform.b
                or source.transform.d
                or source.width % BLOCK_SIZE
                or source.height % BLOCK_SIZE
                or (source.width, source.height)
                != (query["output"]["width"], query["output"]["height"])
                or tuple(source.bounds) != tuple(query["input"]["bounds"]["bbox"])
            ):
                raise ValueError(
                    "Radar grid coordinates, bands or dimensions disagree with the receipt"
                )
            vv, vh, validity = source.read(masked=True).filled(np.nan)
            if not np.isin(validity, [0, 1]).all():
                raise ValueError("Radar validity channel must be a binary dataMask")
            bands_db = _aggregate_bands(np.stack([vv, vh]), validity)
            native_paired_positive = (validity == 1) & (vv > 0) & (vh > 0)
            return MarchRadar(
                bands_db=bands_db,
                transform=source.transform @ Affine.scale(BLOCK_SIZE),
                crs=source.crs.to_string(),
                provenance={
                    **provenance,
                    "input_checksums": {
                        PROVENANCE_FILENAME: hashlib.sha256(receipt_bytes).hexdigest(),
                        BUNDLE_FILENAME: raster_sha256,
                    },
                    "native_data_mask_valid_samples": int(np.count_nonzero(validity)),
                    "native_positive_pair_samples": int(native_paired_positive.sum()),
                    "native_total_samples": int(validity.size),
                },
            )
    except OSError as error:
        raise ValueError(
            f"March Sentinel-1 bundle requires {BUNDLE_FILENAME} and {PROVENANCE_FILENAME}"
        ) from error
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid March Sentinel-1 bundle: {error}") from error


def _road_coverage(
    replay: ReplayInputs, radar: MarchRadar, valid: np.ndarray
) -> list[dict]:
    valid_footprint = union_all(
        [
            shape(geometry)
            for geometry, _ in shapes(
                valid.astype(np.uint8), mask=valid, transform=radar.transform
            )
        ]
    )
    project = Transformer.from_crs("EPSG:4326", radar.crs, always_xy=True)
    results = []
    for feature in replay.roads["features"]:
        road = transform(
            shape(feature["geometry"]), project.transform, interleaved=False
        )
        corridor = road.buffer(NEARBY_RADIUS_M)
        length = road.length
        covered = road.intersection(valid_footprint).length
        results.append(
            {
                "road_id": feature["properties"]["id"],
                "valid_fraction": round(covered / length, 8),
                "valid_length_m": round(covered, 3),
                "length_m": round(length, 3),
                "corridor_valid_fraction": round(
                    corridor.intersection(valid_footprint).area / corridor.area, 8
                ),
            }
        )
    return results


def _prediction_features(
    radar: MarchRadar, probabilities: np.ndarray, valid: np.ndarray
) -> tuple[dict, dict]:
    """Publish valid scores and nulls on real grid cells with a common WGS84 mesh."""
    height, width = valid.shape
    col, row = np.meshgrid(np.arange(width + 1), np.arange(height + 1))
    x = radar.transform.a * col + radar.transform.b * row + radar.transform.c
    y = radar.transform.d * col + radar.transform.e * row + radar.transform.f
    to_wgs84 = Transformer.from_crs(radar.crs, "EPSG:4326", always_xy=True)
    lon, lat = (values.round(8) for values in to_wgs84.transform(x, y))
    predictions, water = [], []
    for r in range(height):
        for c in range(width):
            probability = float(probabilities[r, c]) if valid[r, c] else None
            classification = "unknown"
            if probability is not None:
                if probability >= PROBABLE_THRESHOLD:
                    classification = "probable_flood"
                elif probability >= POSSIBLE_THRESHOLD:
                    classification = "possible_flood"
                else:
                    classification = "below_threshold"
            west_south = [float(lon[r + 1, c]), float(lat[r + 1, c])]
            east_south = [float(lon[r + 1, c + 1]), float(lat[r + 1, c + 1])]
            east_north = [float(lon[r, c + 1]), float(lat[r, c + 1])]
            west_north = [float(lon[r, c]), float(lat[r, c])]
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [west_south, east_south, east_north, west_north, west_south]
                    ],
                },
                "properties": {
                    "cellId": f"march16-{r}-{c}",
                    "window": SOURCE_WINDOW,
                    "probability": probability,
                    "classification": classification,
                },
            }
            predictions.append(feature)
            if classification in {"possible_flood", "probable_flood"}:
                water.append(
                    {
                        **feature,
                        "properties": {
                            **feature["properties"],
                            "floodProbability": probability,
                        },
                    }
                )
    return (
        {"type": "FeatureCollection", "features": predictions},
        {"type": "FeatureCollection", "features": water},
    )


def score_march_radar(
    radar: MarchRadar, model: dict, replay: ReplayInputs, output_dir: Path
) -> dict:
    """Run the selected portable checkpoint over March data and export open formats."""
    names = model.get("feature_names", [])
    if (
        not names
        or set(names) - set(FEATURE_NAMES)
        or model.get("kind") == "constant_probability"
    ):
        raise ValueError(
            "March requires a trained model using allowlisted Sentinel-1 features"
        )
    features = features_from_bands(radar.bands_db)
    valid = np.isfinite(features).all(axis=2)
    if not valid.any():
        raise ValueError("March observation has no computable dual-polarization cells")
    inferred = np.fromiter(
        (
            score(model, dict(zip(FEATURE_NAMES, map(float, values), strict=True)))
            for values in features[valid]
        ),
        dtype=np.float64,
        count=int(valid.sum()),
    )
    if not np.isfinite(inferred).all() or np.any((inferred < 0) | (inferred > 1)):
        raise ValueError(
            "March model returned an invalid score for georeferenced radar"
        )
    probabilities = np.full(valid.shape, PROBABILITY_NODATA, dtype=np.float64)
    probabilities[valid] = inferred
    predictions, water = _prediction_features(radar, probabilities, valid)
    coverage = _road_coverage(replay, radar, valid)
    counts, edges = np.histogram(inferred, bins=np.linspace(0, 1, 11))
    grid_h, grid_w = valid.shape
    bounds = transform_bounds(
        radar.crs, "EPSG:4326", *array_bounds(grid_h, grid_w, radar.transform)
    )
    summary = {
        "source": radar.provenance,
        "raster_sha256": radar.provenance["raster_sha256"],
        "valid_cells": int(valid.sum()),
        "unknown_cells": int(valid.size - valid.sum()),
        "total_cells": int(valid.size),
        "grid_resolution_m": int(radar.transform.a),
        "grid_shape": [grid_h, grid_w],
        "bounds": [round(coord, 8) for coord in bounds],
        "crs": radar.crs,
        "per_road_coverage": coverage,
        "probability_histogram": [
            {
                "lower": round(float(low), 2),
                "upper": round(float(high), 2),
                "count": int(count),
            }
            for low, high, count in zip(edges[:-1], edges[1:], counts, strict=True)
        ],
        "predicted_water_cells": len(water["features"]),
        "possible_threshold": POSSIBLE_THRESHOLD,
        "probable_threshold": PROBABLE_THRESHOLD,
        "inference_policy": {
            "possible_threshold": POSSIBLE_THRESHOLD,
            "probable_threshold": PROBABLE_THRESHOLD,
            "reporting_cell_size_m": int(radar.transform.a),
            "native_cell_size_m": radar.provenance["pixel_size_m"],
            "min_valid_samples_per_cell": BLOCK_SIZE**2,
            "coefficient": radar.provenance["backscatter_coefficient"],
            "units": "dB",
        },
        "aggregation": "Mean linear Sigma0 power over complete 6x6 blocks of native 10 m samples, then 10 log10. DataMask=0 and all-zero block bands are unknown.",
        "score_meaning": "Transferred benchmark-model water score; no Amboseli field labels or local calibration. Scores cannot distinguish permanent from event water.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    tiff = output_dir / "amboseli-march-model-scores.tif"
    with rasterio.open(
        tiff,
        "w",
        driver="GTiff",
        dtype="float32",
        nodata=PROBABILITY_NODATA,
        width=grid_w,
        height=grid_h,
        count=1,
        crs=radar.crs,
        transform=radar.transform,
        compress="deflate",
    ) as output:
        output.write(probabilities, 1)
        output.update_tags(
            AREA_OR_POINT="Area",
            source=CATALOG_ITEM_ID,
            role="Transferred benchmark-model water score",
        )
    geojson = output_dir / "amboseli-march-model-scores.geojson"
    geojson.write_text(
        json.dumps(predictions, separators=(",", ":"), allow_nan=False) + "\n"
    )
    artifacts = [
        {
            "filename": path.name,
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
            "media_type": media_type,
        }
        for path, media_type in (
            (tiff, "image/tiff"),
            (geojson, "application/geo+json"),
        )
    ]
    return {
        "summary": summary,
        "mask": water,
        "predictions": predictions,
        "artifacts": artifacts,
    }
