"""Geospatial feature, coordinate and GeoTIFF export helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
from PIL import Image, PngImagePlugin
from pyproj import Transformer
from rasterio.transform import Affine
from shapely.geometry import Polygon, mapping

FEATURE_NAMES = ["vv_db", "vh_db", "vv_minus_vh_db"]
PROBABILITY_NODATA = -9999.0


def features_from_bands(bands: np.ndarray) -> np.ndarray:
    """Derive model features from S1's [VV,VH] dB bands (band-first)."""
    values = np.asarray(bands, dtype=np.float32)
    if values.ndim < 3 or values.shape[0] != 2:
        raise ValueError("Sentinel-1 input must have shape [2, rows, columns]")
    vv, vh = values[0], values[1]
    with np.errstate(invalid="ignore", over="ignore"):
        difference = vv - vh
    return np.stack((vv, vh, difference), axis=-1).astype(np.float32, copy=False)


def sensor_valid_mask(
    bands: np.ndarray,
    dataset_mask: np.ndarray | None = None,
    nodata: float | int | None = None,
) -> np.ndarray:
    values = np.asarray(bands)
    valid = np.isfinite(values).all(axis=0)
    if dataset_mask is not None:
        valid &= np.asarray(dataset_mask) > 0
    if nodata is not None:
        try:
            if np.isnan(nodata):
                valid &= ~np.isnan(values).any(axis=0)
            else:
                valid &= (values != nodata).all(axis=0)
        except TypeError:
            valid &= (values != nodata).all(axis=0)
    return valid


def pixel_centers(
    transform: Affine, rows: np.ndarray, cols: np.ndarray, crs: str | rasterio.crs.CRS
) -> np.ndarray:
    """Return pixel-center coordinates as [latitude, longitude]."""
    xs, ys = rasterio.transform.xy(
        transform, np.asarray(rows), np.asarray(cols), offset="center"
    )
    if crs and str(crs) != "EPSG:4326":
        tx = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        xs, ys = tx.transform(xs, ys)
    return np.column_stack((np.asarray(ys, dtype=float), np.asarray(xs, dtype=float)))


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _footprint(scene: dict) -> dict:
    h, w = scene["sensor_valid_mask"].shape
    t = scene["transform"]
    points = [t @ (0, 0), t @ (w, 0), t @ (w, h), t @ (0, h), t @ (0, 0)]
    if str(scene["crs"]) != "EPSG:4326":
        tx = Transformer.from_crs(scene["crs"], "EPSG:4326", always_xy=True)
        points = [tx.transform(x, y) for x, y in points]
    geom = Polygon(points)
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {
            "kind": "evaluation_scene_footprint",
            "scene_id": scene["scene_id"],
            "event": scene["event"],
            "split": scene["split"],
            "source": "Sen1Floods11 hand-labeled benchmark",
        },
    }


def export_prediction_rasters(
    bundle: dict, predict: Callable[[np.ndarray], np.ndarray], output_dir: Path
) -> list[dict]:
    """Write evaluation probabilities with source grid/CRS and validity preserved."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    geo = []
    for scene in bundle["scenes"]:
        if scene["split"] != "evaluation":
            continue
        features = np.asarray(scene["features"], dtype=np.float32)
        # Unknown target labels suppress supervised samples, not inference over
        # a valid sensor observation. Preserve nodata only for invalid S1 pixels.
        valid = np.asarray(scene["sensor_valid_mask"], dtype=bool)
        result = np.full(valid.shape, PROBABILITY_NODATA, dtype=np.float32)
        flat = features[valid]
        predictions = []
        for start in range(0, len(flat), 65536):
            batch = np.asarray(predict(flat[start : start + 65536]))
            if batch.ndim == 2:
                if batch.shape[1] < 2:
                    raise ValueError(
                        "predict must return probabilities or two-class scores"
                    )
                batch = batch[:, 1]
            batch = np.asarray(batch, dtype=np.float64).reshape(-1)
            if (
                len(batch) != min(65536, len(flat) - start)
                or not np.isfinite(batch).all()
                or np.any((batch < 0) | (batch > 1))
            ):
                raise ValueError("predict returned invalid probabilities")
            predictions.append(batch.astype(np.float32))
        if len(flat):
            result[valid] = np.concatenate(predictions)
        filename = f"prediction-{scene['scene_id']}.tif"
        path = output_dir / filename
        profile = {
            "driver": "GTiff",
            "height": result.shape[0],
            "width": result.shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": scene["crs"],
            "transform": scene["transform"],
            "nodata": PROBABILITY_NODATA,
            "compress": "deflate",
            "predictor": 3,
            "tiled": result.shape[0] >= 16 and result.shape[1] >= 16,
        }
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(result, 1)
            dst.update_tags(
                AREA_OR_POINT="Area",
                source="Sen1Floods11 v1.1",
                role="evaluation-scene flood probability",
            )
        artifacts.append(
            {
                "filename": filename,
                "sha256": _sha(path),
                "size_bytes": path.stat().st_size,
                "media_type": "image/tiff",
            }
        )
        rgba = np.zeros((*result.shape, 4), dtype=np.uint8)
        rendered = np.where(valid, result, 0.0)
        rgba[..., 0] = np.rint(rendered * 255).astype(np.uint8)
        rgba[..., 1] = np.rint((1.0 - np.abs(rendered - 0.5) * 2) * 110).astype(
            np.uint8
        )
        rgba[..., 2] = np.rint((1.0 - rendered) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
        preview = output_dir / f"preview-{scene['scene_id']}.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("scene_id", str(scene["scene_id"]))
        info.add_text("source_crs", str(scene["crs"]))
        info.add_text("source_bounds", json.dumps([float(v) for v in scene["bounds"]]))
        info.add_text(
            "display_note",
            "Pixel preview only; no basemap. Use paired GeoTIFF for spatial reference.",
        )
        Image.fromarray(rgba).save(preview, pnginfo=info, optimize=True)
        artifacts.append(
            {
                "filename": preview.name,
                "sha256": _sha(preview),
                "size_bytes": preview.stat().st_size,
                "media_type": "image/png",
            }
        )
        geo.append(_footprint(scene))
    sample_rows = np.asarray(bundle.get("sample_scene_index", []), dtype=int)
    sample_rc = np.asarray(bundle.get("sample_row_col", []), dtype=int)
    sample_y = np.asarray(bundle.get("y", []), dtype=int)
    sample_x = np.asarray(bundle.get("X", []))
    sample_ids = bundle.get("row_ids", [])
    scenes = bundle["scenes"]
    for i, (si, rc) in enumerate(zip(sample_rows, sample_rc)):
        scene = scenes[int(si)]
        if scene["split"] != "evaluation":
            continue
        coords = pixel_centers(
            scene["transform"], np.array([rc[0]]), np.array([rc[1]]), scene["crs"]
        )[0]
        geo.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(coords[1]), float(coords[0])],
                },
                "properties": {
                    "kind": "evaluation_sample",
                    "row_id": sample_ids[i],
                    "scene_id": scene["scene_id"],
                    "event": scene["event"],
                    "target": int(sample_y[i]),
                    "features": {
                        n: float(v)
                        for n, v in zip(bundle["feature_names"], sample_x[i])
                    },
                },
            }
        )
    payload = {
        "type": "FeatureCollection",
        "name": "Sen1Floods11 evaluation scene footprints and sampled points",
        "features": geo,
    }
    path = output_dir / "benchmark_footprints.geojson"
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    artifacts.append(
        {
            "filename": path.name,
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
            "media_type": "application/geo+json",
        }
    )
    return artifacts
