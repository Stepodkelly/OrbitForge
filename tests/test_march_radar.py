from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from orbitforge.amboseli import load_replay
from orbitforge.march_radar import (
    MarchRadar,
    _aggregate_bands,
    file_sha256,
    load_march_radar,
    score_march_radar,
)

LOGISTIC_FIXTURE = {
    "kind": "standardized_logistic_regression",
    "feature_names": ["vv_db", "vh_db", "vv_minus_vh_db"],
    "intercept": -5.0,
    "coefficients": [-1.0, 0.0, 0.0],
}


def test_block_aggregation_averages_linear_power_and_marks_unknown():
    bands = np.ones((2, 6, 18), dtype=np.float32)
    data_mask = np.ones((6, 18), dtype=np.float32)
    bands[0, :3, :6] = 0
    bands[1, :, 6:12] = 0
    data_mask[0, 12] = 0
    result = _aggregate_bands(bands, data_mask)
    assert result.shape == (2, 1, 3)
    assert result[:, 0, 0].tolist() == pytest.approx([10 * np.log10(0.5), 0])
    assert np.isnan(result[:, :, 1:]).all()


def test_model_scores_export_preserves_unknown_and_road_coverage(tmp_path):
    transform = from_origin(302640, 9710220, 60, 60)
    radar = MarchRadar(
        bands_db=np.array([[[-10, -1, np.nan]], [[-15, -8, np.nan]]], dtype=np.float32),
        transform=transform,
        crs="EPSG:32737",
        provenance={
            "raster_sha256": "0" * 64,
            "pixel_size_m": 10,
            "backscatter_coefficient": "SIGMA0_ELLIPSOID",
        },
    )
    to_wgs84 = Transformer.from_crs(radar.crs, "EPSG:4326", always_xy=True)
    road = {
        "type": "Feature",
        "properties": {"id": "partial"},
        "geometry": {
            "type": "LineString",
            "coordinates": [
                to_wgs84.transform(302650, 9710190),
                to_wgs84.transform(302810, 9710190),
            ],
        },
    }
    result = score_march_radar(
        radar, LOGISTIC_FIXTURE, SimpleNamespace(roads={"features": [road]}), tmp_path
    )
    probabilities = [
        feature["properties"] for feature in result["predictions"]["features"]
    ]
    assert probabilities[0]["classification"] == "probable_flood"
    assert probabilities[0]["probability"] == pytest.approx(0.9933, abs=1e-4)
    assert probabilities[1]["classification"] == "below_threshold"
    assert probabilities[1]["probability"] == pytest.approx(0.0180, abs=1e-4)
    assert probabilities[2]["classification"] == "unknown"
    assert probabilities[2]["probability"] is None
    assert len(result["mask"]["features"]) == 1
    assert result["summary"]["valid_cells"] == 2
    assert result["summary"]["unknown_cells"] == 1
    [road_coverage] = result["summary"]["per_road_coverage"]
    assert road_coverage["valid_fraction"] == pytest.approx(110 / 160)
    assert road_coverage["corridor_valid_fraction"] < road_coverage["valid_fraction"]
    for artifact in result["artifacts"]:
        assert file_sha256(tmp_path / artifact["filename"]) == artifact["sha256"]
    with rasterio.open(tmp_path / "amboseli-march-model-scores.tif") as output:
        assert output.transform == transform
        assert output.crs.to_string() == radar.crs
        assert output.read(1, masked=True).mask.tolist() == [[False, False, True]]


def test_control_artifact_cannot_be_used_as_a_trained_model(tmp_path):
    with pytest.raises(ValueError, match="trained model"):
        score_march_radar(None, {"kind": "constant_probability"}, None, tmp_path)


def test_local_copernicus_fixture_covers_every_road_and_corridor(tmp_path: Path):
    try:
        radar = load_march_radar()
    except ValueError as error:
        if str(error).startswith("March Sentinel-1 bundle requires"):
            pytest.skip("Local Copernicus March bundle is unavailable")
        raise
    replay = load_replay()
    result = score_march_radar(radar, LOGISTIC_FIXTURE, replay, tmp_path)
    summary = result["summary"]
    assert (
        radar.provenance["native_positive_pair_samples"]
        < radar.provenance["native_total_samples"]
    )
    assert summary["grid_resolution_m"] == 60
    assert (summary["valid_cells"], summary["unknown_cells"]) == (18923, 0)
    assert len(summary["per_road_coverage"]) == 11
    assert all(
        road["valid_fraction"] == road["corridor_valid_fraction"] == 1
        for road in summary["per_road_coverage"]
    )
