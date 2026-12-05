import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from orbitforge.benchmark import (
    BASE_URL,
    DATA_DIR,
    METADATA_URL,
    SPLITS,
    prepare_flood_benchmark,
)
from orbitforge.geodata import export_prediction_rasters, features_from_bands


def _write_pair(path: Path, array, *, crs="EPSG:4326", transform=None, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(array)
    count = 1 if values.ndim == 2 else values.shape[0]
    height, width = values.shape[-2:]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=values.dtype,
        crs=crs,
        transform=transform or from_origin(12.0, 49.0, 0.001, 0.001),
        nodata=nodata,
    ) as dst:
        dst.write(values if count > 1 else values[None, ...])


def _seed_cache(cache: Path):
    root = cache / "sen1floods11" / "v1.1"
    train = [
        (f"{event}_{chip}_S1Hand.tif", f"{event}_{chip}_LabelHand.tif")
        for event, ids in (
            ("Ghana", (101, 102)),
            ("India", (201, 202)),
            ("Nigeria", (301, 302)),
        )
        for chip in ids
    ]
    valid = [
        (f"{event}_{chip}_S1Hand.tif", f"{event}_{chip}_LabelHand.tif")
        for event, chip in (("Somalia", 401), ("Spain", 501))
    ]
    test = [
        (f"{event}_{chip}_S1Hand.tif", f"{event}_{chip}_LabelHand.tif")
        for event, ids in (("Pakistan", (601, 602)), ("Sri-Lanka", (701, 702)))
        for chip in ids
    ]
    for label, rows in (("train", train), ("valid", valid), ("test", test)):
        path = root / "splits" / "flood_handlabeled" / f"flood_{label}_data.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
    metadata = {"type": "FeatureCollection", "features": []}
    events = ["Ghana", "India", "Nigeria", "Somalia", "Spain", "Pakistan", "Sri-Lanka"]
    for i, name in enumerate(events):
        metadata["features"].append(
            {
                "type": "Feature",
                "properties": {
                    "ID": i + 1,
                    "location": name,
                    "ISO_CC": name[:3].upper(),
                    "s1_date": f"2019-01-0{i + 1}",
                    "orbit": "ASCENDING",
                },
                "geometry": None,
            }
        )
    (root / "Sen1Floods11_Metadata.geojson").write_text(json.dumps(metadata))
    all_pairs = train + valid + test
    for s1_name, _label_name in all_pairs:
        event, chip = s1_name.split("_")[:2]
        chip = int(chip)
        base = f"{event}_{chip}"
        bands = np.array(
            [
                [
                    [-8.0, -9.0, -10.0, -11.0],
                    [-12.0, -13.0, -14.0, -15.0],
                    [-16.0, -17.0, -18.0, -19.0],
                    [-20.0, -21.0, -22.0, -23.0],
                ],
                [
                    [-16.0, -17.0, -18.0, -19.0],
                    [-20.0, -21.0, -22.0, -23.0],
                    [-24.0, -25.0, -26.0, -27.0],
                    [-28.0, -29.0, -30.0, -31.0],
                ],
            ],
            dtype=np.float32,
        )
        bands[0, 0, 0] = -9999
        labels = np.array(
            [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, -1, 0], [1, 0, 1, 0]], dtype=np.int16
        )
        _write_pair(
            root / DATA_DIR / "S1Hand" / (base + "_S1Hand.tif"), bands, nodata=-9999
        )
        _write_pair(
            root / DATA_DIR / "LabelHand" / (base + "_LabelHand.tif"), labels, nodata=-1
        )
    return root


def test_feature_derivation_and_sensor_mask():
    bands = np.array([[[1.0, 2.0]], [[3.0, np.nan]]], dtype=np.float32)
    x = features_from_bands(bands)
    assert x.shape == (1, 2, 3)
    assert np.allclose(x[0, 0], [1.0, 3.0, -2.0])
    assert np.isfinite(x[0, 0]).all() and not np.isfinite(x[0, 1]).all()


def test_prepare_event_disjoint_bundle_and_georeferenced_outputs(tmp_path):
    cache = tmp_path / "cache"
    _seed_cache(cache)
    transitions = []
    bundle = prepare_flood_benchmark(
        cache, max_samples=20, seed=17, emit=lambda *x: transitions.append(x)
    )
    assert bundle["X"].shape == (20, 3) and set(bundle["y"]) == {0, 1}
    assert bundle["feature_names"] == ["vv_db", "vh_db", "vv_minus_vh_db"]
    assert len(bundle["scenes"]) == 12
    assert set(bundle["splits"]) == {"train", "development", "evaluation"}
    event_splits = {}
    for scene in bundle["scenes"]:
        event_splits.setdefault(scene["event"], set()).add(scene["split"])
    assert all(len(v) == 1 for v in event_splits.values())
    assert len({v for v in bundle["groups"]}) == 7
    assert bundle["scenes"][0]["sensor_invalid_pixels"] == 1
    assert bundle["scenes"][0]["unknown_label_pixels"] == 1
    assert (
        json.loads(json.dumps(bundle["source_manifest"]))["dataset"] == "Sen1Floods11"
    )
    assert all(
        a["sha256"] and a["url"].startswith(BASE_URL)
        for a in bundle["source_manifest"]["assets"]
    )
    artifacts = export_prediction_rasters(
        bundle, lambda X: np.full(len(X), 0.7), tmp_path / "out"
    )
    assert sum(a["media_type"] == "image/tiff" for a in artifacts) == 4
    assert sum(a["media_type"] == "image/png" for a in artifacts) == 4
    assert sum(a["media_type"] == "application/geo+json" for a in artifacts) == 1
    scene = next(s for s in bundle["scenes"] if s["split"] == "evaluation")
    with rasterio.open(tmp_path / "out" / f"prediction-{scene['scene_id']}.tif") as src:
        assert src.crs == scene["crs"] and src.transform == scene["transform"]
        out = src.read(1)
        assert out[0, 0] == src.nodata and np.isclose(out[0, 1], 0.7)
        assert scene["labels"][2, 2] == -1 and np.isclose(out[2, 2], 0.7)
    geo = json.loads((tmp_path / "out" / "benchmark_footprints.geojson").read_text())
    assert any(
        f["properties"]["kind"] == "evaluation_scene_footprint" for f in geo["features"]
    )
    assert any(f["properties"]["kind"] == "evaluation_sample" for f in geo["features"])
    assert transitions[-1][1] == "succeeded"


def test_download_caps_and_sample_bounds(tmp_path, monkeypatch):
    called = []

    def fail_download(url, path, remaining):
        called.append(url)
        raise ValueError("over cap")

    monkeypatch.setattr("orbitforge.benchmark._download", fail_download)
    try:
        prepare_flood_benchmark(tmp_path, 3, 0, lambda *x: None)
    except ValueError as exc:
        assert "max_samples" in str(exc)
    else:
        raise AssertionError("invalid sample bound accepted")
    try:
        prepare_flood_benchmark(tmp_path, 4, 0, lambda *x: None)
    except ValueError as exc:
        assert str(exc) == "over cap"
    else:
        raise AssertionError("failed public source fetch was hidden")
    assert called


def test_transient_retry_and_corrupt_cache_repair(tmp_path, monkeypatch):
    from orbitforge import benchmark

    events = []
    state = {"downloaded_bytes": 0, "assets": [], "repairs": []}
    path = tmp_path / "item.bin"
    attempts = {"n": 0}

    def transient_then_write(url, dest, remaining):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("temporary reset")
        data = b"verified public bytes"
        dest.write_bytes(data)
        import hashlib

        return {
            "url": url,
            "path": str(dest),
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "etag": "test",
            "downloaded": True,
        }

    monkeypatch.setattr(benchmark, "_download", transient_then_write)
    record = benchmark._asset(
        "https://storage.googleapis.com/sen1floods11/v1.1/example",
        path,
        state,
        lambda *e: events.append(e),
    )
    assert (
        attempts["n"] == 3
        and record["sha256"]
        and path.with_suffix(".bin.sha256").is_file()
    )
    assert [e[1] for e in events].count("failed") == 2 and any(
        "Recovered" in e[2] for e in events
    )
    assert len(state["repairs"]) == 3
    # A subsequent local corruption is detected using the sidecar and fetched once.
    path.write_bytes(b"corrupt")
    path.with_suffix(".bin.sha256").write_text("not-a-checksum\n")
    attempts["n"] = 2
    state["repairs"].clear()
    repaired = benchmark._asset(
        "https://storage.googleapis.com/sen1floods11/v1.1/example",
        path,
        state,
        lambda *e: events.append(e),
    )
    assert repaired["sha256"] != __import__("hashlib").sha256(b"corrupt").hexdigest()
    assert state["repairs"][0]["type"] == "cache_checksum_mismatch"
    assert any(e[1] == "failed" and "sidecar" in e[2] for e in events)


def test_partial_download_bytes_reduce_retry_budget(tmp_path, monkeypatch):
    from orbitforge import benchmark

    state = {"downloaded_bytes": benchmark.MAX_BYTES - 5, "assets": [], "repairs": []}
    events = []
    calls = []
    path = tmp_path / "partial.tif"

    def partial_then_finish(url, dest, remaining):
        calls.append(remaining)
        if len(calls) == 1:
            raise benchmark._DownloadError(ConnectionError("cut connection"), 4)
        assert remaining == 1
        data = b"x"
        dest.write_bytes(data)
        import hashlib

        return {
            "url": url,
            "path": str(dest),
            "size_bytes": 1,
            "sha256": hashlib.sha256(data).hexdigest(),
            "etag": None,
            "downloaded": True,
        }

    monkeypatch.setattr(benchmark, "_download", partial_then_finish)
    benchmark._asset(
        "https://storage.googleapis.com/sen1floods11/v1.1/item",
        path,
        state,
        lambda *e: events.append(e),
    )
    assert calls == [5, 1] and state["downloaded_bytes"] == benchmark.MAX_BYTES
    assert any(e[1] == "failed" and "4 bytes" in e[2] for e in events)

    state = {"downloaded_bytes": benchmark.MAX_BYTES - 2, "assets": [], "repairs": []}
    calls.clear()

    def exhaust(url, dest, remaining):
        calls.append(remaining)
        raise benchmark._DownloadError(ConnectionError("cut"), 2)

    monkeypatch.setattr(benchmark, "_download", exhaust)
    try:
        benchmark._asset(
            "https://storage.googleapis.com/sen1floods11/v1.1/item",
            tmp_path / "exhaust.tif",
            state,
            lambda *e: None,
        )
    except ValueError as error:
        assert "after counting partial transfers" in str(error)
    else:
        raise AssertionError(
            "partial bytes were not charged to the global download budget"
        )
    assert calls == [2] and state["downloaded_bytes"] == benchmark.MAX_BYTES


def test_split_chip_names_are_safe_before_path_resolution(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("../Ghana_1_S1Hand.tif,Ghana_1_LabelHand.tif\n")
    from orbitforge.benchmark import _read_pairs

    try:
        _read_pairs(path)
    except ValueError as error:
        assert "unsafe chip filename" in str(error)
    else:
        raise AssertionError("unsafe filename passed split validation")
