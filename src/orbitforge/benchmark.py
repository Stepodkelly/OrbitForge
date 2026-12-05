"""Bounded ingestion for the public Sen1Floods11 v1.1 hand-label benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import rasterio

from .geodata import (
    FEATURE_NAMES,
    features_from_bands,
    pixel_centers,
    sensor_valid_mask,
)

BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLITS = {
    "train": f"{BASE_URL}/splits/flood_handlabeled/flood_train_data.csv",
    "development": f"{BASE_URL}/splits/flood_handlabeled/flood_valid_data.csv",
    "evaluation": f"{BASE_URL}/splits/flood_handlabeled/flood_test_data.csv",
}
METADATA_URL = f"{BASE_URL}/Sen1Floods11_Metadata.geojson"
DATA_DIR = "data/flood_events/HandLabeled"
MAX_BYTES = 64 * 1024 * 1024
MAX_PAIRED_CHIPS = 12
MAX_SAMPLES = 200_000
EVENT_ALIASES = {"Mekong": "Cambodia"}


class _DownloadError(Exception):
    def __init__(self, cause: Exception, bytes_read: int):
        super().__init__(str(cause))
        self.cause = cause
        self.bytes_read = bytes_read


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, path: Path, remaining: int) -> dict:
    """Download one allowlisted URL using a strict streaming byte ceiling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "OrbitForge/0.1 benchmark fetch"}
    )
    temp = path.with_suffix(path.suffix + ".part")
    received = 0
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
            if length and int(length) > remaining:
                raise ValueError("Sen1Floods11 download budget would be exceeded")
            digest = hashlib.sha256()
            size = 0
            with temp.open("wb") as out:
                while True:
                    if length and size == int(length):
                        break
                    if size >= remaining:
                        raise ValueError(
                            "Sen1Floods11 download budget would be exceeded"
                        )
                    block = response.read(min(1024 * 1024, remaining - size))
                    if not block:
                        break
                    size += len(block)
                    received = size
                    out.write(block)
                    digest.update(block)
            temp.replace(path)
            return {
                "url": url,
                "path": str(path),
                "size_bytes": size,
                "sha256": digest.hexdigest(),
                "etag": response.headers.get("ETag"),
                "downloaded": True,
            }
    except Exception as error:
        temp.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise _DownloadError(error, received) from error


def _write_sidecar(path: Path, digest: str):
    sidecar = path.with_suffix(path.suffix + ".sha256")
    temp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    temp.write_text(digest + "\n", encoding="ascii")
    temp.replace(sidecar)


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in {408, 429} or 500 <= error.code < 600
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def _asset(
    url: str, path: Path, state: dict, emit: Callable[[str, str, str], None]
) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    node = "node:ingest.download." + path.stem.replace("_", "-")[:80]
    cache_corrupt = False
    if path.exists():
        size = path.stat().st_size
        if size > MAX_BYTES:
            raise ValueError(
                f"Cached source object exceeds the 64 MiB benchmark cap: {path.name}"
            )
        digest = _sha(path)
        sidecar = path.with_suffix(path.suffix + ".sha256")
        sidecar_present = sidecar.is_file()
        sidecar_text = (
            sidecar.read_text(encoding="ascii", errors="replace")[:128].strip()
            if sidecar_present
            else ""
        )
        expected = sidecar_text.split()[0] if sidecar_text.split() else None
        if sidecar_present and (
            not expected
            or not re.fullmatch(r"[0-9a-fA-F]{64}", expected)
            or expected != digest
        ):
            cache_corrupt = True
            emit(
                node,
                "failed",
                "Cached asset checksum sidecar is empty, malformed, or does not match; redownloading once",
            )
            path.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
        else:
            if not expected:
                _write_sidecar(path, digest)
            record = {
                "url": url,
                "path": str(path),
                "size_bytes": size,
                "sha256": digest,
                "etag": None,
                "downloaded": False,
            }
    if not path.exists():
        remaining = MAX_BYTES - state["downloaded_bytes"]
        if remaining <= 0:
            raise ValueError("Sen1Floods11 source download exceeds 64 MiB")
        last_error = None
        for attempt in range(3):
            remaining = MAX_BYTES - state["downloaded_bytes"]
            if remaining <= 0:
                raise ValueError(
                    "Sen1Floods11 source download exceeds 64 MiB after counting partial transfers"
                )
            emit(
                node,
                "running",
                f"Downloading public source object (attempt {attempt + 1}/3)",
            )
            try:
                record = _download(url, path, remaining)
                state["downloaded_bytes"] += record["size_bytes"]
                _write_sidecar(path, record["sha256"])
                if attempt or cache_corrupt:
                    reason = (
                        "cache checksum mismatch"
                        if cache_corrupt
                        else type(getattr(last_error, "cause", last_error)).__name__
                    )
                    repair = {
                        "asset": path.name,
                        "type": "download_retry"
                        if not cache_corrupt
                        else "cache_checksum_mismatch",
                        "attempts": attempt + 1,
                        "reason": reason,
                    }
                    state["repairs"].append(repair)
                    emit(
                        node,
                        "running",
                        f"Recovered after {reason}; verified downloaded checksum",
                    )
                emit(
                    node,
                    "succeeded",
                    f"Downloaded {record['size_bytes']} bytes; sha256={record['sha256']}",
                )
                break
            except Exception as error:
                transferred = getattr(error, "bytes_read", 0)
                state["downloaded_bytes"] += transferred
                if state["downloaded_bytes"] > MAX_BYTES:
                    raise ValueError(
                        "Sen1Floods11 source download exceeded 64 MiB"
                    ) from error
                last_error = error
                cause = getattr(error, "cause", error)
                emit(
                    node,
                    "failed",
                    f"Download attempt {attempt + 1} failed after {transferred} bytes: {type(cause).__name__}: {str(cause)[:300]}",
                )
                if attempt >= 2 or not _retryable(cause):
                    raise cause
                state["repairs"].append(
                    {
                        "asset": path.name,
                        "type": "transient_download_failure",
                        "attempt": attempt + 1,
                        "bytes_read": transferred,
                        "reason": type(cause).__name__,
                    }
                )
                time.sleep(0.15 * (attempt + 1))
    if state["downloaded_bytes"] > MAX_BYTES:
        raise ValueError("Sen1Floods11 source download exceeds 64 MiB")
    state["assets"].append({k: v for k, v in record.items() if k != "path"})
    return record


def _event_for_chip(chip: str, metadata_by_location: dict) -> tuple[str, dict]:
    event = chip.split("_", 1)[0]
    location = EVENT_ALIASES.get(event, event)
    if location not in metadata_by_location:
        raise ValueError(
            f"No official event metadata maps hand-labeled chip prefix {event!r}"
        )
    return event, metadata_by_location[location]


def _stable_order(seed: int, split: str, values: list[str]) -> list[str]:
    return sorted(
        values,
        key=lambda value: hashlib.sha256(
            f"{seed}:{split}:{value}".encode()
        ).hexdigest(),
    )


def _read_pairs(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = []
        for row in csv.reader(f):
            if len(row) != 2:
                raise ValueError(f"Unexpected Sen1Floods11 split row in {path.name}")
            s1, label = row
            if not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]*_S1Hand\.tif", s1
            ) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*_LabelHand\.tif", label):
                raise ValueError("Split CSV contains an unsafe chip filename")
            if not s1.endswith("_S1Hand.tif") or not label.endswith("_LabelHand.tif"):
                raise ValueError(
                    "Benchmark uses paired S1Hand and hand-labeled LabelHand assets only"
                )
            if s1.rsplit("_", 1)[0] != label.rsplit("_", 1)[0]:
                raise ValueError("Sen1Floods11 split has mismatched S1/label chips")
            rows.append((s1, label))
    return rows


def prepare_flood_benchmark(
    cache_dir: Path, max_samples: int, seed: int, emit: Callable[[str, str, str], None]
) -> dict:
    """Fetch at most four event-disjoint S1/hand-label pairs and sample pixels."""
    if isinstance(max_samples, bool) or not 4 <= int(max_samples) <= MAX_SAMPLES:
        raise ValueError(f"max_samples must be between 4 and {MAX_SAMPLES}")
    if isinstance(seed, bool) or not 0 <= int(seed) <= 1_000_000:
        raise ValueError("seed must be between 0 and 1000000")
    max_samples = int(max_samples)
    seed = int(seed)
    cache_dir = Path(cache_dir).expanduser().resolve()
    root = cache_dir / "sen1floods11" / "v1.1"
    state = {"downloaded_bytes": 0, "assets": [], "repairs": []}
    emit(
        "ingest",
        "running",
        "Loading official Sen1Floods11 v1.1 hand-labeled split tables and event metadata",
    )
    split_rows = {}
    for split, url in SPLITS.items():
        path = root / "splits" / "flood_handlabeled" / (url.rsplit("/", 1)[-1])
        asset = _asset(url, path, state, emit)
        split_rows[split] = _read_pairs(Path(asset["path"]))
    meta_asset = _asset(
        METADATA_URL, root / "Sen1Floods11_Metadata.geojson", state, emit
    )
    metadata = json.loads(Path(meta_asset["path"]).read_text(encoding="utf-8"))
    metadata_by_location = {
        str(f["properties"]["location"]): f["properties"]
        for f in metadata.get("features", [])
    }
    if len(metadata_by_location) < 4:
        raise ValueError("Official Sen1Floods11 event metadata is incomplete")
    split_events = {s: {} for s in split_rows}
    for split, rows in split_rows.items():
        for pair in rows:
            event, _ = _event_for_chip(pair[0], metadata_by_location)
            split_events[split].setdefault(event, []).append(pair)
    train_events = _stable_order(seed, "train", list(split_events["train"]))[:3]
    dev_pool = [e for e in split_events["development"] if e not in train_events]
    dev_events = _stable_order(seed, "development", dev_pool)[:2]
    eval_pool = [
        e for e in split_events["evaluation"] if e not in train_events + dev_events
    ]
    eval_events = _stable_order(seed, "evaluation", eval_pool)[:2]
    if len(train_events) < 3 or len(dev_events) < 2 or len(eval_events) < 2:
        raise ValueError(
            "Official splits cannot supply the fixed disjoint 3/2/2 event protocol"
        )
    event_assignment = (
        {e: "train" for e in train_events}
        | {e: "development" for e in dev_events}
        | {e: "evaluation" for e in eval_events}
    )
    selected = []
    for split, event_list, chip_count in (
        ("train", train_events, 2),
        ("development", dev_events, 1),
        ("evaluation", eval_events, 2),
    ):
        for event in event_list:
            choices = split_events[split][event]
            ordered = _stable_order(seed, split + ":" + event, [p[0] for p in choices])
            if len(ordered) < chip_count:
                raise ValueError(
                    f"Official {split} split has fewer than {chip_count} predetermined chips for event {event}"
                )
            for pair in ordered[:chip_count]:
                selected.append(
                    (event, split, next(p for p in choices if p[0] == pair))
                )
    if len(selected) > MAX_PAIRED_CHIPS:
        raise AssertionError("Internal benchmark chip cap violated")
    emit(
        "ingest",
        "running",
        f"Frozen event-disjoint protocol v2: train={train_events} (2 chips/event), development={dev_events}, evaluation={eval_events} (2 chips/event); fetching {len(selected)} paired chips",
    )
    scenes = []
    scene_load_errors = []
    for event, split, (s1_name, label_name) in selected:
        sensor_url = f"{BASE_URL}/{DATA_DIR}/S1Hand/{s1_name}"
        label_url = f"{BASE_URL}/{DATA_DIR}/LabelHand/{label_name}"
        sensor_file = _asset(
            sensor_url, root / DATA_DIR / "S1Hand" / s1_name, state, emit
        )
        label_file = _asset(
            label_url, root / DATA_DIR / "LabelHand" / label_name, state, emit
        )
        with (
            rasterio.open(sensor_file["path"]) as s1,
            rasterio.open(label_file["path"]) as label,
        ):
            bands = s1.read()
            labels = label.read(1)
            if bands.shape[0] != 2 or bands.shape[1:] != labels.shape:
                raise ValueError(f"Unexpected paired raster dimensions for {s1_name}")
            same_grid = np.allclose(
                np.asarray(tuple(s1.transform)),
                np.asarray(tuple(label.transform)),
                rtol=0,
                atol=1e-10,
            )
            if (
                s1.crs is None
                or label.crs is None
                or s1.crs != label.crs
                or not same_grid
            ):
                raise ValueError(f"Paired raster grid/CRS mismatch for {s1_name}")
            sensor_valid = sensor_valid_mask(bands, s1.dataset_mask(), s1.nodata)
            known = np.isin(labels, [0, 1])
            features = features_from_bands(bands)
            valid = sensor_valid & known & np.isfinite(features).all(axis=-1)
            event_name, props = _event_for_chip(s1_name, metadata_by_location)
            h, w = labels.shape
            scenes.append(
                {
                    "scene_id": s1_name.removesuffix("_S1Hand.tif"),
                    "event": event_name,
                    "split": split,
                    "event_metadata": props,
                    "source_urls": {"sensor": sensor_url, "label": label_url},
                    "source_checksums": {
                        "sensor_sha256": sensor_file["sha256"],
                        "label_sha256": label_file["sha256"],
                    },
                    "crs": s1.crs,
                    "crs_wkt": s1.crs.to_wkt(),
                    "transform": s1.transform,
                    "transform_gdal": list(s1.transform.to_gdal()),
                    "bounds": tuple(s1.bounds),
                    "width": w,
                    "height": h,
                    "acquisition_date": props.get("s1_date"),
                    "features": features,
                    "labels": labels,
                    "sensor_valid_mask": sensor_valid,
                    "valid_mask": valid,
                    "sensor_invalid_pixels": int((~sensor_valid).sum()),
                    "unknown_label_pixels": int((~known).sum()),
                    "eligible_pixels": int(valid.sum()),
                }
            )
    if state["downloaded_bytes"] > MAX_BYTES:
        raise ValueError("Sen1Floods11 source download exceeded 64 MiB")
    # Sample eligible pixels uniformly within each scene first, then fill any
    # unused quota from remaining eligible pixels. No model outcomes are read.
    rng = np.random.default_rng(seed)
    quotas = np.full(len(scenes), max_samples // len(scenes), dtype=int)
    quotas[: max_samples % len(scenes)] += 1
    chosen = []
    remaining = []
    for si, scene in enumerate(scenes):
        candidates = np.flatnonzero(scene["valid_mask"].ravel())
        rng.shuffle(candidates)
        take = min(int(quotas[si]), len(candidates))
        chosen.extend((si, int(flat)) for flat in candidates[:take])
        remaining.extend((si, int(flat)) for flat in candidates[take:])
    deficit = max_samples - len(chosen)
    if deficit and remaining:
        order = rng.permutation(len(remaining))[:deficit]
        chosen.extend(remaining[i] for i in order)
    if len(chosen) < 4:
        raise ValueError("Selected hand-labeled scenes contain too few valid pixels")
    sample_x = []
    sample_y = []
    sample_groups = []
    coords = []
    sample_rows = []
    sample_rc = []
    sample_scene_index = []
    for si, flat in chosen:
        scene = scenes[si]
        row, col = np.unravel_index(flat, scene["valid_mask"].shape)
        sample_x.append(scene["features"][row, col])
        sample_y.append(int(scene["labels"][row, col]))
        sample_groups.append(scene["event"])
        coords.append(
            pixel_centers(
                scene["transform"], np.array([row]), np.array([col]), scene["crs"]
            )[0]
        )
        sample_rows.append(f"{scene['scene_id']}:{row}:{col}")
        sample_rc.append((row, col))
        sample_scene_index.append(si)
    X = np.asarray(sample_x, dtype=np.float32)
    y = np.asarray(sample_y, dtype=np.uint8)
    splits = np.asarray([scenes[i]["split"] for i in sample_scene_index], dtype=object)
    source_manifest = {
        "dataset": "Sen1Floods11",
        "version": "v1.1",
        "protocol_version": "event-disjoint-v2",
        "source_bucket": "gs://sen1floods11/v1.1/",
        "license": "No explicit dataset license was identified in upstream repository documentation; check upstream terms before redistribution.",
        "citation": "Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. IEEE/CVF CVPR Workshops, pp. 210–211.",
        "upstream_repository": "https://github.com/cloudtostreet/Sen1Floods11",
        "crs": "Per-chip GeoTIFF CRS; upstream states WGS 84 EPSG:4326 at nominal 10 m.",
        "label_policy": "Original LabelHand only: 0=no water, 1=water, -1/other=unknown; no weak/automatically generated labels used.",
        "event_assignment": event_assignment,
        "chip_protocol": {
            "train": {"events": train_events, "chips_per_event": 2},
            "development": {"events": dev_events, "chips_per_event": 1},
            "evaluation": {"events": eval_events, "chips_per_event": 2},
            "selection": "hash-ordered from official split rows before raster labels are read; no class or model-based replacement",
        },
        "seed": seed,
        "max_paired_chips": MAX_PAIRED_CHIPS,
        "selected_paired_chips": len(scenes),
        "downloaded_bytes_this_call": state["downloaded_bytes"],
        "download_limit_bytes": MAX_BYTES,
        "assets": state["assets"],
        "repairs": state["repairs"],
        "scenes": [
            {
                "scene_id": s["scene_id"],
                "event": s["event"],
                "split": s["split"],
                "acquisition_date": s["acquisition_date"],
                "source_urls": s["source_urls"],
                "source_checksums": s["source_checksums"],
                "crs_wkt": s["crs_wkt"],
                "transform_gdal": s["transform_gdal"],
                "bounds": list(s["bounds"]),
                "width": s["width"],
                "height": s["height"],
                "sensor_invalid_pixels": s["sensor_invalid_pixels"],
                "unknown_label_pixels": s["unknown_label_pixels"],
                "eligible_pixels": s["eligible_pixels"],
            }
            for s in scenes
        ],
        "official_split_sources": SPLITS,
        "event_metadata_url": METADATA_URL,
    }
    class_counts = {
        split: {
            str(int(label)): int(np.sum((splits == split) & (y == label)))
            for label in (0, 1)
        }
        for split in ("train", "development", "evaluation")
    }
    source_manifest["sampled_label_counts_by_split"] = class_counts
    limitations = [
        "Public benchmark labels are not operational flood extent truth or a real-time warning product.",
        "Protocol v2 uses 12 paired chips across seven event groups; the earlier four-chip prototype had insufficient evaluation class coverage and must not be used to claim benchmark performance.",
        "Chip selection is fixed before label inspection; no replacement is made based on class counts or model results. A class-coverage gate may therefore withhold a run.",
        "No upstream dataset redistribution license was located; source objects stay in the local ignored cache.",
        "Sen1Floods11 hand labels, sensor processing, event timing, and geographic coverage have dataset-specific limitations.",
    ]
    emit(
        "ingest",
        "succeeded",
        f"Loaded {len(X)} valid labeled pixels from {len(scenes)} chips across {len(event_assignment)} disjoint events; {state['downloaded_bytes']} source bytes downloaded",
    )
    return {
        "feature_names": FEATURE_NAMES.copy(),
        "X": X,
        "y": y,
        "groups": np.asarray(sample_groups, dtype=str),
        "coords": np.asarray(coords, dtype=np.float64),
        "splits": splits,
        "row_ids": sample_rows,
        "source_manifest": source_manifest,
        "scenes": scenes,
        "limitations": limitations,
        "sample_scene_index": np.asarray(sample_scene_index, dtype=np.int32),
        "sample_row_col": np.asarray(sample_rc, dtype=np.int32),
        "sample_split": splits.copy(),
        "seed": seed,
    }
