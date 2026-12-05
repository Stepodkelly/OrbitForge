"""Deterministic, bounded evidence-to-model pipeline for OrbitForge.

The synthetic recipes in this module are engineering fixtures. They are useful
for exercising the pipeline, but they are not observations about real places.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


STAGES = (
    ("spec", "Validate mission"),
    ("ingest", "Collect evidence"),
    ("align", "Align features"),
    ("dataset", "Freeze dataset & splits"),
    ("train", "Train candidates"),
    ("verify", "Test blind spots"),
    ("release", "Decide release"),
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _timestamp(value: Any) -> datetime:
    raw = str(value or "2026-01-01T00:00:00Z")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    return (
        parsed.replace(tzinfo=timezone.utc)
        if parsed.tzinfo is None
        else parsed.astimezone(timezone.utc)
    )


def _synthetic(
    spec: dict[str, Any],
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    list[str],
]:
    n = int(spec.get("sample_count", 240))
    seed = int(spec.get("seed", 0))
    rng = np.random.default_rng(seed)
    recipe = spec.get("recipe_id", "surface-water")
    if recipe == "surface-water":
        names = ["rainfall", "elevation", "soil_saturation", "radar_return"]
        weights = np.array([0.50, 0.85, 1.20, 0.35])
        feature_scales = np.array([1.0, 1.0, 1.0, 1.0])
        group_shift = 0.25
        source = "synthetic_fixture"
        limitations = [
            "Generated engineering fixture; not observed hydrology or flood guidance."
        ]
    elif recipe == "canopy-stress":
        names = ["temperature", "humidity", "vegetation_index", "soil_moisture"]
        weights = np.array([0.75, -1.0, -0.95, -0.30])
        feature_scales = np.ones(4)
        group_shift = 0.20
        source = "synthetic_fixture"
        limitations = [
            "Generated engineering fixture; not observed ecology or crop guidance."
        ]
    else:
        raise ValueError(f"unsupported synthetic recipe: {recipe}")

    # Rows share a parent group, used as the indivisible spatial/event split unit.
    group_count = min(30, max(12, n // 8))
    group_id = rng.integers(0, group_count, n)
    x = rng.normal(0, feature_scales, size=(n, len(names)))
    latent = (
        x @ weights
        + rng.normal(0, 0.85, n)
        + (group_id - group_count / 2) * (group_shift / group_count)
    )
    probability = 1 / (1 + np.exp(-latent))
    y = (rng.random(n) < probability).astype(int)

    # Absolute fixture times depend only on the seed. A later issue_time selects
    # more of the same frozen observations rather than regenerating timestamps.
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    issue = _timestamp(spec.get("issue_time", "2026-01-20T00:00:00Z"))
    observation_times = [
        start + timedelta(days=float(v)) for v in rng.uniform(0, 50, n)
    ]
    availability_times = [
        t + timedelta(days=float(v))
        for t, v in zip(observation_times, rng.uniform(0, 5, n))
    ]
    available = np.array([t <= issue for t in availability_times], dtype=bool)
    timeline = [
        {
            "row_id": i,
            "observed_at": t.isoformat().replace("+00:00", "Z"),
            "available_at": availability_times[i].isoformat().replace("+00:00", "Z"),
            "excluded": not bool(available[i]),
            "reason": "available_as_of_issue_time"
            if available[i]
            else "arrived_after_issue_time",
        }
        for i, t in enumerate(observation_times)
    ]
    # Freeze missingness/positions before applying issue-time selection, so
    # replaying a later cutoff selects the same original observations.
    ordinary_drop = rng.random(n) < 0.025
    stress_drop = rng.random(n) < 0.45
    x[
        ordinary_drop
        | (stress_drop if spec.get("stress") == "sensor_dropout" else False),
        -1,
    ] = np.nan
    lat_all = 35.0 + (group_id // 6) * 0.015 + rng.normal(0, 0.001, n)
    lon_all = 139.0 + (group_id % 6) * 0.015 + rng.normal(0, 0.001, n)
    # Keep a target row only when it has a feature observation as of issue time.
    keep = available
    x, y, group_id = x[keep], y[keep], group_id[keep]
    n_kept = len(y)
    # Dropout is confined to an optional sensor and never changes labels/rows.
    optional_name = names[-1]
    ids = np.arange(n)[keep]
    # Schematic display coordinates, not real Earth locations.
    lat = lat_all[keep]
    lon = lon_all[keep]
    return (
        names,
        x,
        y,
        group_id,
        np.column_stack((lat, lon)),
        timeline,
        limitations
        + [
            f"Optional feature '{optional_name}' may be missing; target labels are retained."
        ],
    )


def _custom(
    spec: dict[str, Any],
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
    list[str],
]:
    path = spec.get("_csv_path")
    if not path:
        raise ValueError("custom-csv requires an internal _csv_path")
    target = spec.get("target_column")
    names = list(spec.get("feature_columns") or [])
    if not target or not names or target in names:
        raise ValueError(
            "custom-csv requires target_column and distinct feature_columns"
        )
    records: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or target not in reader.fieldnames
            or any(name not in reader.fieldnames for name in names)
        ):
            raise ValueError(
                "configured target/features are not present in the uploaded CSV"
            )
        for row in reader:
            records.append(row)
    if not records:
        raise ValueError("uploaded CSV has no data rows")
    xrows: list[list[float]] = []
    yrows: list[int] = []
    valid_records: list[dict[str, str]] = []
    for row in records:
        label = _safe_float(row.get(target))
        if label not in (0.0, 1.0):
            continue
        vals = [_safe_float(row.get(name)) for name in names]
        xrows.append([np.nan if value is None else value for value in vals])
        yrows.append(int(label))
        valid_records.append(row)
    if len(set(yrows)) < 2:
        raise ValueError("custom target must contain both binary classes 0 and 1")
    x = np.asarray(xrows, dtype=float)
    y = np.asarray(yrows, dtype=int)
    # Input rows lacking coordinates get a clearly schematic display grid.
    lat_name = next(
        (name for name in ("lat", "latitude") if name in (records[0] or {})), None
    )
    lon_name = next(
        (name for name in ("lon", "longitude") if name in (records[0] or {})), None
    )
    lat, lon = [], []
    used_schematic = False
    for i, row in enumerate(valid_records):
        la = _safe_float(row.get(lat_name)) if lat_name else None
        lo = _safe_float(row.get(lon_name)) if lon_name else None
        if la is None or lo is None or not (-90 <= la <= 90 and -180 <= lo <= 180):
            used_schematic = True
            la, lo = 35.0 + (i // 20) * 0.01, 139.0 + (i % 20) * 0.01
        lat.append(la)
        lon.append(lo)
    groups = np.arange(len(y)) // 5
    timeline = [
        {
            "row_id": i,
            "observed_at": None,
            "available_at": None,
            "excluded": False,
            "reason": "uploaded_row; no temporal assertion",
        }
        for i in range(len(y))
    ]
    return (
        names,
        x,
        y,
        groups,
        np.column_stack((lat, lon)),
        timeline,
        [
            "User-supplied CSV; label provenance and scientific validity are unverified.",
            "Uploaded rows have no assumed temporal meaning; issue-time filtering is fixture-only.",
            "No verified parent/event IDs are available; deterministic consecutive row batches are only a split proxy, not spatial generalization evidence.",
            *(
                [
                    "Invalid or missing coordinates are shown on a deterministic schematic grid, not as inferred Earth locations."
                ]
                if used_schematic
                else []
            ),
        ],
    )


def _group_split(
    groups: np.ndarray, seed: int, all_groups: np.ndarray | None = None
) -> np.ndarray:
    unique = np.unique(groups if all_groups is None else all_groups)
    rng = np.random.default_rng(seed)
    ordered = unique.copy()
    rng.shuffle(ordered)
    n = len(ordered)
    train_end = max(1, int(round(n * 0.6)))
    dev_end = max(train_end + 1, int(round(n * 0.8)))
    dev_end = min(dev_end, n - 1) if n >= 3 else n
    mapping = {
        group: (
            "train" if i < train_end else "development" if i < dev_end else "evaluation"
        )
        for i, group in enumerate(ordered)
    }
    return np.array([mapping[group] for group in groups], dtype=object)


def run_pipeline(
    spec: dict[str, Any], output_dir: Path, emit: Callable[[str, str, str], None]
) -> dict[str, Any]:
    """Run a deterministic pipeline and return the frozen PipelineResult shape."""
    if spec.get("recipe_id") == "flood-benchmark":
        from .benchmark_pipeline import run_benchmark_pipeline

        return run_benchmark_pipeline(spec, output_dir, emit)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    active_stage = "spec"

    def stage(stage_id: str, detail: str) -> None:
        nonlocal active_stage
        active_stage = stage_id
        emit(stage_id, "running", detail)

    def done(stage_id: str, detail: str) -> None:
        emit(stage_id, "succeeded", detail)
        completed.add(stage_id)

    def fail_unstarted(message: str) -> None:
        for stage_id, _ in STAGES:
            if stage_id not in completed:
                emit(
                    stage_id,
                    "failed" if stage_id == active_stage else "skipped",
                    message,
                )

    try:
        stage("spec", "Validate bounded mission inputs")
        recipe = spec.get("recipe_id", "surface-water")
        if recipe not in ("surface-water", "canopy-stress", "custom-csv"):
            raise ValueError(f"unsupported recipe: {recipe}")
        seed = int(spec.get("seed", 0))
        if not 0 <= seed <= 1_000_000:
            raise ValueError("seed must be between 0 and 1000000")
        done("spec", "Mission inputs are valid")

        stage("ingest", "Load fixture observations or configured user CSV")
        if recipe == "custom-csv":
            names, x, y, groups, coords, timeline, limitations = _custom(spec)
            if spec.get("_label_review", {}).get("status") == "reviewer_attested":
                limitations[0] = (
                    "Uploaded label provenance has a recorded reviewer attestation; independent scientific validation is still absent."
                )
            source_kind = "user_supplied"
            if spec.get("stress") == "sensor_dropout" and len(names) > 1:
                x[np.random.default_rng(seed + 19).random(len(y)) < 0.45, -1] = np.nan
        else:
            names, x, y, groups, coords, timeline, limitations = _synthetic(spec)
            source_kind = "synthetic_fixture"
        if len(y) < 20:
            raise ValueError(
                "fewer than 20 usable target rows remain after evidence eligibility"
            )
        done("ingest", f"Loaded {len(y)} eligible rows; source kind is {source_kind}")

        stage("align", "Align feature rows and record missing values explicitly")
        if x.ndim != 2 or x.shape[1] != len(names) or not np.isfinite(y).all():
            raise ValueError("invalid aligned feature/target matrix")
        required_idx = 0
        missing_required = ~np.isfinite(x[:, required_idx])
        # Features are imputed only for model fitting; missingness remains in cells.
        optional_missing = {
            name: int(np.isnan(x[:, i]).sum()) for i, name in enumerate(names)
        }
        done(
            "align",
            f"Aligned {len(names)} features; missing counts: {optional_missing}",
        )

        stage("dataset", "Freeze deterministic parent-group splits")
        universe = (
            np.arange(min(30, max(12, int(spec.get("sample_count", 240)) // 8)))
            if source_kind == "synthetic_fixture"
            else None
        )
        splits = _group_split(groups, seed, universe)
        dataset_row_ids = [
            int(row["row_id"]) for row in timeline if not row["excluded"]
        ]
        if set(splits) != {"train", "development", "evaluation"}:
            raise ValueError("group split could not populate all three partitions")
        dataset_csv = output_dir / "dataset.csv"
        with dataset_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "row_id",
                    *names,
                    "target",
                    "group_id",
                    "split",
                    "latitude",
                    "longitude",
                ]
            )
            for i in range(len(y)):
                writer.writerow(
                    [
                        dataset_row_ids[i],
                        *["" if not np.isfinite(v) else f"{v:.12g}" for v in x[i]],
                        int(y[i]),
                        str(groups[i]),
                        splits[i],
                        f"{coords[i, 0]:.8f}",
                        f"{coords[i, 1]:.8f}",
                    ]
                )
        split_counts = {
            label: int(np.sum(splits == label))
            for label in ("train", "development", "evaluation")
        }
        split_groups: dict[str, set[str]] = {
            label: set(groups[splits == label].astype(str)) for label in split_counts
        }
        if any(
            split_groups[a] & split_groups[b]
            for a, b in (
                ("train", "development"),
                ("train", "evaluation"),
                ("development", "evaluation"),
            )
        ):
            raise AssertionError("parent group leakage across partitions")
        dataset_id = f"ds-{_sha(dataset_csv.read_bytes())[:16]}"
        split_json = {
            "seed": seed,
            "grouping": "parent_group",
            "counts": split_counts,
            "groups": {name: sorted(values) for name, values in split_groups.items()},
        }
        (output_dir / "split.json").write_bytes(_json_bytes(split_json))
        (output_dir / "timeline.csv").write_text(
            "row_id,observed_at,available_at,excluded,reason\n"
            + "".join(
                f"{row['row_id']},{row['observed_at'] or ''},{row['available_at'] or ''},{str(row['excluded']).lower()},{row['reason']}\n"
                for row in timeline
            ),
            encoding="utf-8",
        )
        (output_dir / "timeline.json").write_bytes(_json_bytes(timeline))
        done("dataset", f"Frozen {split_counts} rows with disjoint parent groups")

        stage("train", "Fit constant-frequency baseline and logistic challenger")
        train_idx = np.flatnonzero((splits == "train") & ~missing_required)
        eval_idx = np.flatnonzero((splits == "evaluation") & ~missing_required)
        if len(train_idx) < 10 or len(eval_idx) < 5 or len(np.unique(y[train_idx])) < 2:
            raise ValueError(
                "insufficient rows/classes for deterministic model fitting and evaluation"
            )
        baseline_probability = float(np.mean(y[train_idx]))
        baseline_probs = np.full(len(eval_idx), baseline_probability)
        challenger = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(random_state=seed, max_iter=500, class_weight=None),
        )
        fit_x = x[train_idx].copy()
        if spec.get("stress") == "degraded_candidate":
            # Destroy feature/label alignment in training only.
            permutation = np.random.default_rng(seed + 7919).permutation(len(train_idx))
            fit_x = fit_x[permutation]
        challenger.fit(fit_x, y[train_idx])
        if spec.get("stress") == "degraded_candidate":
            # Freeze this deliberately damaged candidate at the training prior.
            # Its measured score therefore ties the baseline, failing the strict
            # improvement gate rather than relying on a lucky random shuffle.
            prior = min(max(baseline_probability, 1e-6), 1 - 1e-6)
            challenger[-1].coef_[:] = 0.0
            challenger[-1].intercept_[:] = math.log(prior / (1 - prior))
        eval_probs = challenger.predict_proba(x[eval_idx])[:, 1]
        eval_labels = y[eval_idx]
        brier_base = float(brier_score_loss(eval_labels, baseline_probs))
        acc_base = float(accuracy_score(eval_labels, baseline_probs >= 0.5))
        brier_model = float(brier_score_loss(eval_labels, eval_probs))
        acc_model = float(accuracy_score(eval_labels, eval_probs >= 0.5))
        eval_row_ids = [dataset_row_ids[int(i)] for i in eval_idx]
        baseline_artifact = {
            "id": "frequency-baseline",
            "kind": "constant_probability",
            "probability": baseline_probability,
            "training_rows": len(train_idx),
            "evaluation_row_ids": eval_row_ids,
            "seed": seed,
        }
        coefs = challenger[-1].coef_[0].tolist()
        scaler = challenger[1]
        model_artifact = {
            "id": "logistic-challenger",
            "kind": "standardized_logistic_regression",
            "feature_names": names,
            "required_feature": names[required_idx],
            "imputation": "training-median",
            "imputer_statistics": [float(v) for v in challenger[0].statistics_],
            "intercept": float(challenger[-1].intercept_[0]),
            "coefficients": [float(v) for v in coefs],
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
            "training_rows": len(train_idx),
            "evaluation_row_ids": eval_row_ids,
            "seed": seed,
        }
        (output_dir / "model-frequency.json").write_bytes(
            _json_bytes(baseline_artifact)
        )
        (output_dir / "model-logistic.json").write_bytes(_json_bytes(model_artifact))
        done(
            "train",
            f"Fit on {len(train_idx)} rows; both models scored on the same {len(eval_idx)} evaluation rows",
        )

        stage("verify", "Run deterministic spatial, temporal and robustness checks")
        # The spatial card measures the actual invariant: parent groups never cross splits.
        leaked_groups = sum(
            len(split_groups[a] & split_groups[b])
            for a, b in (
                ("train", "development"),
                ("train", "evaluation"),
                ("development", "evaluation"),
            )
        )
        cards = [
            {
                "id": "spatial-group-isolation",
                "name": "Parent groups stay within one split",
                "lead": "spatial",
                "status": "pass" if leaked_groups == 0 else "fail",
                "sample_count": len(y),
                "metric": "cross_split_group_leaks",
                "value": float(leaked_groups),
                "baseline": 0.0,
                "detail": (
                    "Schematic coordinates are display-only; generated parent groups are the split unit."
                    if source_kind == "synthetic_fixture"
                    else "No verified parent/event metadata; deterministic row batches are a split proxy only, not spatial generalization evidence."
                ),
                "reproduction_command": "pytest tests/test_pipeline.py -k group",
            }
        ]
        emit("verify", "running", f"1/3 · Spatial grouping: {cards[-1]['status']}")
        if source_kind == "synthetic_fixture":
            late_count = sum(bool(row["excluded"]) for row in timeline)
            cards.append(
                {
                    "id": "asof-late-evidence-exclusion",
                    "name": "Exclude observations after issue time",
                    "lead": "temporal",
                    "status": "pass"
                    if all(
                        row["excluded"]
                        for row in timeline
                        if _timestamp(row["available_at"])
                        > _timestamp(spec.get("issue_time", "2026-01-20T00:00:00Z"))
                    )
                    else "fail",
                    "sample_count": len(timeline),
                    "metric": "late_observations_excluded",
                    "value": float(late_count),
                    "baseline": None,
                    "detail": f"{late_count} late fixture rows were excluded before dataset freeze; no excluded rows enter training or evaluation.",
                    "reproduction_command": "pytest tests/test_pipeline.py -k temporal",
                }
            )
        else:
            cards.append(
                {
                    "id": "asof-late-evidence-exclusion",
                    "name": "Issue-time filter applicability",
                    "lead": "temporal",
                    "status": "inconclusive",
                    "sample_count": 0,
                    "metric": "included_late_observations",
                    "value": None,
                    "baseline": None,
                    "detail": "Uploaded rows have no asserted time semantics; fixture-only time filtering was not applied.",
                    "reproduction_command": "pytest tests/test_pipeline.py -k temporal",
                }
            )
        emit("verify", "running", f"2/3 · Temporal eligibility: {cards[-1]['status']}")
        # Robustness check: hide the optional final feature, retain labels, and score
        # the same eligible evaluation rows. Required-feature-missing rows stay unknown.
        dropped_x = x[eval_idx].copy()
        if len(names) > 1:
            dropped_x[:, -1] = np.nan
        dropped_probs = challenger.predict_proba(dropped_x)[:, 1]
        dropped_brier = float(brier_score_loss(eval_labels, dropped_probs))
        cards.append(
            {
                "id": "optional-feature-dropout",
                "name": "Optional feature dropout",
                "lead": "robustness",
                "status": ("pass" if dropped_brier <= brier_model + 0.15 else "fail")
                if len(names) > 1
                else "inconclusive",
                "sample_count": len(eval_idx),
                "metric": "brier_score_after_optional_dropout",
                "value": dropped_brier,
                "baseline": brier_model,
                "detail": f"Targets retained for all {len(eval_idx)} scored rows; '{names[-1]}' was hidden and imputed."
                if len(names) > 1
                else "Only one required feature exists; no optional-feature perturbation can be evaluated.",
                "reproduction_command": "pytest tests/test_pipeline.py -k dropout",
            }
        )
        emit(
            "verify",
            "running",
            f"3/3 · Optional-source robustness: {cards[-1]['status']}",
        )
        done(
            "verify",
            "Completed spatial, temporal and optional-feature robustness cards",
        )

        stage(
            "release", "Apply measured candidate gate and fixture evidence limitation"
        )
        # An epsilon avoids promoting numerical roundoff as an improvement.
        candidate_better = brier_model < brier_base - 1e-6
        candidate_gate = "pass" if candidate_better else "fail"
        gates = [
            {
                "name": "challenger_brier_better_than_frequency_baseline",
                "status": candidate_gate,
                "detail": f"Measured Brier: challenger={brier_model:.6f}, baseline={brier_base:.6f}, n={len(eval_idx)}.",
            },
            {
                "name": "independent_operational_evidence",
                "status": "inconclusive",
                "detail": "No sealed independent real-world evidence is present in this build.",
            },
        ]
        decision = "insufficient_evidence"
        evidence_type = (
            "Synthetic engineering fixtures"
            if source_kind == "synthetic_fixture"
            else "Unverified user-supplied labels"
        )
        reason = f"{evidence_type} cannot authorize operational promotion; measured candidate gate {candidate_gate}."
        model_sha = _sha((output_dir / "model-logistic.json").read_bytes())
        release_id = (
            "rel-"
            + _sha(
                _json_bytes(
                    {
                        "dataset_id": dataset_id,
                        "model_sha256": model_sha,
                        "gates": gates,
                        "policy": "engineering-v1",
                    }
                )
            )[:20]
        )
        release = {
            "id": release_id,
            "decision": decision,
            "reason": reason,
            "model_id": "logistic-challenger",
            "model_sha256": model_sha,
            "policy_version": "engineering-v1",
            "scope": "engineering_fixture_or_unverified_uploaded_data",
            "limitations": limitations,
            "gates": gates,
        }
        public_spec = {
            key: value for key, value in spec.items() if not key.startswith("_")
        }
        for filename, payload in [
            ("mission.json", public_spec),
            ("test-cards.json", cards),
            ("release.json", release),
        ]:
            (output_dir / filename).write_bytes(_json_bytes(payload))
        if source_kind == "user_supplied":
            (output_dir / "label-review.json").write_bytes(
                _json_bytes(
                    spec.get(
                        "_label_review",
                        {"status": "unreviewed", "independently_validated": False},
                    )
                )
            )

        cells = []
        pred_by_idx = {int(i): float(eval_probs[k]) for k, i in enumerate(eval_idx)}
        for i in range(len(y)):
            required_available = bool(np.isfinite(x[i, required_idx]))
            prediction = pred_by_idx.get(i)
            evidence = [
                "synthetic_fixture"
                if source_kind == "synthetic_fixture"
                else "user_supplied_csv"
            ]
            if not required_available:
                evidence.append(f"required_feature_missing:{names[required_idx]}")
            if any(not np.isfinite(value) for value in x[i]):
                evidence.append("one_or_more_features_missing")
            cells.append(
                {
                    "id": f"row-{dataset_row_ids[i]}",
                    "lat": float(coords[i, 0]),
                    "lon": float(coords[i, 1]),
                    "split": str(splits[i]),
                    "features": {
                        name: _safe_float(value) for name, value in zip(names, x[i])
                    },
                    "target": int(y[i]),
                    "prediction": prediction if required_available else None,
                    "status": "available" if required_available else "unknown",
                    "evidence": evidence,
                }
            )

        # Manifest covers immutable pipeline outputs by exact output bytes.
        artifact_paths = [
            "dataset.csv",
            "split.json",
            "timeline.csv",
            "timeline.json",
            "model-frequency.json",
            "model-logistic.json",
            "mission.json",
            "test-cards.json",
            "release.json",
        ]
        if source_kind == "user_supplied":
            artifact_paths.append("label-review.json")
        artifacts = []
        for filename in artifact_paths:
            data = (output_dir / filename).read_bytes()
            media_type = "text/csv" if filename.endswith(".csv") else "application/json"
            artifacts.append(
                {
                    "filename": filename,
                    "sha256": _sha(data),
                    "size_bytes": len(data),
                    "media_type": media_type,
                }
            )
        manifest = {
            "schema_version": "factory-manifest/v1",
            "dataset_id": dataset_id,
            "release_id": release_id,
            "artifacts": artifacts,
            "limitations": limitations,
            "split": split_json,
            "metrics": {
                "baseline_brier": brier_base,
                "challenger_brier": brier_model,
                "evaluation_rows": len(eval_idx),
            },
        }
        manifest_data = _json_bytes(manifest)
        (output_dir / "manifest.json").write_bytes(manifest_data)
        artifacts.append(
            {
                "filename": "manifest.json",
                "sha256": _sha(manifest_data),
                "size_bytes": len(manifest_data),
                "media_type": "application/json",
            }
        )
        done(
            "release",
            f"Decision persisted: {decision}; measured candidate gate {candidate_gate}",
        )
        return {
            "dataset": {
                "id": dataset_id,
                "sha256": _sha(dataset_csv.read_bytes()),
                "row_count": len(y),
                "feature_names": names,
                "split_counts": split_counts,
                "source_kind": source_kind,
                "limitations": limitations,
            },
            "models": [
                {
                    "id": "frequency-baseline",
                    "name": "Training-set frequency baseline",
                    "brier": brier_base,
                    "accuracy": acc_base,
                    "n_evaluation": len(eval_idx),
                    "artifact": "model-frequency.json",
                },
                {
                    "id": "logistic-challenger",
                    "name": "Standardized logistic challenger",
                    "brier": brier_model,
                    "accuracy": acc_model,
                    "n_evaluation": len(eval_idx),
                    "artifact": "model-logistic.json",
                },
            ],
            "test_cards": cards,
            "release": release,
            "cells": cells,
            "artifacts": artifacts,
            "summary": f"{source_kind} pipeline completed with {len(y)} rows; challenger Brier {brier_model:.3f} vs baseline {brier_base:.3f} on {len(eval_idx)} shared evaluation rows. Release: {decision}.",
        }
    except Exception as exc:
        fail_unstarted(f"Pipeline stopped: {type(exc).__name__}: {exc}")
        raise
