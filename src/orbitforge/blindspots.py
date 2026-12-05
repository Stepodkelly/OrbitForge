"""Deterministic, development-only blind-spot diagnostics with bounded branching."""

from __future__ import annotations

import json
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import numpy as np
from sklearn.metrics import brier_score_loss


LEADS = ("spatial", "temporal", "robustness")
ALLOWED_OPERATIONS = {"low_tail", "high_tail", "missingness", "dropout", "group_slice"}
MAX_BUDGET = 12
MAX_DEPTH = 4
MIN_SLICE = 8


def _card(
    card_id: str,
    name: str,
    lead: str,
    status: str,
    sample_count: int,
    metric: str,
    value: float | None,
    baseline: float | None,
    detail: str,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "name": name,
        "lead": lead,
        "status": status,
        "sample_count": int(sample_count),
        "metric": metric,
        "value": value,
        "baseline": baseline,
        "detail": detail,
        "reproduction_command": "pytest tests/test_workbench.py -k blindspot",
    }


def investigate(
    X: np.ndarray,
    y: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    groups: np.ndarray,
    feature_names: list[str],
    seed: int,
    emit: Callable[[str, str, str], None],
    budget: int = 12,
    proposal_provider: Callable[[str, dict[str, Any]], list[dict[str, Any]]]
    | None = None,
    node_prefix: str = "verify",
    root_parent_id: str = "stage:verify",
    robustness_threshold: float = 0.15,
    focus_dropout_feature: str | None = None,
    replay_checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect only caller-supplied development rows; never opens evaluation data.

    This signature deliberately has no timestamps, split vector, or mutable fit
    callback. Temporal claims are therefore inconclusive and no data is refit.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    feature_names = list(feature_names)
    if (
        X.ndim != 2
        or X.shape[1] != len(feature_names)
        or len(y) != len(X)
        or len(groups) != len(y)
    ):
        raise ValueError("X, y, groups, and feature_names must be aligned")
    if not len(feature_names) or not np.isin(y, [0, 1]).all():
        raise ValueError("features are required and labels must be binary 0/1")
    if not np.isfinite(y).all() or not np.isfinite(X[~np.isnan(X)]).all():
        raise ValueError(
            "labels/features must contain finite values or explicit NaN missingness"
        )
    if budget < len(LEADS):
        raise ValueError("budget must allow all three required lead checks")
    budget = min(int(budget), MAX_BUDGET)
    seed = int(seed)
    try:
        base_probabilities = np.asarray(predict(X), dtype=float).reshape(-1)
    except Exception as exc:
        raise ValueError(f"winner predictor failed on development rows: {exc}") from exc
    if (
        base_probabilities.shape != y.shape
        or not np.isfinite(base_probabilities).all()
        or np.any((base_probabilities < 0) | (base_probabilities > 1))
    ):
        raise ValueError(
            "winner predictor must return one finite probability per development row"
        )
    base_brier = float(brier_score_loss(y, base_probabilities))
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    cards: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    root_id = f"node:{node_prefix}"

    def emit_node(
        node_id: str,
        status: str,
        label: str,
        parent_id: str,
        kind: str,
        depth: int,
        detail: str,
    ) -> None:
        emit(
            node_id,
            status,
            json.dumps(
                {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "label": label,
                    "kind": kind,
                    "depth": depth,
                    "status": status,
                    "detail": detail,
                },
                sort_keys=True,
            ),
        )

    def lead_run(lead: str) -> dict[str, Any]:
        node_id = f"{root_id}.{lead}"
        node_label = f"{lead.title()} diagnostic"

        def finish(result: dict[str, Any]) -> dict[str, Any]:
            node_status = {
                "pass": "succeeded",
                "fail": "failed",
                "inconclusive": "skipped",
            }[result["card"]["status"]]
            emit_node(
                node_id,
                node_status,
                node_label,
                root_parent_id,
                "diagnostic",
                0,
                result["card"]["detail"],
            )
            return result

        emit_node(
            node_id,
            "running",
            node_label,
            root_parent_id,
            "diagnostic",
            0,
            f"Inspect {len(y)} development rows for {lead} blind spots",
        )
        try:
            if lead == "spatial":
                group_results = []
                for group in sorted(np.unique(groups), key=lambda v: str(v)):
                    indices = np.flatnonzero(groups == group)
                    if len(indices) < MIN_SLICE:
                        continue
                    score = float(
                        brier_score_loss(y[indices], base_probabilities[indices])
                    )
                    group_results.append((str(group), len(indices), score))
                if not group_results:
                    card = _card(
                        "spatial-group-slice",
                        "Development group slices",
                        lead,
                        "inconclusive",
                        len(y),
                        "max_group_brier",
                        None,
                        base_brier,
                        f"No group met the minimum {MIN_SLICE}-row slice size; no spatial generalization claim is made.",
                    )
                    anomaly = None
                else:
                    worst = max(group_results, key=lambda item: (item[2], item[0]))
                    gap = worst[2] - base_brier
                    status = "fail" if gap > 0.10 else "pass"
                    card = _card(
                        "spatial-group-slice",
                        "Worst adequately sized development group",
                        lead,
                        status,
                        len(y),
                        "worst_group_brier",
                        worst[2],
                        base_brier,
                        f"Worst group {worst[0]}: n={worst[1]}, Brier={worst[2]:.4f}; gap from overall={gap:+.4f}. Groups are diagnostics, not geographic units unless verified upstream.",
                    )
                    anomaly = (
                        {
                            "kind": "group_slice",
                            "group": worst[0],
                            "score": worst[2],
                            "count": worst[1],
                        }
                        if status == "fail"
                        else None
                    )
                return finish(
                    {
                        "lead": lead,
                        "card": card,
                        "anomaly": anomaly,
                        "summary": {
                            "base_brier": base_brier,
                            "group_count": len(group_results),
                            "anomaly": anomaly,
                        },
                    }
                )
            if lead == "temporal":
                card = _card(
                    "temporal-time-order",
                    "Temporal ordering",
                    lead,
                    "inconclusive",
                    0,
                    "time_metadata_available",
                    None,
                    None,
                    "No timestamps or availability metadata were supplied to this diagnostic; temporal behavior was not tested.",
                )
                return finish(
                    {
                        "lead": lead,
                        "card": card,
                        "anomaly": None,
                        "summary": {"time_metadata_available": False, "anomaly": None},
                    }
                )
            feature_results = []
            for index, feature in enumerate(feature_names):
                if index == 0:
                    continue
                if (
                    focus_dropout_feature is not None
                    and feature != focus_dropout_feature
                ):
                    continue
                perturbed = X.copy()
                perturbed[:, index] = np.nan
                probabilities = np.asarray(predict(perturbed), dtype=float).reshape(-1)
                if (
                    probabilities.shape != y.shape
                    or not np.isfinite(probabilities).all()
                ):
                    continue
                score = float(brier_score_loss(y, probabilities))
                feature_results.append(
                    (feature, int(np.isfinite(X[:, index]).sum()), score)
                )
            if not feature_results:
                card = _card(
                    "robustness-optional-dropout",
                    "Optional feature dropout",
                    lead,
                    "inconclusive",
                    len(y),
                    "brier_after_dropout",
                    None,
                    base_brier,
                    "No optional feature was available to perturb; targets were not altered.",
                )
                anomaly = None
            else:
                worst = max(feature_results, key=lambda item: (item[2], item[0]))
                delta = worst[2] - base_brier
                status = "fail" if delta > robustness_threshold else "pass"
                card = _card(
                    "robustness-optional-dropout",
                    "Worst optional feature dropout",
                    lead,
                    status,
                    len(y),
                    "worst_brier_after_dropout",
                    worst[2],
                    base_brier,
                    f"Worst dropout '{worst[0]}' has {worst[1]} observed values; Brier change={delta:+.4f}. All development targets were retained.",
                )
                anomaly = (
                    {
                        "kind": "feature_dropout",
                        "feature": worst[0],
                        "score": worst[2],
                        "delta": delta,
                    }
                    if status == "fail"
                    else None
                )
            return finish(
                {
                    "lead": lead,
                    "card": card,
                    "anomaly": anomaly,
                    "summary": {
                        "base_brier": base_brier,
                        "features_checked": len(feature_results),
                        "anomaly": anomaly,
                        "robustness_threshold": robustness_threshold,
                        "focus_dropout_feature": focus_dropout_feature,
                    },
                }
            )
        except Exception as exc:
            card = _card(
                f"{lead}-diagnostic",
                f"{lead.title()} diagnostic",
                lead,
                "inconclusive",
                0,
                "diagnostic_completed",
                None,
                None,
                f"Diagnostic could not produce a measurement: {type(exc).__name__}: {exc}",
            )
            return finish(
                {
                    "lead": lead,
                    "card": card,
                    "anomaly": None,
                    "summary": {"anomaly": None, "error": str(exc)},
                }
            )

    lead_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(
        max_workers=3, thread_name_prefix="orbitforge-blindspot"
    ) as pool:
        futures = {pool.submit(lead_run, lead): lead for lead in LEADS}
        for future in as_completed(futures):
            result = future.result()
            lead_results[result["lead"]] = result
    for lead in LEADS:
        result = lead_results[lead]
        cards.append(result["card"])
        node_id = f"{root_id}.{lead}"
        node_status = {
            "pass": "succeeded",
            "fail": "failed",
            "inconclusive": "skipped",
        }[result["card"]["status"]]
        nodes.append(
            {
                "id": node_id,
                "label": f"{lead.title()} diagnostic",
                "status": node_status,
                "detail": result["card"]["detail"],
                "depth": 0,
                "parent": root_parent_id,
            }
        )
        edges.append({"source": root_parent_id, "target": node_id})
        if result["anomaly"]:
            findings.append(
                {
                    "type": "measured_anomaly",
                    "lead": lead,
                    "node_id": node_id,
                    "card_id": result["card"]["id"],
                    **result["anomaly"],
                }
            )

    # An adaptive queue carries actual parent index masks and predictor
    # perturbations forward. Child quantiles are always cut inside their parent.
    queue: list[dict[str, Any]] = []
    all_indices = np.arange(len(y))

    def push(task: dict[str, Any]) -> None:
        if replay_checks is None and task["depth"] <= MAX_DEPTH:
            queue.append(task)

    def push_quantiles(
        lead: str,
        parent_id: str,
        parent_indices: np.ndarray,
        depth: int,
        last_feature_index: int,
        reason: str,
        dropout_feature: str | None = None,
    ) -> None:
        next_index = last_feature_index + 1
        if next_index >= len(feature_names):
            return
        feature = feature_names[next_index]
        for operation in ("low_tail", "high_tail"):
            push(
                {
                    "lead": lead,
                    "operation": operation,
                    "feature": feature,
                    "parent_indices": parent_indices.copy(),
                    "parent_id": parent_id,
                    "depth": depth,
                    "last_feature_index": next_index,
                    "dropout_feature": dropout_feature,
                    "reason": reason,
                    "origin": "adaptive",
                }
            )

    def dropout_delta(
        feature: str, indices: np.ndarray
    ) -> tuple[float | None, float | None]:
        if len(indices) < MIN_SLICE:
            return None, None
        index = feature_names.index(feature)
        perturbed = X[indices].copy()
        perturbed[:, index] = np.nan
        probabilities = np.asarray(predict(perturbed), dtype=float).reshape(-1)
        if (
            probabilities.shape != (len(indices),)
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            return None, None
        reference = float(brier_score_loss(y[indices], base_probabilities[indices]))
        return float(brier_score_loss(y[indices], probabilities)) - reference, reference

    spatial_anomaly = lead_results["spatial"]["anomaly"]
    if spatial_anomaly:
        group_mask = np.array(
            [str(value) == str(spatial_anomaly["group"]) for value in groups]
        )
        group_indices = np.flatnonzero(group_mask)
        # The lead already measured this group's Brier. Refine directly into the
        # next feature's tails instead of repeating the same whole-group check.
        push_quantiles(
            "spatial",
            f"{root_id}.spatial",
            group_indices,
            1,
            -1,
            "Measured worst-group anomaly",
        )
    robust_anomaly = lead_results["robustness"]["anomaly"]
    if robust_anomaly:
        dropped_feature = robust_anomaly["feature"]
        affected = []
        for group in sorted(np.unique(groups), key=lambda v: str(v)):
            indices = np.flatnonzero(groups == group)
            delta, _ = dropout_delta(dropped_feature, indices)
            if delta is not None and delta > 0:
                affected.append((delta, str(group), indices))
        # Localize only the three largest measured group deltas, plus two next
        # feature tails. Queue priority remains reproducible by measured value.
        for delta, group, indices in sorted(
            affected, key=lambda item: (-item[0], item[1])
        )[:3]:
            push(
                {
                    "lead": "robustness",
                    "operation": "dropout_group",
                    "feature": dropped_feature,
                    "group": group,
                    "parent_indices": indices,
                    "parent_id": f"{root_id}.robustness",
                    "depth": 1,
                    "last_feature_index": -1,
                    "dropout_feature": dropped_feature,
                    "priority": delta,
                    "reason": "Measured optional-feature dropout degradation by group",
                    "origin": "adaptive",
                }
            )
        slice_index = next(
            (
                i
                for i in range(len(feature_names))
                if feature_names[i] != dropped_feature
            ),
            None,
        )
        if slice_index is not None:
            slice_feature = feature_names[slice_index]
            for operation in ("dropout_low_tail", "dropout_high_tail"):
                push(
                    {
                        "lead": "robustness",
                        "operation": operation,
                        "feature": dropped_feature,
                        "slice_feature": slice_feature,
                        "parent_indices": all_indices.copy(),
                        "parent_id": f"{root_id}.robustness",
                        "depth": 1,
                        "last_feature_index": slice_index,
                        "dropout_feature": dropped_feature,
                        "priority": float(robust_anomaly["delta"]),
                        "reason": "Measured optional-feature dropout degradation by feature tail",
                        "origin": "adaptive",
                    }
                )
    if proposal_provider is not None:

        def request_proposals(
            lead: str,
        ) -> tuple[str, list[dict[str, Any]] | None, str | None]:
            summary = {
                **lead_results[lead]["summary"],
                "feature_names": feature_names,
                "allowed_operations": sorted(ALLOWED_OPERATIONS - {"group_slice"}),
            }
            try:
                return lead, proposal_provider(lead, summary), None
            except Exception as exc:
                return lead, None, f"{type(exc).__name__}: {exc}"

        with ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="orbitforge-proposal"
        ) as pool:
            provider_results = list(pool.map(request_proposals, LEADS))
        for lead, proposed, error in provider_results:
            if error is not None:
                findings.append(
                    {"type": "proposal_provider_error", "lead": lead, "detail": error}
                )
                continue
            for item in proposed or []:
                if not isinstance(item, dict):
                    findings.append(
                        {
                            "type": "proposal_rejected",
                            "lead": lead,
                            "reason": "proposal must be an object",
                        }
                    )
                    continue
                feature = item.get("feature")
                operation = item.get("operation")
                if (
                    operation in {"low_tail", "high_tail", "missingness", "dropout"}
                    and feature in feature_names
                ):
                    feature_index = feature_names.index(feature)
                    push(
                        {
                            "lead": lead,
                            "operation": operation,
                            "feature": feature,
                            "parent_indices": all_indices.copy(),
                            "parent_id": f"{root_id}.{lead}",
                            "depth": 1,
                            "last_feature_index": feature_index,
                            "dropout_feature": feature
                            if operation == "dropout"
                            else None,
                            "reason": str(
                                item.get("reason", "Caller-proposed diagnostic")
                            ),
                            "origin": "provider",
                        }
                    )
                elif operation == "group_slice" and str(item.get("group")) in {
                    str(v) for v in np.unique(groups)
                }:
                    idx = np.flatnonzero(
                        np.array([str(v) == str(item["group"]) for v in groups])
                    )
                    push(
                        {
                            "lead": lead,
                            "operation": "group_slice",
                            "feature": None,
                            "group": str(item["group"]),
                            "parent_indices": idx,
                            "parent_id": f"{root_id}.{lead}",
                            "depth": 1,
                            "last_feature_index": -1,
                            "dropout_feature": None,
                            "reason": str(
                                item.get("reason", "Caller-proposed group slice")
                            ),
                            "origin": "provider",
                        }
                    )
                else:
                    findings.append(
                        {
                            "type": "proposal_rejected",
                            "lead": lead,
                            "reason": "operation or feature is outside the allowlist",
                            "proposal": item,
                        }
                    )

    def task_key(task: dict[str, Any]) -> tuple[Any, ...]:
        # Measured anomalies with the largest effect are examined first; all ties
        # use stable lead/feature/group/operation ordering.
        return (
            -float(task.get("priority", 0.0)),
            LEADS.index(task["lead"]),
            task["depth"],
            str(task.get("feature", "")),
            str(task.get("slice_feature", "")),
            str(task.get("group", "")),
            task["operation"],
            task["parent_id"],
        )

    seen: set[tuple[Any, ...]] = set()
    while queue and len(cards) < budget:
        queue.sort(key=task_key)
        task = queue.pop(0)
        lead, operation = task["lead"], task["operation"]
        feature = task.get("feature")
        feature_index = (
            feature_names.index(feature) if feature in feature_names else None
        )
        parent_indices = np.asarray(task["parent_indices"], dtype=int)
        key = (
            task["parent_id"],
            operation,
            str(feature),
            str(task.get("slice_feature", "")),
            str(task.get("group", "")),
            tuple(parent_indices.tolist()),
        )
        if key in seen:
            continue
        seen.add(key)
        parent_node_id = task["parent_id"]
        node_suffix = feature or f"group-{task.get('group', 'all')}"
        identity_payload = json.dumps(
            {
                "parent": parent_node_id,
                "operation": operation,
                "feature": feature,
                "slice_feature": task.get("slice_feature"),
                "group": task.get("group"),
                "indices": parent_indices.tolist(),
            },
            sort_keys=True,
        )
        identity_hash = hashlib.sha256(identity_payload.encode()).hexdigest()[:10]
        node_id = f"{root_id}.{lead}.d{task['depth']}.{operation}.{node_suffix}.{identity_hash}"
        emit_node(
            node_id,
            "running",
            f"{lead.title()} {operation.replace('_', ' ')}",
            parent_node_id,
            "test",
            task["depth"],
            f"Run depth {task['depth']} {operation} diagnostic on {len(parent_indices)} parent rows",
        )
        status, value, detail = "inconclusive", None, "No measurement was available."
        metric = "slice_brier"
        baseline = None
        sample_count = 0
        measured_indices = parent_indices
        if operation in ("low_tail", "high_tail"):
            idx = feature_names.index(feature)
            valid_parent = parent_indices[np.isfinite(X[parent_indices, idx])]
            if len(valid_parent) >= MIN_SLICE:
                threshold = float(np.quantile(X[valid_parent, idx], 0.5))
                if operation == "low_tail":
                    measured_indices = valid_parent[X[valid_parent, idx] <= threshold]
                else:
                    measured_indices = valid_parent[X[valid_parent, idx] >= threshold]
            else:
                measured_indices = np.array([], dtype=int)
            baseline = base_brier
            sample_count = len(measured_indices)
            if sample_count >= MIN_SLICE:
                if task.get("dropout_feature"):
                    value, _ = dropout_delta(task["dropout_feature"], measured_indices)
                    baseline, metric = 0.0, "slice_brier_delta_after_dropout"
                    status = (
                        "inconclusive"
                        if value is None
                        else ("fail" if value > 0.10 else "pass")
                    )
                    detail = (
                        f"Measured Brier delta={value:.4f} after hiding '{task['dropout_feature']}' on {operation.replace('_', ' ')} of '{feature}' constrained to {len(parent_indices)} parent rows (n={sample_count})."
                        if value is not None
                        else f"Brier delta unavailable after hiding '{task['dropout_feature']}' on {operation.replace('_', ' ')} of '{feature}' constrained to {len(parent_indices)} parent rows (n={sample_count}); check is inconclusive."
                    )
                else:
                    value = float(
                        brier_score_loss(
                            y[measured_indices], base_probabilities[measured_indices]
                        )
                    )
                    status = "fail" if value > base_brier + 0.10 else "pass"
                    detail = f"Measured Brier={value:.4f} on the {operation.replace('_', ' ')} half of '{feature}' constrained to {len(parent_indices)} parent rows (n={sample_count}); overall development Brier={base_brier:.4f}."
            else:
                detail = f"{operation} of '{feature}' contains {sample_count} rows; minimum slice is {MIN_SLICE}."
        elif operation == "group_slice":
            sample_count = len(parent_indices)
            baseline = base_brier
            if sample_count >= MIN_SLICE:
                value = float(
                    brier_score_loss(
                        y[parent_indices], base_probabilities[parent_indices]
                    )
                )
                status = "fail" if value > base_brier + 0.10 else "pass"
                detail = f"Measured Brier={value:.4f} for development group {task['group']} (n={sample_count}); overall development Brier={base_brier:.4f}."
            else:
                detail = f"Group {task['group']} has {sample_count} rows; minimum slice is {MIN_SLICE}."
        elif operation == "missingness":
            idx = feature_names.index(feature)
            measured_indices = parent_indices[~np.isfinite(X[parent_indices, idx])]
            sample_count = len(measured_indices)
            baseline = base_brier
            if sample_count >= MIN_SLICE:
                value = float(
                    brier_score_loss(
                        y[measured_indices], base_probabilities[measured_indices]
                    )
                )
                status = "fail" if value > base_brier + 0.10 else "pass"
                detail = f"Measured Brier={value:.4f} where '{feature}' is missing within {len(parent_indices)} parent rows (n={sample_count})."
            else:
                detail = f"'{feature}' is missing in {sample_count} parent rows; minimum slice is {MIN_SLICE}."
        elif operation == "dropout":
            perturbed = X[parent_indices].copy()
            perturbed[:, feature_index] = np.nan
            probabilities = np.asarray(predict(perturbed), dtype=float).reshape(-1)
            sample_count = len(parent_indices)
            valid_probabilities = (
                probabilities.shape == (sample_count,)
                and np.isfinite(probabilities).all()
                and not np.any((probabilities < 0) | (probabilities > 1))
            )
            value = (
                float(brier_score_loss(y[parent_indices], probabilities))
                if valid_probabilities
                else None
            )
            baseline = base_brier
            status = (
                "inconclusive"
                if value is None
                else ("fail" if value > base_brier + 0.15 else "pass")
            )
            metric = "brier_after_dropout"
            detail = f"Feature '{feature}' hidden for {sample_count} development rows; labels retained."
        elif operation == "dropout_group":
            delta, local_baseline = dropout_delta(
                task["dropout_feature"], parent_indices
            )
            value, baseline, sample_count = delta, 0.0, len(parent_indices)
            status = (
                "inconclusive"
                if delta is None
                else ("fail" if delta > 0.10 else "pass")
            )
            metric = "group_brier_delta_after_dropout"
            detail = f"Measured Brier delta after hiding '{task['dropout_feature']}' in group {task['group']}: {delta if delta is not None else 'unavailable'}; reference group Brier={local_baseline if local_baseline is not None else 'unavailable'} (n={sample_count})."
        elif operation in ("dropout_low_tail", "dropout_high_tail"):
            slice_feature = task["slice_feature"]
            idx = feature_names.index(slice_feature)
            valid_parent = parent_indices[np.isfinite(X[parent_indices, idx])]
            threshold = (
                float(np.quantile(X[valid_parent, idx], 0.5))
                if len(valid_parent) >= MIN_SLICE
                else None
            )
            if threshold is not None:
                if operation == "dropout_low_tail":
                    measured_indices = valid_parent[X[valid_parent, idx] <= threshold]
                else:
                    measured_indices = valid_parent[X[valid_parent, idx] >= threshold]
            else:
                measured_indices = np.array([], dtype=int)
            delta, local_baseline = dropout_delta(
                task["dropout_feature"], measured_indices
            )
            value, baseline, sample_count = delta, 0.0, len(measured_indices)
            status = (
                "inconclusive"
                if delta is None
                else ("fail" if delta > 0.10 else "pass")
            )
            metric = "tail_brier_delta_after_dropout"
            detail = f"Measured Brier delta after hiding '{task['dropout_feature']}' within {operation.replace('dropout_', '')} of '{slice_feature}' (n={sample_count}); reference slice Brier={local_baseline if local_baseline is not None else 'unavailable'}."

        suffix = feature or f"group-{task.get('group', 'all')}"
        card_id = f"{lead}-{operation}-{suffix}-d{task['depth']}-{identity_hash}"
        card = _card(
            card_id,
            f"{lead.title()} · {operation.replace('_', ' ')} · {suffix}",
            lead,
            status,
            sample_count,
            metric,
            value,
            baseline,
            detail,
        )
        if (
            status == "fail"
            and lead == "robustness"
            and operation
            in {
                "dropout",
                "dropout_group",
                "dropout_low_tail",
                "dropout_high_tail",
                "low_tail",
                "high_tail",
            }
        ):
            dropped = task.get("dropout_feature") or (
                feature if operation.startswith("dropout") else None
            )
            if dropped in feature_names:
                card["replay_spec"] = {
                    "source_card_id": card_id,
                    "source_node_id": node_id,
                    "operation": operation,
                    "feature": dropped,
                    "row_indices": [int(i) for i in measured_indices],
                    "metric_mode": "absolute_vs_overall"
                    if operation == "dropout"
                    else "local_delta",
                    "failure_threshold": 0.15 if operation == "dropout" else 0.10,
                }
        cards.append(card)
        node_status = {
            "pass": "succeeded",
            "fail": "failed",
            "inconclusive": "skipped",
        }[status]
        nodes.append(
            {
                "id": node_id,
                "label": card["name"],
                "status": node_status,
                "detail": detail,
                "depth": task["depth"],
                "parent": parent_node_id,
            }
        )
        edges.append({"source": parent_node_id, "target": node_id})
        emit_node(
            node_id,
            node_status,
            card["name"],
            parent_node_id,
            "test",
            task["depth"],
            detail,
        )
        if task["origin"] == "provider":
            findings.append(
                {
                    "type": "proposal_accepted",
                    "lead": lead,
                    "operation": operation,
                    "feature": feature,
                    "node_id": node_id,
                    "reason": task["reason"],
                }
            )
        if status == "fail":
            findings.append(
                {
                    "type": "measured_anomaly",
                    "lead": lead,
                    "card_id": card_id,
                    "value": value,
                    "metric": metric,
                    "depth": task["depth"],
                }
            )
            last_index = task["last_feature_index"]
            if operation in ("group_slice", "low_tail", "high_tail"):
                push_quantiles(
                    lead,
                    node_id,
                    measured_indices,
                    task["depth"] + 1,
                    last_index,
                    f"Failed parent slice {card_id}",
                    task.get("dropout_feature"),
                )
            elif operation in (
                "dropout",
                "dropout_group",
                "dropout_low_tail",
                "dropout_high_tail",
            ):
                if last_index + 1 < len(feature_names):
                    push_quantiles(
                        lead,
                        node_id,
                        measured_indices,
                        task["depth"] + 1,
                        last_index,
                        f"Failed dropout slice {card_id}",
                        task["dropout_feature"],
                    )
                elif operation == "dropout":
                    for group in sorted(np.unique(groups), key=lambda v: str(v)):
                        idx = np.flatnonzero(groups == group)
                        delta, _ = dropout_delta(task["dropout_feature"], idx)
                        if delta is not None and delta > 0:
                            push(
                                {
                                    "lead": "robustness",
                                    "operation": "dropout_group",
                                    "feature": task["dropout_feature"],
                                    "group": str(group),
                                    "parent_indices": idx,
                                    "parent_id": node_id,
                                    "depth": task["depth"] + 1,
                                    "last_feature_index": last_index,
                                    "dropout_feature": task["dropout_feature"],
                                    "priority": delta,
                                    "reason": f"Failed dropout localized by group after {card_id}",
                                    "origin": "adaptive",
                                }
                            )
        if task.get("origin") == "adaptive":
            repairs.append(
                {
                    "action": "branch_diagnostic",
                    "node_id": node_id,
                    "validated": True,
                    "changed_training_data_or_model": False,
                }
            )

    # A repair replay reuses the exact development index masks and thresholds
    # that produced failed dropout subgroup findings. It never reselects slices.
    if replay_checks is not None:
        replay_parent = f"{root_id}.robustness"
        for index, check in enumerate(replay_checks, start=1):
            source_card_id = str(check.get("source_card_id", f"finding-{index}"))
            feature = check.get("feature")
            source_indices = np.asarray(check.get("row_indices", []), dtype=int)
            valid_indices = source_indices[
                (source_indices >= 0) & (source_indices < len(y))
            ]
            node_id = f"{root_id}.robustness.replay-{index}"
            card_id = f"retest-{source_card_id}"
            emit_node(
                node_id,
                "running",
                f"Replay {source_card_id}",
                replay_parent,
                "retest",
                2,
                f"Replay the exact {len(valid_indices)} development rows from {source_card_id}.",
            )
            value = None
            sample_count = len(valid_indices)
            status = "inconclusive"
            detail = (
                "Finding replay unavailable: feature or retained row mask was invalid."
            )
            metric = "dropout_brier_delta"
            if feature in feature_names and sample_count >= MIN_SLICE:
                dropped = X[valid_indices].copy()
                dropped[:, feature_names.index(feature)] = np.nan
                replay_probs = np.asarray(predict(dropped), dtype=float).reshape(-1)
                if (
                    replay_probs.shape == (sample_count,)
                    and np.isfinite(replay_probs).all()
                    and np.all((replay_probs >= 0) & (replay_probs <= 1))
                ):
                    dropped_brier = float(
                        brier_score_loss(y[valid_indices], replay_probs)
                    )
                    if check.get("metric_mode") == "absolute_vs_overall":
                        value = dropped_brier - base_brier
                        metric = "brier_delta_vs_development_overall"
                    else:
                        local_base = float(
                            brier_score_loss(
                                y[valid_indices], base_probabilities[valid_indices]
                            )
                        )
                        value = dropped_brier - local_base
                    threshold = float(check.get("failure_threshold", 0.10))
                    status = "fail" if value > threshold else "pass"
                    detail = (
                        f"Measured replay delta={value:+.5f} on the identical {sample_count}-row mask; "
                        f"failure threshold={threshold:.5f}; source finding={source_card_id}."
                    )
            card = _card(
                card_id,
                f"Retest exact dropout slice · {source_card_id}",
                "robustness",
                status,
                sample_count,
                metric,
                value,
                0.0,
                detail,
            )
            card["replay_of"] = source_card_id
            card["replay_source_node_id"] = check.get("source_node_id")
            card["replay_scope"] = check.get("scope", "exact_slice")
            cards.append(card)
            node_status = {
                "pass": "succeeded",
                "fail": "failed",
                "inconclusive": "skipped",
            }[status]
            nodes.append(
                {
                    "id": node_id,
                    "label": card["name"],
                    "status": node_status,
                    "detail": detail,
                    "depth": 2,
                    "parent": replay_parent,
                }
            )
            edges.append({"source": replay_parent, "target": node_id})
            emit_node(
                node_id, node_status, card["name"], replay_parent, "retest", 2, detail
            )
            if status == "fail":
                findings.append(
                    {
                        "type": "retest_failure",
                        "lead": "robustness",
                        "card_id": card_id,
                        "replay_of": source_card_id,
                        "node_id": node_id,
                        "value": value,
                        "metric": metric,
                    }
                )
    if queue and len(cards) >= budget:
        findings.append(
            {
                "type": "budget_exhausted",
                "budget": budget,
                "checks_completed": len(cards),
                "checks_waiting": len(queue),
                "maximum_depth": MAX_DEPTH,
            }
        )

    # Stable sorting makes graph/artifact output reproducible despite worker completion order.
    cards.sort(key=lambda item: (LEADS.index(item["lead"]), item["id"]))
    nodes.sort(key=lambda item: item["id"])
    edges = sorted({(edge["source"], edge["target"]) for edge in edges})
    edges = [{"source": source, "target": target} for source, target in edges]
    findings.sort(
        key=lambda item: (
            str(item.get("lead", "")),
            str(item.get("type", "")),
            str(item.get("card_id", item.get("feature", ""))),
        )
    )
    repairs.sort(
        key=lambda item: (str(item.get("node_id", "")), str(item.get("action", "")))
    )
    return {
        "test_cards": cards,
        "nodes": nodes,
        "edges": edges,
        "findings": findings,
        "repairs": repairs,
    }
