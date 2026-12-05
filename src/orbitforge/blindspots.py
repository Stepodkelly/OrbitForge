"""Deterministic, development-only blind-spot diagnostics with bounded branching."""

from __future__ import annotations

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

    def lead_run(lead: str) -> dict[str, Any]:
        node_id = f"node:verify.{lead}"

        def finish(result: dict[str, Any]) -> dict[str, Any]:
            node_status = {
                "pass": "succeeded",
                "fail": "failed",
                "inconclusive": "skipped",
            }[result["card"]["status"]]
            emit(node_id, node_status, result["card"]["detail"])
            return result

        emit(
            node_id,
            "running",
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
                status = "fail" if delta > 0.15 else "pass"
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
        node_id = f"node:verify.{lead}"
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
            }
        )
        edges.append({"source": "stage:verify", "target": node_id})
        if result["anomaly"]:
            findings.append(
                {"type": "measured_anomaly", "lead": lead, **result["anomaly"]}
            )

    # An adaptive queue carries actual parent index masks and predictor
    # perturbations forward. Child quantiles are always cut inside their parent.
    queue: list[dict[str, Any]] = []
    all_indices = np.arange(len(y))

    def push(task: dict[str, Any]) -> None:
        if task["depth"] <= MAX_DEPTH:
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
            "node:verify.spatial",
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
                    "parent_id": "node:verify.robustness",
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
                        "parent_id": "node:verify.robustness",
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
                            "parent_id": f"node:verify.{lead}",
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
                            "parent_id": f"node:verify.{lead}",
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
        parent_suffix = parent_node_id.rsplit(".", 1)[-1]
        node_id = f"node:verify.{lead}.d{task['depth']}.{operation}.{node_suffix}.from-{parent_suffix}"
        emit(
            node_id,
            "running",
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
        parent_token = parent_node_id.rsplit(".", 1)[-1]
        card_id = f"{lead}-{operation}-{suffix}-d{task['depth']}-from-{parent_token}"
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
        emit(node_id, node_status, detail)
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
            if operation == "group_slice" or operation in ("low_tail", "high_tail"):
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
                next_index = last_index + 1
                if next_index < len(feature_names):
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
                    # If the dropped feature is last, still inspect group deltas.
                    for group in sorted(np.unique(groups), key=lambda v: str(v)):
                        idx = np.flatnonzero(groups == group)
                        delta, _ = dropout_delta(task["dropout_feature"], idx)
                        if delta is not None and delta > 0:
                            push(
                                {
                                    "lead": lead,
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
    edges.sort(key=lambda item: (item["source"], item["target"]))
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
