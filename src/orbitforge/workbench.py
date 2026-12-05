"""Bounded parallel model training and development-only candidate selection."""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_ORDER = (
    "frequency-baseline",
    "logistic-challenger",
    "random-forest",
    "gradient-boosting",
    "neural-mlp",
)
OPTIONAL_MODELS = MODEL_ORDER[1:]


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def _emit_node(
    emit: Callable[[str, str, str], None],
    node_id: str,
    status: str,
    label: str,
    parent_id: str,
    kind: str,
    detail: Any,
    depth: int = 0,
) -> None:
    message = {
        "node_id": node_id,
        "parent_id": parent_id,
        "label": label,
        "kind": kind,
        "depth": depth,
        "status": status,
        "detail": detail,
    }
    emit(node_id, status, json.dumps(message, sort_keys=True))


def _brier(y: np.ndarray, probabilities: np.ndarray) -> float:
    return float(brier_score_loss(y, probabilities))


def _device_info(config: dict[str, Any]) -> dict[str, Any]:
    backend = config.get("neural_backend", "sklearn")
    requested = config.get("device")
    if backend != "torch":
        return {
            "backend": "sklearn",
            "requested_device": None,
            "actual_device": "cpu",
            "available": True,
            "gradient_epochs": None,
            "detail": "Default MLPClassifier backend; estimator runs on CPU.",
        }
    try:
        import torch
    except ImportError:
        return {
            "backend": "torch",
            "requested_device": requested,
            "actual_device": None,
            "available": False,
            "gradient_epochs": None,
            "detail": "PyTorch is not installed; no device fallback was attempted.",
        }
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested not in ("cpu", "cuda", "mps"):
        return {
            "backend": "torch",
            "requested_device": requested,
            "actual_device": None,
            "available": False,
            "gradient_epochs": None,
            "detail": "Choose an explicit device: cpu, cuda, or mps.",
        }
    available = (
        requested == "cpu"
        or (requested == "cuda" and torch.cuda.is_available())
        or (
            requested == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
    )
    return {
        "backend": "torch",
        "requested_device": requested,
        "actual_device": requested if available else None,
        "available": available,
        "gradient_epochs": None,
        "detail": f"PyTorch device {requested} is available."
        if available
        else f"Requested PyTorch device {requested} is unavailable; no fallback was attempted.",
    }


def _torch_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    epochs: int,
    device_name: str,
    feature_names: list[str],
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if device_name == "cuda":
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device_name)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_train)
    train_imputed = imputer.transform(X_train)
    mean = train_imputed.mean(axis=0)
    scale = train_imputed.std(axis=0)
    scale[scale == 0] = 1.0
    train_scaled = (train_imputed - mean) / scale
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 24), nn.ReLU(), nn.Linear(24, 1)
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.tensor(train_scaled, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32, device=device)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimizer.step()
    model.eval()

    def predict(data: np.ndarray) -> np.ndarray:
        values = imputer.transform(np.asarray(data, dtype=float))
        values = (values - mean) / scale
        with torch.no_grad():
            tensor = torch.tensor(values, dtype=torch.float32, device=device)
            return torch.sigmoid(model(tensor)).cpu().numpy().reshape(-1)

    state = {
        key: value.detach().cpu().numpy().tolist()
        for key, value in model.state_dict().items()
    }
    artifact = {
        "id": "neural-mlp",
        "kind": "torch_mlp",
        "feature_names": feature_names,
        "required_feature": feature_names[0],
        "imputer_statistics": [float(v) for v in imputer.statistics_],
        "scaler_mean": [float(v) for v in mean],
        "scaler_scale": [float(v) for v in scale],
        "hidden_activation": "relu",
        "output_activation": "sigmoid",
        "state_dict": state,
        "device": device_name,
        "gradient_epochs": epochs,
        "seed": seed,
    }
    return predict, artifact


def _artifact_for(
    model_id: str,
    estimator: Any,
    feature_names: list[str],
    seed: int,
    train_count: int,
    dev_count: int,
    eval_ids: list[int],
    device: dict[str, Any] | None = None,
) -> dict[str, Any]:
    common = {
        "id": model_id,
        "feature_names": feature_names,
        "required_feature": feature_names[0],
        "seed": seed,
        "training_rows": train_count,
        "development_rows": dev_count,
        "evaluation_row_ids": eval_ids,
    }
    if model_id == "frequency-baseline":
        return {
            **common,
            "kind": "constant_probability",
            "probability": float(estimator),
        }
    if model_id == "logistic-challenger":
        imputer, scaler, classifier = estimator
        return {
            **common,
            "kind": "standardized_logistic_regression",
            "required_feature": feature_names[0],
            "imputation": "training-median",
            "imputer_statistics": [float(v) for v in imputer.statistics_],
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
            "intercept": float(classifier.intercept_[0]),
            "coefficients": [float(v) for v in classifier.coef_[0]],
        }
    component = estimator[-1] if hasattr(estimator, "steps") else estimator
    imputer = estimator[0] if hasattr(estimator, "steps") else None
    median = (
        [float(v) for v in imputer.statistics_]
        if imputer is not None and hasattr(imputer, "statistics_")
        else []
    )
    if model_id == "random-forest":
        trees = []
        for fitted_tree in component.estimators_:
            tree = fitted_tree.tree_
            values = []
            for node in range(tree.node_count):
                counts = tree.value[node, 0].astype(float)
                total = float(counts.sum())
                values.append(float(counts[1] / total) if total else 0.5)
            trees.append(
                {
                    "feature": tree.feature.tolist(),
                    "threshold": tree.threshold.tolist(),
                    "left": tree.children_left.tolist(),
                    "right": tree.children_right.tolist(),
                    "positive_probability": values,
                }
            )
        return {
            **common,
            "kind": "random_forest",
            "imputation": "training-median",
            "imputer_statistics": median,
            "trees": trees,
            "classes": [int(v) for v in component.classes_],
        }
    if model_id == "gradient-boosting":
        trees = []
        for fitted_tree in component.estimators_[:, 0]:
            tree = fitted_tree.tree_
            trees.append(
                {
                    "feature": tree.feature.tolist(),
                    "threshold": tree.threshold.tolist(),
                    "left": tree.children_left.tolist(),
                    "right": tree.children_right.tolist(),
                    "leaf_value": [
                        float(tree.value[i, 0, 0]) for i in range(tree.node_count)
                    ],
                }
            )
        prior = float(component.init_.class_prior_[1])
        prior = min(max(prior, 1e-12), 1 - 1e-12)
        return {
            **common,
            "kind": "gradient_boosting",
            "imputation": "training-median",
            "imputer_statistics": median,
            "trees": trees,
            "learning_rate": float(component.learning_rate),
            "initial_log_odds": math.log(prior / (1 - prior)),
        }
    if model_id == "neural-mlp":
        scaler = (
            estimator[1]
            if hasattr(estimator, "steps") and len(estimator.steps) > 2
            else None
        )
        return {
            **common,
            "kind": "sklearn_mlp",
            "imputation": "training-median",
            "imputer_statistics": median,
            "scaler_mean": [float(v) for v in scaler.mean_]
            if scaler is not None
            else [],
            "scaler_scale": [float(v) for v in scaler.scale_]
            if scaler is not None
            else [],
            "hidden_activation": component.activation,
            "output_activation": component.out_activation_,
            "weights": [
                [[float(v) for v in row] for row in layer] for layer in component.coefs_
            ],
            "biases": [[float(v) for v in layer] for layer in component.intercepts_],
        }
    params = (
        component.get_params(deep=False) if hasattr(component, "get_params") else {}
    )
    safe_params = {
        key: (
            value
            if isinstance(value, (str, int, float, bool, type(None), list, tuple))
            else repr(value)
        )
        for key, value in params.items()
    }
    return {
        **common,
        "kind": model_id,
        "parameters": safe_params,
        "device": (device or {}).get("actual_device"),
    }


def train_candidates(
    X: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    feature_names: list[str],
    seed: int,
    output_dir: Path,
    emit: Callable[[str, str, str], None],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit candidates concurrently, select on development rows, then score eval rows.

    X/y/splits are aligned arrays. The evaluation partition is never used to fit
    or select a candidate; it is opened only for reporting same-row metrics.
    """
    config = dict(config or {})
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    splits = np.asarray(splits)
    feature_names = list(feature_names)
    if (
        X.ndim != 2
        or X.shape[1] != len(feature_names)
        or len(y) != len(X)
        or len(splits) != len(y)
    ):
        raise ValueError("X, y, splits, and feature_names must be aligned")
    if len(feature_names) == 0 or len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must be non-empty and unique")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("binary labels 0/1 are required")
    if not set(np.unique(splits)).issubset({"train", "development", "evaluation"}):
        raise ValueError("split values must be train, development, or evaluation")
    train_idx = np.flatnonzero(splits == "train")
    dev_idx = np.flatnonzero(splits == "development")
    eval_idx = np.flatnonzero(splits == "evaluation")
    if (
        min(len(train_idx), len(dev_idx), len(eval_idx)) == 0
        or len(np.unique(y[train_idx])) < 2
    ):
        raise ValueError(
            "train, development, evaluation rows and both training classes are required"
        )
    seed = int(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_ids = config.get("model_ids")
    if requested_ids is None:
        requested_ids = list(MODEL_ORDER)
    if not isinstance(requested_ids, (list, tuple)) or any(
        model not in MODEL_ORDER for model in requested_ids
    ):
        raise ValueError(f"model_ids may contain only {list(MODEL_ORDER)}")
    model_ids = [model for model in MODEL_ORDER if model in requested_ids]
    if "frequency-baseline" not in model_ids:
        model_ids.insert(0, "frequency-baseline")
    max_iter = max(50, min(int(config.get("max_iterations", 400)), 1000))
    epochs = max(1, min(int(config.get("neural_epochs", 80)), 500))
    device = _device_info(config)
    if config.get("neural_backend", "sklearn") not in ("sklearn", "torch"):
        raise ValueError("neural_backend must be sklearn or torch")

    def run_one(model_id: str) -> dict[str, Any]:
        node_id = f"node:train.{model_id}"
        _emit_node(
            emit,
            node_id,
            "running",
            model_id.replace("-", " ").title(),
            "stage:train",
            "candidate-training",
            {
                "model_id": model_id,
                "train_rows": len(train_idx),
                "development_rows": len(dev_idx),
            },
        )
        repairs: list[dict[str, Any]] = []
        artifact_override = None
        try:
            if model_id == "frequency-baseline":
                fitted: Any = float(np.mean(y[train_idx]))
                predict = lambda values: np.full(len(values), fitted, dtype=float)
                estimator_for_artifact = fitted
            elif model_id == "logistic-challenger":
                x_train = X[train_idx]
                if config.get("degraded_candidate"):
                    x_train = x_train[
                        np.random.default_rng(seed + 10001).permutation(len(x_train))
                    ]
                imputer = SimpleImputer(strategy="median", keep_empty_features=True)
                scaler = StandardScaler()
                classifier = LogisticRegression(random_state=seed, max_iter=max_iter)
                imputed = imputer.fit_transform(x_train)
                scaled = scaler.fit_transform(imputed)
                classifier.fit(scaled, y[train_idx])
                if int(np.max(classifier.n_iter_)) >= max_iter:
                    retry_budget = min(1000, max_iter * 2)
                    repair_node = f"{node_id}.repair-1"
                    _emit_node(
                        emit,
                        repair_node,
                        "running",
                        "Retry logistic convergence",
                        node_id,
                        "repair-attempt",
                        {
                            "action": "retry_with_capped_iteration_budget",
                            "from": max_iter,
                            "to": retry_budget,
                        },
                        1,
                    )
                    classifier = LogisticRegression(
                        random_state=seed, max_iter=retry_budget
                    )
                    classifier.fit(scaled, y[train_idx])
                    retry_probs = classifier.predict_proba(
                        scaler.transform(imputer.transform(X[dev_idx]))
                    )[:, 1]
                    retry_converged = int(np.max(classifier.n_iter_)) < retry_budget
                    retry_valid = (
                        retry_converged
                        and np.isfinite(retry_probs).all()
                        and np.all((retry_probs >= 0) & (retry_probs <= 1))
                    )
                    repairs.append(
                        {
                            "model_id": model_id,
                            "action": "retry_with_capped_iteration_budget",
                            "from": max_iter,
                            "to": retry_budget,
                            "validated": bool(retry_valid),
                            "converged": bool(retry_converged),
                            "finite_development_probabilities": bool(
                                np.isfinite(retry_probs).all()
                            ),
                        }
                    )
                    if not retry_valid:
                        _emit_node(
                            emit,
                            repair_node,
                            "failed",
                            "Retry logistic convergence",
                            node_id,
                            "repair-attempt",
                            "Retry did not converge or produced invalid development probabilities; candidate discarded.",
                            1,
                        )
                        raise RuntimeError("bounded logistic repair failed validation")
                    _emit_node(
                        emit,
                        repair_node,
                        "succeeded",
                        "Retry logistic convergence",
                        node_id,
                        "repair-attempt",
                        "Retry converged and produced finite development probabilities.",
                        1,
                    )
                fitted = (imputer, scaler, classifier)
                estimator_for_artifact = fitted

                def predict(values: np.ndarray) -> np.ndarray:
                    return classifier.predict_proba(
                        scaler.transform(
                            imputer.transform(np.asarray(values, dtype=float))
                        )
                    )[:, 1]
            elif model_id in ("random-forest", "gradient-boosting", "neural-mlp"):
                x_train = X[train_idx]
                if config.get("degraded_candidate"):
                    x_train = x_train[
                        np.random.default_rng(
                            seed + 10001 + MODEL_ORDER.index(model_id)
                        ).permutation(len(x_train))
                    ]
                if model_id == "random-forest":
                    estimator = make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        RandomForestClassifier(
                            n_estimators=120,
                            min_samples_leaf=2,
                            random_state=seed,
                            n_jobs=1,
                        ),
                    )
                elif model_id == "gradient-boosting":
                    estimator = make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        GradientBoostingClassifier(
                            n_estimators=80,
                            max_depth=2,
                            learning_rate=0.05,
                            random_state=seed,
                        ),
                    )
                elif config.get("neural_backend", "sklearn") == "torch":
                    if not device["available"]:
                        raise RuntimeError(device["detail"])
                    predict, torch_artifact = _torch_candidate(
                        x_train,
                        y[train_idx],
                        seed,
                        epochs,
                        device["actual_device"],
                        feature_names,
                    )
                    fitted = {"predict": predict, "artifact": torch_artifact}
                    artifact_override = torch_artifact
                    estimator_for_artifact = torch_artifact
                else:
                    mlp = MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        alpha=0.01,
                        max_iter=max_iter,
                        tol=1e-3,
                        random_state=seed,
                        early_stopping=False,
                    )
                    estimator = make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        StandardScaler(),
                        mlp,
                    )
                if (
                    model_id != "neural-mlp"
                    or config.get("neural_backend", "sklearn") != "torch"
                ):
                    estimator.fit(x_train, y[train_idx])
                    if (
                        model_id == "neural-mlp"
                        and int(estimator[-1].n_iter_) >= max_iter
                    ):
                        retry_budget = min(1000, max(500, max_iter * 3))
                        repair_node = f"{node_id}.repair-1"
                        _emit_node(
                            emit,
                            repair_node,
                            "running",
                            "Retry MLP convergence",
                            node_id,
                            "repair-attempt",
                            {
                                "action": "retry_with_capped_iteration_budget",
                                "from": max_iter,
                                "to": retry_budget,
                            },
                            1,
                        )
                        estimator[-1].set_params(max_iter=retry_budget)
                        estimator.fit(x_train, y[train_idx])
                        retry_probs = estimator.predict_proba(X[dev_idx])[:, 1]
                        retry_converged = int(estimator[-1].n_iter_) < retry_budget
                        retry_valid = (
                            retry_converged
                            and np.isfinite(retry_probs).all()
                            and np.all((retry_probs >= 0) & (retry_probs <= 1))
                        )
                        repairs.append(
                            {
                                "model_id": model_id,
                                "action": "retry_with_capped_iteration_budget",
                                "from": max_iter,
                                "to": retry_budget,
                                "validated": bool(retry_valid),
                                "converged": bool(retry_converged),
                                "finite_development_probabilities": bool(
                                    np.isfinite(retry_probs).all()
                                ),
                            }
                        )
                        if not retry_valid:
                            _emit_node(
                                emit,
                                repair_node,
                                "failed",
                                "Retry MLP convergence",
                                node_id,
                                "repair-attempt",
                                "Retry did not converge or produced invalid development probabilities; candidate discarded.",
                                1,
                            )
                            raise RuntimeError("bounded MLP repair failed validation")
                        _emit_node(
                            emit,
                            repair_node,
                            "succeeded",
                            "Retry MLP convergence",
                            node_id,
                            "repair-attempt",
                            "Retry converged and produced finite development probabilities.",
                            1,
                        )
                    fitted = estimator

                    def predict(values: np.ndarray) -> np.ndarray:
                        return fitted.predict_proba(np.asarray(values, dtype=float))[
                            :, 1
                        ]

                    estimator_for_artifact = fitted
            else:
                raise ValueError(f"unsupported model id: {model_id}")
            dev_probs = np.asarray(predict(X[dev_idx]), dtype=float)
            if dev_probs.shape != (len(dev_idx),) or not np.isfinite(dev_probs).all():
                raise ValueError("candidate returned invalid development probabilities")
            artifact = artifact_override or _artifact_for(
                model_id,
                estimator_for_artifact,
                feature_names,
                seed,
                len(train_idx),
                len(dev_idx),
                [int(v) for v in eval_idx],
                device,
            )
            artifact.setdefault("evaluation_row_ids", [int(v) for v in eval_idx])
            artifact.setdefault("training_rows", len(train_idx))
            artifact.setdefault("development_rows", len(dev_idx))
            artifact.setdefault("seed", seed)
            artifact.setdefault("required_feature", feature_names[0])
            artifact["degraded_candidate_stress"] = bool(
                config.get("degraded_candidate", False)
            )
            if config.get("degraded_candidate"):
                artifact["degradation_method"] = (
                    "training_feature_rows_permuted_with_labels_and_splits_unchanged"
                )
            # Human-readable real artifact bytes; model-specific exporters remain
            # self-describing and the logistic format is independently scoreable.
            file_by_id = {
                "frequency-baseline": "model-frequency.json",
                "logistic-challenger": "model-logistic.json",
            }
            filename = file_by_id.get(model_id, f"model-{model_id}.json")
            (output_dir / filename).write_bytes(_json_bytes(artifact))
            detail = {
                "model_id": model_id,
                "development_brier": _brier(y[dev_idx], dev_probs),
                "repair_count": len(repairs),
                "artifact": filename,
                "degraded_candidate_stress": bool(
                    config.get("degraded_candidate", False)
                ),
            }
            if (
                model_id == "neural-mlp"
                and config.get("neural_backend", "sklearn") == "sklearn"
            ):
                detail["actual_epochs"] = int(fitted[-1].n_iter_)
            _emit_node(
                emit,
                node_id,
                "succeeded",
                model_id.replace("-", " ").title(),
                "stage:train",
                "candidate-training",
                detail,
            )
            return {
                "id": model_id,
                "fitted": fitted,
                "predict": predict,
                "artifact": artifact,
                "artifact_filename": filename,
                "dev_probs": dev_probs,
                "repairs": repairs,
                "status": "succeeded",
            }
        except Exception as exc:
            failure = {
                "model_id": model_id,
                "action": "discard_failed_optional_candidate",
                "validated": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
            repairs.append(failure)
            _emit_node(
                emit,
                node_id,
                "failed",
                model_id.replace("-", " ").title(),
                "stage:train",
                "candidate-training",
                failure,
            )
            return {
                "id": model_id,
                "status": "failed",
                "error": failure["reason"],
                "repairs": repairs,
            }

    outcomes: dict[str, dict[str, Any]] = {}
    # The three-worker cap is a real resource bound, not stage animation.
    with ThreadPoolExecutor(
        max_workers=3, thread_name_prefix="orbitforge-model"
    ) as pool:
        futures = {pool.submit(run_one, model_id): model_id for model_id in model_ids}
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[outcome["id"]] = outcome

    successful = [
        outcomes[model_id]
        for model_id in model_ids
        if outcomes[model_id]["status"] == "succeeded"
    ]
    dev_losses = {
        outcome["id"]: _brier(y[dev_idx], outcome["dev_probs"])
        for outcome in successful
    }
    # Stable tie break follows MODEL_ORDER; evaluation values play no role here.
    winner_id = min(
        (outcome["id"] for outcome in successful),
        key=lambda model_id: (dev_losses[model_id], MODEL_ORDER.index(model_id)),
    )
    winner = outcomes[winner_id]
    final_models = []
    all_repairs = [
        repair
        for model_id in model_ids
        for repair in outcomes[model_id].get("repairs", [])
    ]
    internal: dict[str, Any] = {}
    graph_nodes = []
    graph_edges = []
    for model_id in model_ids:
        outcome = outcomes[model_id]
        node_id = f"node:train.{model_id}"
        graph_nodes.append(
            {
                "id": node_id,
                "label": model_id.replace("-", " ").title(),
                "status": outcome["status"],
                "detail": outcome.get(
                    "error",
                    "Candidate trained on training rows; selected on development rows.",
                ),
                "development_brier": dev_losses.get(model_id),
            }
        )
        graph_edges.append({"source": "stage:train", "target": node_id})
        if outcome["status"] != "succeeded":
            continue
        # Evaluation is opened only after development winner has already been fixed.
        probabilities = np.asarray(outcome["predict"](X[eval_idx]), dtype=float)
        if (
            probabilities.shape != (len(eval_idx),)
            or not np.isfinite(probabilities).all()
        ):
            raise ValueError(f"{model_id} produced invalid evaluation probabilities")
        final_models.append(
            {
                "id": model_id,
                "name": {
                    "frequency-baseline": "Training-set frequency baseline",
                    "logistic-challenger": "Standardized logistic challenger",
                    "random-forest": "Random forest",
                    "gradient-boosting": "Gradient boosting",
                    "neural-mlp": "Neural MLP",
                }[model_id],
                "brier": _brier(y[eval_idx], probabilities),
                "accuracy": float(accuracy_score(y[eval_idx], probabilities >= 0.5)),
                "development_brier": dev_losses[model_id],
                "n_evaluation": len(eval_idx),
                "artifact": outcome["artifact_filename"],
            }
        )
        internal[model_id] = {
            "estimator": outcome["fitted"],
            "predict": outcome["predict"],
            "artifact": outcome["artifact"],
            "development_brier": dev_losses[model_id],
            "evaluation_probabilities": probabilities,
        }
    neural = outcomes.get("neural-mlp", {})
    if device.get("backend") == "torch":
        device["gradient_epochs"] = (
            epochs
            if device.get("available") and neural.get("status") == "succeeded"
            else None
        )
    elif neural.get("status") == "succeeded":
        device["gradient_epochs"] = int(neural["fitted"][-1].n_iter_)
        device["detail"] = (
            f"sklearn MLP converged after {device['gradient_epochs']} optimizer epochs on CPU."
        )
    else:
        device["gradient_epochs"] = None
    return {
        "models": final_models,
        "winner_id": winner_id,
        "predict": winner["predict"],
        "predict_development": np.asarray(winner["dev_probs"], dtype=float),
        "models_internal": internal,
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
        "repairs": all_repairs,
        "device": device,
    }


def retrain_without_feature(
    X: np.ndarray,
    y: np.ndarray,
    splits: np.ndarray,
    feature_names: list[str],
    seed: int,
    output_dir: Path,
    emit: Callable[[str, str, str], None],
    feature: str,
    parent_node_id: str,
    max_iterations: int = 600,
) -> dict[str, Any]:
    """Fit a logistic repair with one optional feature unavailable.

    This bounded intervention uses training rows only; development rows measure
    it. The evaluation partition and labels are never read by this function.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    splits = np.asarray(splits)
    feature_names = list(feature_names)
    if (
        X.ndim != 2
        or len(X) != len(y)
        or len(y) != len(splits)
        or X.shape[1] != len(feature_names)
    ):
        raise ValueError("repair inputs must be aligned")
    if feature not in feature_names or feature == feature_names[0]:
        raise ValueError("only a named optional feature can be excluded by this repair")
    feature_index = feature_names.index(feature)
    train_idx = np.flatnonzero(splits == "train")
    dev_idx = np.flatnonzero(splits == "development")
    if len(train_idx) < 10 or len(dev_idx) < 8 or len(np.unique(y[train_idx])) < 2:
        raise ValueError(
            "insufficient training/development rows for a feature-exclusion repair"
        )
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", feature).strip("-").lower() or "feature"
    repair_id = f"repair-logistic-without-{slug}"
    train_node_id = f"node:train.{repair_id}"
    limit = max(50, min(int(max_iterations), 1000))

    def node_event(
        node_id: str, status: str, label: str, parent: str, kind: str, detail: str
    ) -> None:
        emit(
            node_id,
            status,
            json.dumps(
                {
                    "node_id": node_id,
                    "parent_id": parent,
                    "label": label,
                    "kind": kind,
                    "depth": 1,
                    "status": status,
                    "detail": detail,
                },
                sort_keys=True,
            ),
        )

    node_event(
        train_node_id,
        "running",
        f"Retrain without {feature}",
        parent_node_id,
        "repair-training",
        f"Mask optional feature '{feature}' in training rows; targets/splits remain fixed.",
    )
    try:
        x_train = X[train_idx].copy()
        x_train[:, feature_index] = np.nan
        imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(
            x_train
        )
        scaler = StandardScaler().fit(imputer.transform(x_train))
        classifier = LogisticRegression(random_state=int(seed), max_iter=limit)
        classifier.fit(scaler.transform(imputer.transform(x_train)), y[train_idx])
        if int(np.max(classifier.n_iter_)) >= limit:
            retry_limit = min(1000, max(500, limit * 2))
            retry_node = f"{train_node_id}.retry-1"
            node_event(
                retry_node,
                "running",
                "Retry logistic convergence",
                train_node_id,
                "repair-attempt",
                f"Increase capped iteration budget from {limit} to {retry_limit}.",
            )
            classifier = LogisticRegression(
                random_state=int(seed), max_iter=retry_limit
            )
            classifier.fit(scaler.transform(imputer.transform(x_train)), y[train_idx])
            dev_x = X[dev_idx].copy()
            dev_x[:, feature_index] = np.nan
            retry_probs = classifier.predict_proba(
                scaler.transform(imputer.transform(dev_x))
            )[:, 1]
            valid = (
                int(np.max(classifier.n_iter_)) < retry_limit
                and np.isfinite(retry_probs).all()
                and np.all((retry_probs >= 0) & (retry_probs <= 1))
            )
            if not valid:
                node_event(
                    retry_node,
                    "failed",
                    "Retry logistic convergence",
                    train_node_id,
                    "repair-attempt",
                    "Capped retry failed convergence or probability validation.",
                )
                raise RuntimeError(
                    "retrained repair candidate did not converge within its cap"
                )
            node_event(
                retry_node,
                "succeeded",
                "Retry logistic convergence",
                train_node_id,
                "repair-attempt",
                f"Validated convergence in {int(np.max(classifier.n_iter_))} iterations.",
            )

        def predict(values: np.ndarray) -> np.ndarray:
            values = np.asarray(values, dtype=float).copy()
            values[:, feature_index] = np.nan
            return classifier.predict_proba(
                scaler.transform(imputer.transform(values))
            )[:, 1]

        dev_probs = np.asarray(predict(X[dev_idx]), dtype=float)
        if dev_probs.shape != (len(dev_idx),) or not np.isfinite(dev_probs).all():
            raise ValueError(
                "repaired candidate returned invalid development probabilities"
            )
        dev_brier = _brier(y[dev_idx], dev_probs)
        artifact = _artifact_for(
            "logistic-challenger",
            (imputer, scaler, classifier),
            feature_names,
            int(seed),
            len(train_idx),
            len(dev_idx),
            [],
        )
        artifact.update(
            {
                "id": repair_id,
                "repair_excluded_feature": feature,
                "repair_parent": parent_node_id,
                "evaluation_row_ids": [],
            }
        )
        filename = f"model-{repair_id}.json"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / filename).write_bytes(_json_bytes(artifact))
        node_event(
            train_node_id,
            "succeeded",
            f"Retrain without {feature}",
            parent_node_id,
            "repair-training",
            json.dumps(
                {
                    "development_brier": dev_brier,
                    "training_rows": len(train_idx),
                    "feature_excluded": feature,
                    "artifact": filename,
                },
                sort_keys=True,
            ),
        )
        return {
            "id": repair_id,
            "name": f"Logistic challenger without {feature}",
            "predict": predict,
            "development_brier": dev_brier,
            "development_probabilities": dev_probs,
            "artifact": filename,
            "artifact_data": artifact,
            "training_rows": len(train_idx),
            "development_rows": len(dev_idx),
            "feature_excluded": feature,
            "status": "succeeded",
            "node_id": train_node_id,
        }
    except Exception as exc:
        node_event(
            train_node_id,
            "failed",
            f"Retrain without {feature}",
            parent_node_id,
            "repair-training",
            f"{type(exc).__name__}: {exc}",
        )
        return {
            "id": repair_id,
            "feature_excluded": feature,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "node_id": train_node_id,
        }
