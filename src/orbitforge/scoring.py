"""Framework-free inference for allowlisted, exported OrbitForge model JSON.

The scorer intentionally imports neither sklearn nor the training pipeline. It
interprets only numeric model arrays emitted by the model exporters; artifacts
are data, never Python objects or executable code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _sigmoid(value: float) -> float:
    # Stable for the full finite float domain.
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _features(
    model: dict[str, Any], features: dict[str, float | None]
) -> list[float] | None:
    names = model.get("feature_names", [])
    required = model.get("required_feature")
    if required:
        value = _number(features.get(required))
        if value is None:
            return None

    medians = model.get("imputer_statistics", [])
    values: list[float] = []
    for index, name in enumerate(names):
        value = _number(features.get(name))
        if value is None:
            if index >= len(medians) or _number(medians[index]) is None:
                raise ValueError(f"No finite imputation value for feature {name!r}")
            value = float(medians[index])
        values.append(value)
    return values


def _scaled(values: list[float], model: dict[str, Any]) -> list[float]:
    means = model.get("scaler_mean", [])
    scales = model.get("scaler_scale", [])
    if not means and not scales:
        return values
    if len(means) != len(values) or len(scales) != len(values):
        raise ValueError("Scaler dimensions do not match feature_names")
    result = []
    for value, mean, scale in zip(values, means, scales, strict=True):
        scale = float(scale)
        result.append((value - float(mean)) / (scale if scale else 1.0))
    return result


def _tree_value(tree: dict[str, Any], row: list[float], leaf_key: str) -> float:
    features = tree["feature"]
    thresholds = tree["threshold"]
    left = tree["left"]
    right = tree["right"]
    node = 0
    # A traversal bound prevents malformed/cyclic arrays from hanging inference.
    for _ in range(len(features) + 1):
        feature = int(features[node])
        if feature < 0:
            return float(tree[leaf_key][node])
        if feature >= len(row):
            raise ValueError("Tree references a feature outside feature_names")
        node = int(
            left[node] if row[feature] <= float(thresholds[node]) else right[node]
        )
        if node < 0 or node >= len(features):
            raise ValueError("Tree child index is outside the exported node arrays")
    raise ValueError("Tree traversal exceeded the exported node count")


def _activation(values: list[float], name: str) -> list[float]:
    if name in ("identity", "linear"):
        return values
    if name == "relu":
        return [max(value, 0.0) for value in values]
    if name == "tanh":
        return [math.tanh(value) for value in values]
    if name in ("logistic", "sigmoid"):
        return [_sigmoid(value) for value in values]
    if name == "softmax":
        peak = max(values)
        exponentials = [math.exp(value - peak) for value in values]
        total = sum(exponentials)
        return [value / total for value in exponentials]
    raise ValueError(f"Unsupported exported MLP activation: {name}")


def _sklearn_mlp(values: list[float], model: dict[str, Any]) -> float:
    current = _scaled(values, model)
    weights = model["weights"]
    biases = model["biases"]
    if not weights or len(weights) != len(biases):
        raise ValueError("MLP weights and biases are missing or misaligned")
    hidden_activation = model.get("hidden_activation", "relu")
    output_activation = model.get("output_activation", "logistic")
    for layer_index, (layer, bias) in enumerate(zip(weights, biases, strict=True)):
        if len(layer) != len(current) or any(len(row) != len(bias) for row in layer):
            raise ValueError("MLP weight dimensions do not match adjacent layers")
        linear = [
            sum(
                current[row_index] * float(layer[row_index][col])
                for row_index in range(len(current))
            )
            + float(bias[col])
            for col in range(len(bias))
        ]
        activation = (
            output_activation if layer_index == len(weights) - 1 else hidden_activation
        )
        current = _activation(linear, activation)
    if len(current) == 1:
        return current[0]
    if len(current) == 2:
        return current[1]
    raise ValueError("Binary MLP output must have one or two units")


def _torch_mlp(values: list[float], model: dict[str, Any]) -> float:
    current = _scaled(values, model)
    state = model["state_dict"]
    weight_names = [key for key in state if key.endswith(".weight")]

    def layer_number(key: str) -> int:
        try:
            return int(key.split(".", 1)[0])
        except ValueError as exc:
            raise ValueError(
                "Torch MLP layer keys must start with numeric module indexes"
            ) from exc

    weight_names.sort(key=layer_number)
    if not weight_names:
        raise ValueError("Torch MLP state_dict does not contain linear weights")
    for layer_index, weight_name in enumerate(weight_names):
        prefix = weight_name.removesuffix("weight")
        bias_name = f"{prefix}bias"
        if bias_name not in state:
            raise ValueError(f"Torch MLP is missing {bias_name}")
        matrix = state[weight_name]  # torch Linear stores [out_features, in_features]
        bias = state[bias_name]
        if len(matrix) != len(bias) or any(len(row) != len(current) for row in matrix):
            raise ValueError("Torch MLP weight dimensions do not match adjacent layers")
        linear = [
            sum(float(weight) * current[i] for i, weight in enumerate(row))
            + float(bias[j])
            for j, row in enumerate(matrix)
        ]
        current = _activation(
            linear, "logistic" if layer_index == len(weight_names) - 1 else "relu"
        )
    if len(current) != 1:
        raise ValueError("Binary torch MLP output must have one unit")
    return current[0]


def score(model: dict, features: dict[str, float | None]) -> float | None:
    """Return the exported model's probability, or unknown for unavailable input.

    Features absent from the model's required-feature gate use the training
    median where available, matching the training pipeline. A missing or
    invalid ``required_feature`` yields ``None`` for every model kind that
    declares one.
    """
    kind = model.get("kind")
    if kind == "constant_probability":
        required = model.get("required_feature")
        if required and _number(features.get(required)) is None:
            return None
        return float(model["probability"])
    values = _features(model, features)
    if values is None:
        return None
    if kind == "standardized_logistic_regression":
        values = _scaled(values, model)
        total = float(model["intercept"]) + sum(
            value * float(coefficient)
            for value, coefficient in zip(values, model["coefficients"], strict=True)
        )
        return _sigmoid(total)
    if kind == "random_forest":
        trees = model["trees"]
        if not trees:
            raise ValueError("Random forest artifact contains no trees")
        probabilities = [
            _tree_value(tree, values, "positive_probability") for tree in trees
        ]
        return sum(probabilities) / len(probabilities)
    if kind == "gradient_boosting":
        raw_score = float(model["initial_log_odds"])
        rate = float(model["learning_rate"])
        raw_score += rate * sum(
            _tree_value(tree, values, "leaf_value") for tree in model["trees"]
        )
        return _sigmoid(raw_score)
    if kind == "sklearn_mlp":
        return _sklearn_mlp(values, model)
    if kind == "torch_mlp":
        return _torch_mlp(values, model)
    raise ValueError(f"Unsupported exported model kind: {kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score exported OrbitForge model JSON")
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "features", type=Path, help="JSON object of feature names to values"
    )
    args = parser.parse_args()
    probability = score(
        json.loads(args.model.read_text()), json.loads(args.features.read_text())
    )
    print(
        json.dumps(
            {
                "probability": probability,
                "status": "unknown" if probability is None else "available",
            }
        )
    )


if __name__ == "__main__":
    main()
