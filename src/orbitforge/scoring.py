"""Framework-free scorer for a downstream app consuming exported model JSON.

This module intentionally imports neither sklearn nor the training pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def score(model: dict, features: dict[str, float | None]) -> float | None:
    """Return probability or unknown when a required input is unavailable."""
    if model["kind"] == "constant_probability":
        return float(model["probability"])
    if model["kind"] != "standardized_logistic_regression":
        raise ValueError("Unsupported exported model kind")
    required = features.get(model["required_feature"])
    if required is None or not math.isfinite(float(required)):
        return None
    total = float(model["intercept"])
    for i, name in enumerate(model["feature_names"]):
        value = features.get(name)
        if value is None or not math.isfinite(float(value)):
            value = model["imputer_statistics"][i]
        standard = (float(value) - model["scaler_mean"][i]) / model["scaler_scale"][i]
        total += standard * model["coefficients"][i]
    # Numerically stable sigmoid for arbitrary user-supplied numeric inputs.
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    exp = math.exp(total)
    return exp / (1.0 + exp)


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
