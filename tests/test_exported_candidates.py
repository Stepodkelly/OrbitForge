"""Parity tests for portable JSON-only candidate inference."""

import copy
import json

import numpy as np
import pytest

from orbitforge.scoring import score
from orbitforge.workbench import train_candidates


def _fixture(seed=29, n=150):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.15 * X[:, 2] > 0).astype(int)
    X[7, 2] = np.nan
    splits = np.full(n, "train", dtype=object)
    splits[90:120] = "development"
    splits[120:] = "evaluation"
    return X, y, splits


def _input(feature_names, row):
    return {
        name: None if not np.isfinite(value) else float(value)
        for name, value in zip(feature_names, row, strict=True)
    }


def test_all_standard_candidate_artifacts_match_training_predictions(tmp_path):
    X, y, splits = _fixture()
    names = ["required_signal", "context", "texture"]
    outcome = train_candidates(
        X,
        y,
        splits,
        names,
        seed=29,
        output_dir=tmp_path,
        emit=lambda *_: None,
        config={"max_iterations": 180, "neural_epochs": 18},
    )
    eval_rows = np.flatnonzero(splits == "evaluation")
    artifact_names = {
        "frequency-baseline": "model-frequency.json",
        "logistic-challenger": "model-logistic.json",
        "random-forest": "model-random-forest.json",
        "gradient-boosting": "model-gradient-boosting.json",
        "neural-mlp": "model-neural-mlp.json",
    }

    assert set(artifact_names).issubset(outcome["models_internal"])
    for model_id, filename in artifact_names.items():
        artifact = json.loads((tmp_path / filename).read_text())
        actual = outcome["models_internal"][model_id]["evaluation_probabilities"]
        assert len(actual) == len(eval_rows)
        for row_index, expected in zip(eval_rows, actual, strict=True):
            assert score(artifact, _input(names, X[row_index])) == pytest.approx(
                float(expected), abs=2e-6
            ), model_id


def test_missing_required_feature_is_unknown_for_every_candidate_kind(tmp_path):
    X, y, splits = _fixture(seed=30)
    names = ["required_signal", "context", "texture"]
    outcome = train_candidates(
        X,
        y,
        splits,
        names,
        seed=30,
        output_dir=tmp_path,
        emit=lambda *_: None,
        config={"max_iterations": 150, "neural_epochs": 12},
    )
    row = _input(names, X[np.flatnonzero(splits == "evaluation")[0]])
    for model in outcome["models_internal"].values():
        artifact = copy.deepcopy(model["artifact"])
        artifact["required_feature"] = "required_signal"
        missing = dict(row, required_signal=None)
        assert score(artifact, missing) is None
        assert score(artifact, dict(row, required_signal=float("nan"))) is None


def test_torch_mlp_artifact_matches_its_trained_predictor_when_available(tmp_path):
    pytest.importorskip("torch")
    X, y, splits = _fixture(seed=31)
    names = ["required_signal", "context", "texture"]
    outcome = train_candidates(
        X,
        y,
        splits,
        names,
        seed=31,
        output_dir=tmp_path,
        emit=lambda *_: None,
        config={
            "model_ids": ["frequency-baseline", "neural-mlp"],
            "neural_backend": "torch",
            "device": "cpu",
            "neural_epochs": 12,
        },
    )
    artifact = json.loads((tmp_path / "model-neural-mlp.json").read_text())
    internal = outcome["models_internal"]["neural-mlp"]
    eval_rows = np.flatnonzero(splits == "evaluation")
    for row_index, expected in zip(
        eval_rows, internal["evaluation_probabilities"], strict=True
    ):
        assert score(artifact, _input(names, X[row_index])) == pytest.approx(
            float(expected), abs=2e-5
        )
