import json

import pytest

from orbitforge.pipeline import run_pipeline
from orbitforge.scoring import score


def test_exported_model_can_be_scored_without_training_framework(tmp_path):
    result = run_pipeline(
        {
            "name": "Export test",
            "recipe_id": "surface-water",
            "seed": 42,
            "sample_count": 360,
            "issue_time": "2026-12-05T00:00:00Z",
            "stress": "sensor_dropout",
        },
        tmp_path,
        lambda *_: None,
    )
    model = json.loads((tmp_path / "model-logistic.json").read_text())
    compared = 0
    for cell in result["cells"]:
        if cell["prediction"] is not None:
            assert score(model, cell["features"]) == pytest.approx(
                cell["prediction"], abs=1e-12
            )
            compared += 1
    assert compared >= 5
    inputs = dict(result["cells"][0]["features"])
    inputs[model["required_feature"]] = None
    assert score(model, inputs) is None
