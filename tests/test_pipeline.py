import csv
import json
import pytest

from orbitforge.pipeline import run_pipeline


def execute(tmp_path, **overrides):
    spec = {
        "recipe_id": "surface-water",
        "seed": 31,
        "sample_count": 240,
        "issue_time": "2026-01-20T00:00:00Z",
        "stress": "none",
    }
    spec.update(overrides)
    events = []
    result = run_pipeline(spec, tmp_path, lambda *event: events.append(event))
    return result, events


def test_pipeline_emits_seven_stages_and_comparable_measured_metrics(tmp_path):
    result, events = execute(tmp_path)
    assert list(
        dict.fromkeys(event[0] for event in events if event[1] == "running")
    ) == ["spec", "ingest", "align", "dataset", "train", "verify", "release"]
    assert len({model["n_evaluation"] for model in result["models"]}) == 1
    assert result["models"][0]["n_evaluation"] > 0
    assert result["dataset"]["source_kind"] == "synthetic_fixture"
    assert result["release"]["decision"] == "insufficient_evidence"
    assert {card["lead"] for card in result["test_cards"]} == {
        "spatial",
        "temporal",
        "robustness",
    }
    assert all(
        (tmp_path / name).exists()
        for name in (
            "dataset.csv",
            "split.json",
            "timeline.csv",
            "timeline.json",
            "model-logistic.json",
            "manifest.json",
        )
    )


def test_group_split_is_reproducible_disjoint_and_manifest_hashes_bytes(tmp_path):
    first, _ = execute(tmp_path / "one")
    second, _ = execute(tmp_path / "two")
    assert first["dataset"]["sha256"] == second["dataset"]["sha256"]
    split = json.loads((tmp_path / "one" / "split.json").read_text())
    groups = split["groups"]
    assert not (set(groups["train"]) & set(groups["development"]))
    assert not (set(groups["train"]) & set(groups["evaluation"]))
    manifest = json.loads((tmp_path / "one" / "manifest.json").read_text())
    import hashlib

    for artifact in manifest["artifacts"]:
        actual = hashlib.sha256(
            (tmp_path / "one" / artifact["filename"]).read_bytes()
        ).hexdigest()
        assert actual == artifact["sha256"]


def test_temporal_card_measures_real_exclusions_before_dataset_freeze(tmp_path):
    result, _ = execute(tmp_path)
    timeline = json.loads((tmp_path / "timeline.json").read_text())
    excluded = [row for row in timeline if row["excluded"]]
    temporal = next(card for card in result["test_cards"] if card["lead"] == "temporal")
    assert excluded
    assert temporal["value"] == len(excluded)
    assert temporal["status"] == "pass"
    assert result["dataset"]["row_count"] == len(timeline) - len(excluded)


def test_sensor_dropout_retains_targets_and_records_missing_optional_feature(tmp_path):
    result, _ = execute(tmp_path, stress="sensor_dropout")
    rows = list(csv.DictReader((tmp_path / "dataset.csv").open()))
    missing = [row for row in rows if row["radar_return"] == ""]
    assert missing
    assert len(rows) == result["dataset"]["row_count"]
    assert all(row["target"] in {"0", "1"} for row in missing)
    dropout = next(
        card
        for card in result["test_cards"]
        if card["id"] == "optional-feature-dropout"
    )
    assert dropout["sample_count"] == result["models"][0]["n_evaluation"]


def test_degraded_candidate_fails_measured_gate_and_synthetic_never_promotes(tmp_path):
    result, _ = execute(tmp_path, stress="degraded_candidate")
    gate = result["release"]["gates"][0]
    assert gate["status"] == "fail"
    assert result["models"][0]["brier"] == pytest.approx(
        result["models"][1]["brier"], abs=1e-12
    )
    assert result["release"]["decision"] == "insufficient_evidence"


def test_custom_csv_missing_required_feature_is_unknown_and_temporal_is_inconclusive(
    tmp_path,
):
    csv_path = tmp_path / "input.csv"
    csv_path.write_text(
        "signal,context,target\n"
        + "".join(f"{'' if i == 4 else i % 7},{i % 3},{i % 2}\n" for i in range(120))
    )
    result = run_pipeline(
        {
            "recipe_id": "custom-csv",
            "seed": 4,
            "stress": "none",
            "target_column": "target",
            "feature_columns": ["signal", "context"],
            "_csv_path": str(csv_path),
        },
        tmp_path / "out",
        lambda *_: None,
    )
    unknown = [cell for cell in result["cells"] if cell["status"] == "unknown"]
    assert unknown and unknown[0]["prediction"] is None
    temporal = next(card for card in result["test_cards"] if card["lead"] == "temporal")
    assert temporal["status"] == "inconclusive"


def test_later_issue_time_selects_same_frozen_observations_and_groups(tmp_path):
    execute(tmp_path / "early", issue_time="2026-01-20T00:00:00Z")
    execute(tmp_path / "later", issue_time="2026-02-15T00:00:00Z")
    early_times = json.loads((tmp_path / "early/timeline.json").read_text())
    later_times = json.loads((tmp_path / "later/timeline.json").read_text())
    assert [(r["observed_at"], r["available_at"]) for r in early_times] == [
        (r["observed_at"], r["available_at"]) for r in later_times
    ]
    assert any(
        r["observed_at"] <= "2026-01-20T00:00:00Z" < r["available_at"]
        for r in early_times
    )
    early_rows = {
        r["row_id"]: r for r in csv.DictReader((tmp_path / "early/dataset.csv").open())
    }
    later_rows = {
        r["row_id"]: r for r in csv.DictReader((tmp_path / "later/dataset.csv").open())
    }
    assert set(early_rows) < set(later_rows)
    for row_id, row in early_rows.items():
        assert row == later_rows[row_id]


def test_release_identity_covers_model_not_only_dataset(tmp_path):
    normal, _ = execute(tmp_path / "normal")
    repeat, _ = execute(tmp_path / "repeat")
    degraded, _ = execute(tmp_path / "degraded", stress="degraded_candidate")
    assert normal["dataset"]["id"] == degraded["dataset"]["id"]
    assert normal["release"]["id"] != degraded["release"]["id"]
    assert normal["release"]["id"] == repeat["release"]["id"]
    artifact_names = {a["filename"] for a in normal["artifacts"]}
    assert {"mission.json", "release.json", "test-cards.json"} <= artifact_names


def test_all_missing_optional_feature_exports_finite_model(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        "signal,optional,target\n" + "".join(f"{i % 9},,{i % 2}\n" for i in range(120))
    )
    result = run_pipeline(
        {
            "recipe_id": "custom-csv",
            "seed": 4,
            "_csv_path": str(source),
            "target_column": "target",
            "feature_columns": ["signal", "optional"],
        },
        tmp_path / "out",
        lambda *_: None,
    )
    model = json.loads((tmp_path / "out/model-logistic.json").read_text())
    assert len(model["coefficients"]) == 2
    assert model["imputer_statistics"][1] == 0
    assert result["models"][1]["brier"] is not None
