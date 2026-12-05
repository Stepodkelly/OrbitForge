import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock

import numpy as np

from orbitforge.blindspots import investigate
from orbitforge.workbench import train_candidates


def fixture(seed=13, n=360):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    probability = 1 / (1 + np.exp(-(1.8 * x[:, 1] - 0.6 * x[:, 2])))
    y = (rng.random(n) < probability).astype(int)
    groups = np.arange(n) // 12
    group_order = np.random.default_rng(seed).permutation(np.unique(groups))
    n_groups = len(group_order)
    split_by_group = {
        g: "train"
        if i < int(n_groups * 0.6)
        else "development"
        if i < int(n_groups * 0.8)
        else "evaluation"
        for i, g in enumerate(group_order)
    }
    splits = np.array([split_by_group[g] for g in groups])
    return x, y, splits, groups


def independent_logistic_score(model, features):
    """Small stdlib-shaped reference implementation for exported JSON."""
    import math

    if features.get(model["required_feature"]) is None:
        return None
    total = model["intercept"]
    for i, name in enumerate(model["feature_names"]):
        value = features.get(name)
        if value is None:
            value = model["imputer_statistics"][i]
        total += ((value - model["scaler_mean"][i]) / model["scaler_scale"][i]) * model[
            "coefficients"
        ][i]
    return 1 / (1 + math.exp(-total))


def test_candidates_train_in_parallel_choose_on_development_and_score_shared_eval(
    tmp_path,
):
    x, y, splits, _ = fixture()
    events = []
    candidate_barrier = Barrier(3)
    candidate_lock = Lock()
    first_candidates = set()
    barrier_released = [False]
    candidate_ids = {
        "node:train.frequency-baseline",
        "node:train.logistic-challenger",
        "node:train.random-forest",
        "node:train.gradient-boosting",
        "node:train.neural-mlp",
    }

    def emit(*event):
        events.append(event)
        should_wait = False
        with candidate_lock:
            if (
                event[1] == "running"
                and event[0] in candidate_ids
                and not barrier_released[0]
            ):
                first_candidates.add(event[0])
                should_wait = True
                if len(first_candidates) >= 3:
                    barrier_released[0] = True
        if should_wait:
            candidate_barrier.wait(timeout=8)

    result = train_candidates(
        x,
        y,
        splits,
        ["required", "signal", "context"],
        13,
        tmp_path,
        emit,
        {"max_iterations": 180, "neural_epochs": 25},
    )
    assert result["winner_id"] in result["models_internal"]
    assert len(result["predict_development"]) == sum(splits == "development")
    assert len(result["models"]) >= 4
    assert len({model["n_evaluation"] for model in result["models"]}) == 1
    assert all("development_brier" in model for model in result["models"])
    assert (
        result["winner_id"]
        == min(
            result["models"],
            key=lambda model: (
                model["development_brier"],
                [
                    "frequency-baseline",
                    "logistic-challenger",
                    "random-forest",
                    "gradient-boosting",
                    "neural-mlp",
                ].index(model["id"]),
            ),
        )["id"]
    )
    assert {event[0] for event in events if event[1] == "running"} >= {
        "node:train.frequency-baseline",
        "node:train.logistic-challenger",
        "node:train.random-forest",
        "node:train.gradient-boosting",
        "node:train.neural-mlp",
    }
    assert all((tmp_path / model["artifact"]).is_file() for model in result["models"])


def test_evaluation_labels_do_not_affect_development_winner(tmp_path):
    x, y, splits, _ = fixture(seed=21)
    first = train_candidates(
        x,
        y,
        splits,
        ["required", "signal", "context"],
        21,
        tmp_path / "one",
        lambda *_: None,
        {"model_ids": ["frequency-baseline", "logistic-challenger", "random-forest"]},
    )
    changed_y = y.copy()
    changed_y[splits == "evaluation"] = 1 - changed_y[splits == "evaluation"]
    second = train_candidates(
        x,
        changed_y,
        splits,
        ["required", "signal", "context"],
        21,
        tmp_path / "two",
        lambda *_: None,
        {"model_ids": ["frequency-baseline", "logistic-challenger", "random-forest"]},
    )
    assert first["winner_id"] == second["winner_id"]
    assert (
        first["models_internal"][first["winner_id"]]["development_brier"]
        == second["models_internal"][second["winner_id"]]["development_brier"]
    )


def test_json_artifacts_support_independent_logistic_score_and_portable_model_weights(
    tmp_path,
):
    x, y, splits, _ = fixture(seed=9)
    x[5, 2] = np.nan
    result = train_candidates(
        x,
        y,
        splits,
        ["required", "signal", "context"],
        9,
        tmp_path,
        lambda *_: None,
        {
            "model_ids": [
                "frequency-baseline",
                "logistic-challenger",
                "random-forest",
                "gradient-boosting",
                "neural-mlp",
            ],
            "max_iterations": 1000,
        },
    )
    logistic = json.loads((tmp_path / "model-logistic.json").read_text())
    row = x[np.flatnonzero(splits == "evaluation")[0]]
    features = {
        name: (None if np.isnan(value) else float(value))
        for name, value in zip(["required", "signal", "context"], row)
    }
    direct = independent_logistic_score(logistic, features)
    workbench = result["models_internal"]["logistic-challenger"]["predict"](
        row.reshape(1, -1)
    )[0]
    assert abs(direct - workbench) < 1e-12
    rf = json.loads((tmp_path / "model-random-forest.json").read_text())
    gb = json.loads((tmp_path / "model-gradient-boosting.json").read_text())
    assert rf["kind"] == "random_forest" and rf["trees"]
    assert gb["kind"] == "gradient_boosting" and gb["trees"]
    if "neural-mlp" in result["models_internal"]:
        mlp = json.loads((tmp_path / "model-neural-mlp.json").read_text())
        assert mlp["kind"] == "sklearn_mlp" and mlp["weights"] and mlp["biases"]
    assert (
        result["models_internal"]["logistic-challenger"]["artifact"][
            "evaluation_row_ids"
        ]
        == np.flatnonzero(splits == "evaluation").tolist()
    )


def test_device_request_is_honest_and_degraded_stress_is_recorded(tmp_path):
    x, y, splits, _ = fixture(seed=4)
    result = train_candidates(
        x,
        y,
        splits,
        ["required", "signal", "context"],
        4,
        tmp_path,
        lambda *_: None,
        {
            "model_ids": ["frequency-baseline", "logistic-challenger"],
            "degraded_candidate": True,
            "neural_backend": "torch",
            "device": "mps",
        },
    )
    artifact = json.loads((tmp_path / "model-logistic.json").read_text())
    assert artifact["degraded_candidate_stress"] is True
    assert result["device"]["backend"] == "torch"
    if not result["device"]["available"]:
        assert result["device"]["actual_device"] is None


def test_blindspots_are_parallel_development_checks_with_measured_adaptive_children():
    rng = np.random.default_rng(5)
    n = 240
    x = rng.normal(size=(n, 3))
    groups = np.repeat(np.arange(16), 15)
    y = (x[:, 1] > 0).astype(int)
    # One measured group anomaly activates a spatial child diagnostic.
    y[groups == 7] = 1 - y[groups == 7]

    def predict(values):
        signal = np.nan_to_num(values[:, 1], nan=0.0)
        return 1 / (1 + np.exp(-4 * signal))

    events = []
    provider_calls = []
    provider_barrier = Barrier(3)

    def proposals(lead, summary):
        provider_calls.append((lead, tuple(summary["feature_names"])))
        provider_barrier.wait(timeout=8)
        if lead == "robustness":
            return [
                {
                    "feature": "context",
                    "operation": "low_tail",
                    "reason": "inspect weak-signal tail",
                },
                {
                    "feature": "missing-secret",
                    "operation": "dropout",
                    "reason": "invalid",
                },
            ]
        return []

    result = investigate(
        x,
        y,
        predict,
        groups,
        ["required", "signal", "context"],
        5,
        lambda *event: events.append(event),
        budget=12,
        proposal_provider=proposals,
    )
    temporal = next(card for card in result["test_cards"] if card["lead"] == "temporal")
    assert temporal["status"] == "inconclusive" and temporal["value"] is None
    assert any(node["depth"] == 1 for node in result["nodes"])
    assert any(item["type"] == "proposal_rejected" for item in result["findings"])
    assert len(result["test_cards"]) <= 12
    assert len(provider_calls) == 3 and all(
        names == ("required", "signal", "context") for _, names in provider_calls
    )
    assert {event[0] for event in events if event[1] == "running"} >= {
        "node:verify.spatial",
        "node:verify.temporal",
        "node:verify.robustness",
    }
    assert any(
        card["lead"] == "spatial" and card["status"] == "fail"
        for card in result["test_cards"]
    )


def test_valid_provider_proposal_is_recorded_when_budget_schedules_it():
    rng = np.random.default_rng(400)
    x = rng.normal(size=(120, 2))
    y = (x[:, 0] > 0).astype(int)
    groups = np.repeat(np.arange(12), 10)

    def predict(values):
        return 1 / (1 + np.exp(-3 * np.nan_to_num(values[:, 0])))

    result = investigate(
        x,
        y,
        predict,
        groups,
        ["required", "optional"],
        400,
        lambda *_: None,
        budget=4,
        proposal_provider=lambda lead, summary: (
            [{"feature": "optional", "operation": "low_tail", "reason": "bounded test"}]
            if lead == "temporal"
            else []
        ),
    )
    accepted = [
        item for item in result["findings"] if item["type"] == "proposal_accepted"
    ]
    assert accepted and accepted[0]["feature"] == "optional"
    assert any(node["id"] == accepted[0]["node_id"] for node in result["nodes"])


def test_adaptive_blindspot_tree_refines_parent_slice_and_stops_at_budget():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(240, 3))
    x[:, 0] = x[:, 1]
    groups = np.repeat(np.arange(4), 60)
    y = (x[:, 1] > 0).astype(int)
    y[groups == 0] = 1 - y[groups == 0]

    def predict(values):
        return 1 / (1 + np.exp(-4 * values[:, 1]))

    result = investigate(
        x,
        y,
        predict,
        groups,
        ["required", "signal", "context"],
        77,
        lambda *_: None,
        budget=6,
    )
    root_spatial = next(
        card for card in result["test_cards"] if card["id"] == "spatial-group-slice"
    )
    assert root_spatial["status"] == "fail"
    depth_two = [node for node in result["nodes"] if node.get("depth") == 2]
    assert depth_two
    node_by_id = {node["id"]: node for node in result["nodes"]}
    assert all(node["parent"] in node_by_id for node in depth_two)
    assert all(node_by_id[node["parent"]]["depth"] == 1 for node in depth_two)
    assert all(
        {"source": node["parent"], "target": node["id"]} in result["edges"]
        for node in depth_two
    )
    budget_finding = next(
        item for item in result["findings"] if item["type"] == "budget_exhausted"
    )
    assert (
        budget_finding["checks_completed"] == 6 and budget_finding["checks_waiting"] > 0
    )

    # Independently recompute every measured depth-two slice from its constrained
    # group-0 parent mask; the card value must be a real Brier on that subset.
    brier = __import__(
        "sklearn.metrics", fromlist=["brier_score_loss"]
    ).brier_score_loss
    group_idx = np.flatnonzero(groups == 0)
    first_cut = np.quantile(x[group_idx, 0], 0.5)
    possible_values = []
    for first_mask in (x[group_idx, 0] <= first_cut, x[group_idx, 0] >= first_cut):
        parent = group_idx[first_mask]
        second_cut = np.quantile(x[parent, 1], 0.5)
        for second_mask in (x[parent, 1] <= second_cut, x[parent, 1] >= second_cut):
            child = parent[second_mask]
            if len(child) >= 8:
                possible_values.append(float(brier(y[child], predict(x[child]))))
    depth_two_cards = [card for card in result["test_cards"] if "-d2-" in card["id"]]
    assert depth_two_cards and any(
        abs(card["value"] - expected) < 1e-12
        for card in depth_two_cards
        for expected in possible_values
    )
    assert all(
        card["value"] is None or np.isfinite(card["value"])
        for card in result["test_cards"]
    )


def test_dropout_failure_branches_into_group_and_parent_constrained_tail_checks():
    rng = np.random.default_rng(901)
    x = rng.normal(size=(240, 3))
    x[:, 0] = x[:, 1]
    y = (x[:, 1] > 0).astype(int)
    groups = np.repeat(np.arange(4), 60)

    def predict(values):
        return 1 / (1 + np.exp(-5 * np.nan_to_num(values[:, 1])))

    result = investigate(
        x,
        y,
        predict,
        groups,
        ["required", "sensor", "context"],
        901,
        lambda *_: None,
        budget=12,
    )
    root = next(
        card
        for card in result["test_cards"]
        if card["lead"] == "robustness" and card["id"] == "robustness-optional-dropout"
    )
    assert root["status"] == "fail"
    group_nodes = [
        node
        for node in result["nodes"]
        if node.get("depth") == 1 and ".dropout_group." in node["id"]
    ]
    tail_nodes = [
        node
        for node in result["nodes"]
        if node.get("depth") == 2
        and ".low_tail." in node["id"]
        or node.get("depth") == 2
        and ".high_tail." in node["id"]
    ]
    assert group_nodes and tail_nodes
    assert len({node["id"] for node in group_nodes}) == len(group_nodes)
    assert len({card["id"] for card in result["test_cards"]}) == len(
        result["test_cards"]
    )
    assert all(
        node["parent"] in {group["id"] for group in group_nodes} for node in tail_nodes
    )
    child_cards = [
        card
        for card in result["test_cards"]
        if card["metric"] == "slice_brier_delta_after_dropout"
    ]
    assert child_cards
    measured = child_cards[0]

    failed_replays = [
        card["replay_spec"]
        for card in result["test_cards"]
        if card["status"] == "fail" and card.get("replay_spec")
    ]
    assert failed_replays
    retested = investigate(
        x,
        y,
        predict,
        groups,
        ["required", "sensor", "context"],
        901,
        lambda *_: None,
        budget=12,
        node_prefix="retest.1",
        root_parent_id="node:train.repair-logistic-without-sensor",
        focus_dropout_feature="sensor",
        robustness_threshold=0.0,
        replay_checks=failed_replays,
    )
    replay_cards = [card for card in retested["test_cards"] if card.get("replay_of")]
    assert {card["replay_of"] for card in replay_cards} == {
        item["source_card_id"] for item in failed_replays
    }
    assert all(
        card["sample_count"]
        == len(
            next(
                item["row_indices"]
                for item in failed_replays
                if item["source_card_id"] == card["replay_of"]
            )
        )
        for card in replay_cards
    )
    assert measured["sample_count"] >= 8
    assert np.isfinite(measured["value"])


def test_lead_terminal_events_emit_before_another_lead_finishes():
    rng = np.random.default_rng(902)
    x = rng.normal(size=(120, 2))
    y = (x[:, 0] > 0).astype(int)
    groups = np.arange(120) // 10
    robustness_blocked = Event()
    release_robustness = Event()
    temporal_finished = Event()
    events = []

    def predict(values):
        if np.isnan(values[:, 1]).any():
            robustness_blocked.set()
            if not release_robustness.wait(timeout=5):
                raise RuntimeError("test did not release blocked robustness lead")
        return 1 / (1 + np.exp(-3 * np.nan_to_num(values[:, 0])))

    def emit(*event):
        events.append(event)
        if event[0] == "node:verify.temporal" and event[1] in {
            "failed",
            "skipped",
            "succeeded",
        }:
            temporal_finished.set()

    with ThreadPoolExecutor(max_workers=1) as outer:
        future = outer.submit(
            investigate,
            x,
            y,
            predict,
            groups,
            ["required", "optional"],
            902,
            emit,
            3,
            None,
        )
        try:
            assert robustness_blocked.wait(timeout=2)
            # This must arrive while the robustness lead is still blocked and
            # before investigate can join all three lead futures.
            assert temporal_finished.wait(timeout=2)
            assert not any(
                event[0] == "node:verify.robustness"
                and event[1] in {"failed", "skipped", "succeeded"}
                for event in events
            )
        finally:
            release_robustness.set()
        result = future.result(timeout=8)
    assert any(node["id"] == "node:verify.temporal" for node in result["nodes"])
