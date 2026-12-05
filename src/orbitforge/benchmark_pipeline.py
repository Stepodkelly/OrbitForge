"""Real radar benchmark orchestration; operational promotion is a separate gate."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix

from .pipeline import STAGES, _json_bytes, _sha, _safe_float


def run_benchmark_pipeline(spec, output_dir, emit):
    from .benchmark import prepare_flood_benchmark
    from .geodata import export_prediction_rasters
    from .workbench import train_candidates, retrain_without_feature, MODEL_ORDER
    from .blindspots import investigate
    from .agents import (
        configuration,
        investigation_provider,
        synthesize,
        design_training,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    complete, active = set(), "spec"
    nodes, edges = {}, []

    def event(stage, status, detail):
        if stage.startswith("node:"):
            identity = stage
            metadata = {}
            try:
                parsed = json.loads(detail) if isinstance(detail, str) else detail
                metadata = parsed if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, TypeError):
                metadata = {}
            parent = metadata.get("parent_id")
            parents = list(
                dict.fromkeys(
                    ([parent] if parent else [])
                    + list(metadata.get("parent_ids") or [])
                )
            )
            for source in parents:
                if not any(
                    edge["source"] == source and edge["target"] == identity
                    for edge in edges
                ):
                    edges.append({"source": source, "target": identity})
            nodes[identity] = {
                "id": identity,
                "label": metadata.get(
                    "label", identity.split(".")[-1].replace("-", " ")
                ),
                "parent": parent,
                "parents": parents,
                "status": status,
                "detail": str(metadata.get("detail", detail)),
                "kind": metadata.get("kind"),
                "depth": metadata.get("depth"),
            }
        emit(stage, status, detail)

    def start(stage, detail):
        nonlocal active
        active = stage
        event(stage, "running", detail)

    def done(stage, detail):
        complete.add(stage)
        event(stage, "succeeded", detail)

    def save(name, value):
        (out / name).write_bytes(_json_bytes(value))

    try:
        seed = int(spec.get("seed", 42))
        start(
            "spec",
            "Compile registered public flood benchmark DAG; bounded concurrent candidates and diagnostics",
        )
        if not 0 <= seed <= 1000000:
            raise ValueError("Invalid benchmark seed")
        done(
            "spec",
            "Benchmark plan accepted; evaluation event assignment frozen before training",
        )
        start(
            "ingest",
            "Download checksum-recorded Sen1Floods11 radar and hand-labelled raster pairs",
        )
        bundle = prepare_flood_benchmark(
            Path(spec.get("_cache_dir", out.parent / "benchmark-cache")),
            int(spec.get("sample_count", 1200)),
            seed,
            event,
        )
        names, x, y = bundle["feature_names"], bundle["X"], bundle["y"]
        groups, coords, splits = bundle["groups"], bundle["coords"], bundle["splits"]
        row_ids = bundle["row_ids"]
        limitations = list(bundle["limitations"]) + [
            "Small fixed public benchmark subset; not a full Sen1Floods11 leaderboard result.",
            "Public evaluation events can become familiar across reruns; this is not a privately sealed evaluation service.",
            "Water masks include permanent and flood water; no flood-cause or prospective forecast claim is made.",
            "Retrospective benchmark: issue_time is recorded context, not an as-of observation/label availability filter. Source acquisition dates are recorded separately.",
            "Operational environmental deployment requires independent local validation and review.",
        ]
        if spec.get("stress") == "sensor_dropout":
            limitations.append(
                "Controlled sensor-dropout challenge: the development-only dropout threshold is zero to expose any measured optional-feature dependence; no labels or held-out rows are modified."
            )
        done(
            "ingest",
            f"Loaded {len(y)} real labelled pixels from {len(bundle['scenes'])} georeferenced scenes",
        )
        start("align", "Validate sensor/mask grids, CRS, transforms and unknown pixels")
        if (
            x.ndim != 2
            or len(y) != len(x)
            or not np.isfinite(x).all()
            or not set(np.unique(y)) <= {0, 1}
        ):
            raise ValueError("Benchmark feature/label validation failed")
        done(
            "align",
            "Features use real radar pixel coordinates; invalid sensors and unknown labels excluded explicitly",
        )
        start(
            "dataset",
            "Freeze event-disjoint training, development and final evaluation partitions",
        )
        partitions = {
            key: set(str(g) for g in groups[splits == key])
            for key in ("train", "development", "evaluation")
        }
        leaks = sum(
            len(partitions[a] & partitions[b])
            for a, b in (
                ("train", "development"),
                ("train", "evaluation"),
                ("development", "evaluation"),
            )
        )
        if leaks or any(not p for p in partitions.values()):
            raise ValueError("Benchmark events are not disjoint/nonempty")
        with (out / "dataset.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["row_id", "event", "split", "lat", "lon", *names, "target"]
            )
            for i in range(len(y)):
                writer.writerow(
                    [row_ids[i], groups[i], splits[i], *coords[i], *x[i], int(y[i])]
                )
        dataset_sha = _sha((out / "dataset.csv").read_bytes())
        dataset_id = "ds-" + dataset_sha[:20]
        split_counts = {k: int(np.sum(splits == k)) for k in partitions}
        class_counts = {
            key: {
                str(label): int(np.sum((splits == key) & (y == label)))
                for label in (0, 1)
            }
            for key in partitions
        }
        split_info = {
            "unit": "flood_event",
            "groups": {k: sorted(v) for k, v in partitions.items()},
            "counts": split_counts,
            "class_counts": class_counts,
            "cross_split_group_leaks": leaks,
            "selection_partition": "development",
            "evaluation_used_for_selection": False,
        }
        save("split.json", split_info)
        save("source-manifest.json", bundle["source_manifest"])
        save("mission.json", {k: v for k, v in spec.items() if not k.startswith("_")})
        done(
            "dataset",
            f"Frozen {split_counts}; event overlap={leaks}; label provenance=published hand labels",
        )
        start(
            "train",
            "Execute bounded concurrent candidates; choose winner on development Brier only",
        )
        design_node = "node:train.design"
        event(
            design_node,
            "running",
            json.dumps(
                {
                    "node_id": design_node,
                    "parent_id": "stage:train",
                    "label": "Bounded training design",
                    "kind": "training-design",
                    "depth": 0,
                    "status": "running",
                    "detail": "Review the user-selected model budget before fitting.",
                },
                sort_keys=True,
            ),
        )

        def design_event(stage, status, detail):
            if stage.startswith("node:"):
                reviewers = [
                    f"node:train.design.reviewer-{index}" for index in range(1, 4)
                ]
                parent_ids = reviewers if stage == "node:train.design.selection" else []
                metadata = {
                    "node_id": stage,
                    "parent_id": design_node,
                    "parent_ids": parent_ids,
                    "label": stage.split(".")[-1].replace("-", " ").title(),
                    "kind": "training-design-review",
                    "depth": 1,
                    "status": status,
                    "detail": detail,
                }
                event(stage, status, json.dumps(metadata, sort_keys=True))
            else:
                event(stage, status, detail)

        design = (
            design_training(spec, design_event)
            if spec.get("use_ai")
            else {
                "status": "disabled",
                "selected_model_ids": None,
                "hyperparameters": {},
                "rationale": "AI training design was not enabled; registered model plan is unchanged.",
                "provider": "none",
                "proposals": [],
            }
        )
        allowed_ids = spec.get("model_ids")
        selected_ids = design.get("selected_model_ids")
        if selected_ids is not None:
            if allowed_ids is not None:
                selected_ids = [model for model in selected_ids if model in allowed_ids]
            if not selected_ids:
                selected_ids = None
        applied_ids = list(
            selected_ids
            if selected_ids is not None
            else (allowed_ids if allowed_ids is not None else MODEL_ORDER)
        )
        if "frequency-baseline" not in applied_ids:
            applied_ids.insert(0, "frequency-baseline")
        design_config = dict(design.get("hyperparameters") or {})
        epoch_cap = max(10, min(int(spec.get("neural_epochs", 80)), 200))
        chosen_epochs = design_config.get("neural_epochs", epoch_cap)
        if isinstance(chosen_epochs, bool) or not isinstance(chosen_epochs, int):
            chosen_epochs = epoch_cap
        design_config["neural_epochs"] = max(10, min(chosen_epochs, epoch_cap))
        training_config = {
            "model_ids": applied_ids,
            "neural_epochs": design_config["neural_epochs"],
            "device": spec.get("device", "auto"),
            "neural_backend": spec.get("neural_backend", "sklearn"),
            "degraded_candidate": spec.get("stress") == "degraded_candidate",
        }
        training_design = {
            **design,
            "applied_model_ids": training_config["model_ids"],
            "baseline_forced": True,
            "applied_hyperparameters": design_config,
            "evaluation_used_for_design": False,
        }
        save("training-design.json", training_design)
        event(
            design_node,
            "succeeded",
            json.dumps(
                {
                    "node_id": design_node,
                    "parent_id": "stage:train",
                    "label": "Bounded training design",
                    "kind": "training-design",
                    "depth": 0,
                    "status": "succeeded",
                    "detail": f"{design.get('status')}; baseline retained; shortlist applied only within the selected budget.",
                },
                sort_keys=True,
            ),
        )

        trained = train_candidates(
            x,
            y,
            splits,
            names,
            seed,
            out,
            event,
            training_config,
        )
        models, winner = trained["models"], trained["winner_id"]
        predict = trained["predict"]
        candidate_parent_ids = [node["id"] for node in trained.get("graph_nodes", [])]
        event(
            "node:train.selection",
            "running",
            json.dumps(
                {
                    "node_id": "node:train.selection",
                    "parent_id": "stage:train",
                    "parent_ids": candidate_parent_ids,
                    "label": "Select candidate",
                    "kind": "model-selection",
                    "depth": 0,
                    "status": "running",
                    "detail": "Join candidate outputs and freeze development-only selection",
                },
                sort_keys=True,
            ),
        )
        event(
            "node:train.selection",
            "succeeded",
            json.dumps(
                {
                    "node_id": "node:train.selection",
                    "parent_id": "stage:train",
                    "parent_ids": candidate_parent_ids,
                    "label": "Select candidate",
                    "kind": "model-selection",
                    "depth": 0,
                    "status": "succeeded",
                    "detail": f"Development-only winner: {winner}",
                },
                sort_keys=True,
            ),
        )
        done(
            "train",
            f"Selected {winner} using development data; evaluation scores recorded once after selection",
        )
        start(
            "verify",
            "Three concurrent diagnostic leads branch on measured development failures",
        )
        dev = splits == "development"
        ai_config = configuration()
        ai_enabled = bool(spec.get("use_ai"))
        provider = (
            investigation_provider(event)
            if ai_enabled and ai_config["configured"]
            else None
        )
        challenge_dropout = spec.get("stress") == "sensor_dropout"
        diagnostics = investigate(
            x[dev],
            y[dev],
            predict,
            groups[dev],
            names,
            seed,
            event,
            budget=12,
            proposal_provider=provider,
            robustness_threshold=0.0 if challenge_dropout else 0.15,
        )
        initial_cards = [
            {
                "id": "event-isolation",
                "name": "Independent benchmark events",
                "lead": "spatial",
                "status": "pass",
                "sample_count": len(y),
                "metric": "cross_split_event_leaks",
                "value": float(leaks),
                "baseline": 0.0,
                "detail": "Event assignment fixed before model fitting; no pixel from an evaluation event enters training or selection.",
                "reproduction_command": "uv run pytest tests/test_geodata.py",
            },
            *[dict(card) for card in diagnostics["test_cards"]],
        ]
        repair_loop = {
            "status": "not_triggered",
            "finding": None,
            "repair": None,
            "retest": None,
            "accepted": False,
            "decision_reason": "No measured optional-feature dropout failure required repair.",
            "evaluation_used_for_repair_or_acceptance": False,
        }
        cards = list(initial_cards)
        dropout_findings = [
            item
            for item in diagnostics.get("findings", [])
            if item.get("type") == "measured_anomaly"
            and item.get("kind") == "feature_dropout"
            and item.get("feature") in names[1:]
        ]
        if dropout_findings:
            finding = dropout_findings[0]
            feature = finding["feature"]
            finding_node = finding.get("node_id", "node:verify.robustness")
            repair_node = f"node:repair.sensor-dropout-{feature}"
            event(
                repair_node,
                "running",
                json.dumps(
                    {
                        "node_id": repair_node,
                        "parent_id": finding_node,
                        "label": f"Repair dropout of {feature}",
                        "kind": "repair",
                        "depth": 1,
                        "status": "running",
                        "detail": f"Measured development dropout delta {finding.get('delta')}; fit a feature-excluded challenger on train rows only.",
                    },
                    sort_keys=True,
                ),
            )
            repair = retrain_without_feature(
                x, y, splits, names, seed, out, event, feature, repair_node
            )
            repair_loop.update(
                {
                    "status": "retrained"
                    if repair.get("status") == "succeeded"
                    else "repair_failed",
                    "finding": finding,
                    "repair": {
                        k: v
                        for k, v in repair.items()
                        if k
                        not in {"predict", "development_probabilities", "artifact_data"}
                    },
                }
            )
            if repair.get("status") == "succeeded":
                replay_checks = [
                    c["replay_spec"]
                    for c in diagnostics.get("test_cards", [])
                    if c.get("status") == "fail" and c.get("replay_spec")
                ]
                replay_checks.append(
                    {
                        "source_card_id": "robustness-optional-dropout",
                        "source_node_id": "node:verify.robustness",
                        "operation": "targeted_feature_dropout",
                        "feature": feature,
                        "row_indices": list(range(int(np.sum(dev)))),
                        "metric_mode": "local_delta",
                        "failure_threshold": 0.0 if challenge_dropout else 0.15,
                        "scope": "targeted_finding",
                    }
                )
                retest = investigate(
                    x[dev],
                    y[dev],
                    repair["predict"],
                    groups[dev],
                    names,
                    seed,
                    event,
                    budget=12,
                    proposal_provider=None,
                    node_prefix="retest.1",
                    root_parent_id=repair["node_id"],
                    robustness_threshold=0.0 if challenge_dropout else 0.15,
                    replay_checks=replay_checks,
                )
                retest_cards = []
                for card in retest["test_cards"]:
                    tagged = {
                        **card,
                        "id": f"retest-1-{card['id']}",
                        "name": f"Repair retest: {card['name']}",
                        "repair_feature": feature,
                    }
                    retest_cards.append(tagged)
                cards.extend(retest_cards)
                dropout_retest = next(
                    (
                        c
                        for c in retest_cards
                        if c.get("replay_of") == "robustness-optional-dropout"
                        and c.get("replay_scope") == "targeted_finding"
                    ),
                    None,
                )
                base_dev = next(
                    (m.get("development_brier") for m in models if m["id"] == winner),
                    None,
                )
                repair_dev = repair.get("development_brier")
                # Frozen policy guard: the one bounded logistic repair must stay
                # within +0.05 development Brier of the selected candidate.
                max_delta = 0.05
                within_guard = (
                    base_dev is not None
                    and repair_dev is not None
                    and repair_dev <= base_dev + min(max_delta, 0.15)
                )
                accepted_repair = bool(
                    dropout_retest
                    and dropout_retest["status"] == "pass"
                    and within_guard
                )
                repair_loop.update(
                    {
                        "status": "accepted" if accepted_repair else "rejected",
                        "retest": {
                            "test_cards": retest_cards,
                            "findings": retest.get("findings", []),
                            "nodes": retest.get("nodes", []),
                            "edges": retest.get("edges", []),
                        },
                        "accepted": accepted_repair,
                        "development_brier_guard": {
                            "selected_candidate_brier": base_dev,
                            "repair_brier": repair_dev,
                            "maximum_delta": max_delta,
                            "passed": within_guard,
                        },
                        "decision_reason": (
                            "Focused dropout retest passed and development Brier stayed within the frozen +0.05 repair guard."
                            if accepted_repair
                            else "Repair was not adopted because the focused retest or development Brier guard did not pass."
                        ),
                    }
                )
                if accepted_repair:
                    evaluation = splits == "evaluation"
                    repaired_probabilities = np.asarray(
                        repair["predict"](x[evaluation]), dtype=float
                    )
                    repaired_y = y[evaluation]
                    repaired_brier = float(
                        brier_score_loss(repaired_y, repaired_probabilities)
                    )
                    from sklearn.metrics import accuracy_score

                    repaired_artifact = repair["artifact_data"]
                    repaired_artifact["evaluation_row_ids"] = [
                        str(v) for v in np.asarray(row_ids)[evaluation]
                    ]
                    save(repair["artifact"], repaired_artifact)
                    selected_repair = {
                        "id": repair["id"],
                        "name": f"Logistic challenger without {feature}",
                        "development_brier": repair_dev,
                        "brier": repaired_brier,
                        "accuracy": float(
                            accuracy_score(repaired_y, repaired_probabilities >= 0.5)
                        ),
                        "n_evaluation": int(evaluation.sum()),
                        "artifact": repair["artifact"],
                        "repair_parent": repair_node,
                    }
                    models.append(selected_repair)
                    winner, predict = repair["id"], repair["predict"]
            event(
                repair_node,
                "succeeded" if repair_loop["accepted"] else "failed",
                json.dumps(
                    {
                        "node_id": repair_node,
                        "parent_id": finding_node,
                        "label": f"Repair dropout of {feature}",
                        "kind": "repair",
                        "depth": 1,
                        "status": "succeeded" if repair_loop["accepted"] else "failed",
                        "detail": repair_loop["decision_reason"],
                    },
                    sort_keys=True,
                ),
            )
        save("repair-loop.json", repair_loop)
        synthesis_parent_ids = sorted(
            {node["id"] for node in diagnostics.get("nodes", [])}
            | {
                node["id"]
                for node in (repair_loop.get("retest") or {}).get("nodes", [])
            }
        )

        def synthesis_event(stage, status, detail):
            if stage == "node:verify.synthesis":
                metadata = {
                    "node_id": stage,
                    "parent_id": "stage:verify",
                    "parent_ids": synthesis_parent_ids,
                    "label": "Synthesize diagnostic evidence",
                    "kind": "evidence-synthesis",
                    "depth": 0,
                    "status": status,
                    "detail": detail,
                }
                event(stage, status, json.dumps(metadata, sort_keys=True))
            else:
                event(stage, status, detail)

        synthesis = (
            synthesize(cards, synthesis_event)
            if provider
            else {
                "status": "disabled" if not ai_enabled else "unavailable",
                "mode": "deterministic_diagnostics",
                "detail": "Live AI was not enabled"
                if not ai_enabled
                else "OPENAI_API_KEY missing in server; no live calls were made",
            }
        )
        save("test-cards.json", cards)
        save("diagnostic-findings.json", diagnostics.get("findings", []))
        save("synthesis.json", synthesis)
        repairs = (
            list(bundle["source_manifest"].get("repairs", []))
            + list(trained.get("repairs", []))
            + list(diagnostics.get("repairs", []))
            + (
                [
                    {
                        "action": "bounded_retrain_and_retest",
                        **{
                            k: v
                            for k, v in repair_loop.items()
                            if k not in {"repair", "retest"}
                        },
                        "repair": repair_loop.get("repair"),
                        "retest": repair_loop.get("retest"),
                    }
                ]
                if repair_loop.get("status") != "not_triggered"
                else []
            )
        )
        save("repairs.json", repairs)
        raster_artifacts = export_prediction_rasters(bundle, predict, out)
        done(
            "verify",
            f"Measured {len(cards)} cards; exported real georeferenced probability rasters; synthesis={synthesis['status']}",
        )
        start(
            "release",
            "Apply reproducible benchmark gates; preserve separate operational gate",
        )
        decision_node = "node:release.decision"
        event(
            decision_node,
            "running",
            json.dumps(
                {
                    "node_id": decision_node,
                    "parent_id": "stage:release",
                    "label": "Apply measured release gates",
                    "kind": "release-decision",
                    "depth": 0,
                    "status": "running",
                    "detail": "Evaluate frozen policy gates against the final selected candidate and recorded retests.",
                },
                sort_keys=True,
            ),
        )
        gate_cards = list(initial_cards)
        if repair_loop["accepted"]:
            retest_cards = repair_loop["retest"]["test_cards"]
            passed_replays = {
                c.get("replay_of")
                for c in retest_cards
                if c.get("replay_of")
                and c.get("replay_scope") == "exact_slice"
                and c["status"] == "pass"
            }
            # Replace matching root findings and only exact adaptive checks that
            # passed on the same retained rows. Failures/inconclusives remain.
            root_checks = {"spatial-group-slice", "robustness-optional-dropout"}
            retested_root_passes = {
                c["id"].removeprefix("retest-1-")
                for c in retest_cards
                if c["status"] == "pass" and not c.get("replay_of")
            }
            gate_cards = [
                c
                for c in gate_cards
                if not (
                    c.get("id") in root_checks and c.get("id") in retested_root_passes
                )
                and not (c.get("id") in passed_replays)
            ]
            gate_cards.extend(
                c for c in retest_cards if c.get("lead") in {"spatial", "robustness"}
            )
        else:
            retest_cards = []
            passed_replays = set()
        original_failed_ids = {
            card["id"] for card in initial_cards if card.get("status") == "fail"
        }
        resolved_original_ids = []
        retest_passed_ids = []
        if repair_loop["accepted"]:
            for card in retest_cards:
                if card.get("status") != "pass":
                    continue
                if card.get("replay_of"):
                    retest_passed_ids.append(card["id"])
                    if (
                        card.get("replay_scope") == "exact_slice"
                        and card["replay_of"] in original_failed_ids
                    ):
                        resolved_original_ids.append(card["replay_of"])
                    elif (
                        card.get("replay_scope") == "targeted_finding"
                        and card["status"] == "pass"
                    ):
                        repair_loop.setdefault(
                            "targeted_finding_resolved_ids", []
                        ).append(card["replay_of"])
                    continue
                original_id = card["id"].removeprefix("retest-1-")
                if original_id in original_failed_ids:
                    resolved_original_ids.append(original_id)
                retest_passed_ids.append(card["id"])
        repair_loop["resolved_check_ids"] = sorted(set(resolved_original_ids))
        repair_loop["retest_passed_check_ids"] = sorted(set(retest_passed_ids))
        repair_loop["unresolved_failure_ids"] = [
            c["id"] for c in gate_cards if c.get("status") == "fail"
        ]
        save("repair-loop.json", repair_loop)
        for entry in repairs:
            if entry.get("action") == "bounded_retrain_and_retest":
                entry["resolved_check_ids"] = repair_loop["resolved_check_ids"]
                entry["unresolved_failure_ids"] = repair_loop["unresolved_failure_ids"]
        save("repairs.json", repairs)
        baseline = next(m for m in models if m["id"] == "frequency-baseline")
        selected = next(m for m in models if m["id"] == winner)
        evaluation = splits == "evaluation"
        probabilities = np.asarray(predict(x[evaluation]), dtype=float)
        brier = float(brier_score_loss(y[evaluation], probabilities))
        from .scoring import score

        exported_model = json.loads((out / selected["artifact"]).read_text())
        portable_probabilities = [
            score(exported_model, {name: float(v) for name, v in zip(names, row)})
            for row in x[evaluation]
        ]
        portable_parity = all(
            v is not None and np.isfinite(v) for v in portable_probabilities
        ) and bool(
            np.allclose(
                np.asarray(portable_probabilities, dtype=float),
                probabilities,
                rtol=0,
                atol=5e-5,
            )
        )
        tn, fp, fn, tp = [
            int(v)
            for v in confusion_matrix(
                y[evaluation], probabilities >= 0.5, labels=[0, 1]
            ).ravel()
        ]
        confusion = {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
            "water_recall": tp / (tp + fn) if tp + fn else None,
            "nonwater_recall": tn / (tn + fp) if tn + fp else None,
        }
        # Paired event-held-out sample uncertainty is reported without pretending
        # correlated pixels are independent statistical evidence.
        event_metrics = {
            str(group): {
                "n": int(np.sum(groups[evaluation] == group)),
                "brier": float(
                    brier_score_loss(
                        y[evaluation][groups[evaluation] == group],
                        probabilities[groups[evaluation] == group],
                    )
                ),
            }
            for group in np.unique(groups[evaluation])
        }
        gates = [
            {
                "name": "published_hand_label_provenance",
                "status": "pass",
                "detail": "Sen1Floods11 published hand-labelled masks; source URLs/checksums in source-manifest.json. Label quality remains bounded by the source.",
            },
            {
                "name": "event_disjoint_evaluation",
                "status": "pass",
                "detail": json.dumps(split_info["groups"], sort_keys=True),
            },
            {
                "name": "evaluation_sample_floor",
                "status": "pass" if int(evaluation.sum()) >= 100 else "inconclusive",
                "detail": f"{int(evaluation.sum())} sampled pixels; floor=100. Pixels within events are correlated.",
            },
            {
                "name": "both_class_coverage",
                "status": "pass"
                if all(
                    min(class_counts[key].values()) >= 20
                    for key in ("development", "evaluation")
                )
                else "inconclusive",
                "detail": f"At least 20 water and 20 non-water pixels required in development and evaluation: {json.dumps(class_counts, sort_keys=True)}",
            },
            {
                "name": "evaluation_event_coverage",
                "status": "pass"
                if len(partitions["evaluation"]) >= 2
                else "inconclusive",
                "detail": f"{len(partitions['evaluation'])} evaluation events; minimum=2. Geographic breadth remains limited.",
            },
            {
                "name": "portable_export_matches_trained_predictor",
                "status": "pass" if portable_parity else "fail",
                "detail": "Independent standard-library JSON scorer compared with every selected-model evaluation probability; absolute tolerance 0.00005.",
            },
            {
                "name": "winner_beats_frequency_on_evaluation",
                "status": "pass"
                if brier < baseline["brier"] - 1e-6 and winner != baseline["id"]
                else "fail",
                "detail": f"Development-selected {winner}: Brier={brier:.6f}; frequency={baseline['brier']:.6f}",
            },
            {
                "name": "development_diagnostic_failures",
                "status": "pass"
                if not any(c["status"] == "fail" for c in gate_cards)
                else "fail",
                "detail": "Measured failures on the final selected candidate block benchmark promotion. Initial findings remain in test-cards.json even when a bounded repair retest supersedes them.",
            },
            {
                "name": "required_diagnostics_completed",
                "status": "pass"
                if all(
                    any(
                        c["lead"] == lead
                        and c["status"] in {"pass", "fail"}
                        and c["sample_count"] >= 8
                        for c in gate_cards
                    )
                    for lead in ("spatial", "robustness")
                )
                else "inconclusive",
                "detail": "Spatial and robustness core checks must produce actual measurements. Errors or insufficient samples withhold benchmark promotion; unsupported temporal semantics remain explicitly outside this retrospective claim.",
            },
        ]
        accepted = all(g["status"] == "pass" for g in gates)
        decision = "benchmark_pass" if accepted else "benchmark_withheld"
        release = {
            "decision": decision,
            "reason": "Measured benchmark policy gates passed"
            if accepted
            else "One or more measured benchmark gates failed or lack sufficient evidence",
            "model_id": winner,
            "model_sha256": _sha((out / selected["artifact"]).read_bytes()),
            "scope": "public_flood_benchmark_subset_only",
            "policy_version": "flood-benchmark-v2",
            "limitations": limitations,
            "gates": gates,
            "operational_decision": "insufficient_evidence",
            "operational_reason": "No independent local operational validation has been supplied",
            "evaluation_by_event": event_metrics,
            "evaluation_confusion": confusion,
        }
        release["id"] = (
            "rel-"
            + _sha(_json_bytes({"dataset_id": dataset_id, "release": release}))[:20]
        )
        save("release.json", release)
        event(
            decision_node,
            "succeeded" if accepted else "failed",
            json.dumps(
                {
                    "node_id": decision_node,
                    "parent_id": "stage:release",
                    "label": "Apply measured release gates",
                    "kind": "release-decision",
                    "depth": 0,
                    "status": "succeeded" if accepted else "failed",
                    "detail": f"{decision}; {sum(g['status'] == 'pass' for g in gates)}/{len(gates)} gates passed.",
                },
                sort_keys=True,
            ),
        )
        cells, eval_pointer = [], 0
        for i in range(len(y)):
            probability = float(probabilities[eval_pointer]) if evaluation[i] else None
            eval_pointer += int(evaluation[i])
            cells.append(
                {
                    "id": str(row_ids[i]),
                    "lat": float(coords[i, 0]),
                    "lon": float(coords[i, 1]),
                    "split": str(splits[i]),
                    "features": {name: _safe_float(v) for name, v in zip(names, x[i])},
                    "target": int(y[i]),
                    "prediction": probability,
                    "status": "available",
                    "evidence": ["sen1floods11_hand_labels", "event:" + str(groups[i])],
                }
            )
        train_joins = [
            {"source": node["id"], "target": "node:train.selection"}
            for node in trained.get("graph_nodes", [])
        ]
        synthesis_joins = (
            [
                {"source": node_id, "target": "node:verify.synthesis"}
                for node_id in synthesis_parent_ids
            ]
            if provider
            else []
        )
        final_edges = (
            trained.get("graph_edges", [])
            + train_joins
            + diagnostics.get("edges", [])
            + edges
            + (repair_loop.get("retest") or {}).get("edges", [])
            + synthesis_joins
        )
        unique_edges = sorted(
            {
                (edge["source"], edge["target"])
                for edge in final_edges
                if edge.get("source") and edge.get("target")
            }
        )
        graph = {
            "nodes": sorted(nodes.values(), key=lambda n: n["id"]),
            "edges": [
                {"source": source, "target": target} for source, target in unique_edges
            ],
            "execution_mode": "sequential_stage_dag_with_bounded_parallel_training_and_investigation",
        }
        save("runtime-graph.json", graph)
        artifacts = []
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name not in {"result.json", "manifest.json"}:
                media = (
                    "image/png"
                    if path.suffix == ".png"
                    else "image/tiff; application=geotiff"
                    if path.suffix == ".tif"
                    else "application/geo+json"
                    if path.suffix == ".geojson"
                    else "text/csv"
                    if path.suffix == ".csv"
                    else "application/octet-stream"
                    if path.suffix in {".pkl", ".pt", ".joblib"}
                    else "application/json"
                )
                artifacts.append(
                    {
                        "filename": path.name,
                        "sha256": _sha(path.read_bytes()),
                        "size_bytes": path.stat().st_size,
                        "media_type": media,
                    }
                )
        manifest = {
            "schema_version": "factory-manifest/v2",
            "dataset_id": dataset_id,
            "release_id": release["id"],
            "artifacts": list(artifacts),
            "split": split_info,
            "limitations": limitations,
            "metrics": {
                "evaluation_rows": int(evaluation.sum()),
                "winner_brier": brier,
            },
        }
        save("manifest.json", manifest)
        artifacts.append(
            {
                "filename": "manifest.json",
                "sha256": _sha((out / "manifest.json").read_bytes()),
                "size_bytes": (out / "manifest.json").stat().st_size,
                "media_type": "application/json",
            }
        )
        done("release", f"{decision}; operational promotion remains separately gated")
        return {
            "dataset": {
                "id": dataset_id,
                "sha256": dataset_sha,
                "row_count": len(y),
                "feature_names": names,
                "split_counts": split_counts,
                "class_counts": class_counts,
                "source_kind": "public_benchmark",
                "limitations": limitations,
                "source_manifest": bundle["source_manifest"],
                "geographic": True,
            },
            "models": models,
            "test_cards": cards,
            "release": release,
            "cells": cells,
            "artifacts": artifacts,
            "runtime_graph": graph,
            "synthesis": synthesis,
            "repairs": repairs,
            "training_design": training_design,
            "repair_loop": repair_loop,
            "device": trained.get("device"),
            "summary": f"Real Sen1Floods11 radar benchmark: {len(y)} pixels, {len(models)} candidates; development winner {winner}; evaluation Brier {brier:.3f}. {decision}.",
        }
    except Exception as exc:
        for stage, _ in STAGES:
            if stage not in complete:
                event(
                    stage,
                    "failed" if stage == active else "skipped",
                    f"{type(exc).__name__}: {exc}",
                )
        raise
