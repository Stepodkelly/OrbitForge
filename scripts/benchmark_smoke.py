"""Run the real public benchmark; downloads bounded public data, no API key needed."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from orbitforge.pipeline import run_pipeline
from orbitforge.scoring import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("data/runtime/benchmark-smoke")
    )
    parser.add_argument("--backend", choices=["sklearn", "torch"], default="sklearn")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    parser.add_argument("--live-ai", action="store_true")
    args = parser.parse_args()
    output = args.output / ("attempt-" + uuid.uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    result = run_pipeline(
        {
            "name": "Public flood benchmark verification",
            "brief": "Evaluate water classification on event-disjoint public radar evidence",
            "recipe_id": "flood-benchmark",
            "seed": 42,
            "sample_count": 1200,
            "issue_time": "2026-12-05T00:00:00Z",
            "stress": "none",
            "neural_backend": args.backend,
            "device": args.device,
            "neural_epochs": 80,
            "use_ai": args.live_ai,
            "_cache_dir": "data/runtime/benchmark-cache",
        },
        output,
        lambda stage, status, detail: print(
            stage, status, str(detail)[:220], flush=True
        ),
    )
    for artifact in result["artifacts"]:
        data = (output / artifact["filename"]).read_bytes()
        assert (
            len(data) == artifact["size_bytes"]
            and hashlib.sha256(data).hexdigest() == artifact["sha256"]
        )
    evaluation = [c for c in result["cells"] if c["split"] == "evaluation"]
    for model in result["models"]:
        exported = json.loads((output / model["artifact"]).read_text())
        probabilities = [score(exported, c["features"]) for c in evaluation]
        assert all(p is not None for p in probabilities)
        brier = sum(
            (p - c["target"]) ** 2 for p, c in zip(probabilities, evaluation)
        ) / len(evaluation)
        assert abs(brier - model["brier"]) < 5e-5, (model["id"], brier, model["brier"])
    (output / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": result["summary"],
                "models": result["models"],
                "independent_model_parity": "passed",
                "cards": len(result["test_cards"]),
                "artifacts": len(result["artifacts"]),
                "device": result["device"],
                "release": result["release"]["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
