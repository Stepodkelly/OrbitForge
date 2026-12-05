"""Exercise a running factory, including a generic uploaded dataset.

Run: uv run python scripts/smoke.py --base http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base.rstrip("/") + "/api/v1"

    def request(path: str, body: dict | None = None, key: str | None = None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Idempotency-Key"] = key
        with urllib.request.urlopen(
            urllib.request.Request(base + path, data=data, headers=headers), timeout=30
        ) as response:
            return json.load(response)

    print("Health:", request("/health"))
    recipes = request("/recipes")["recipes"]
    assert {"surface-water", "canopy-stress"} <= {r["id"] for r in recipes}

    def exercise(spec: dict) -> dict:
        plan = request("/plans", spec)
        key = "smoke-" + str(time.time_ns())
        run = request("/runs", {"plan_id": plan["plan_id"]}, key)
        duplicate = request("/runs", {"plan_id": plan["plan_id"]}, key)
        assert run["run_id"] == duplicate["run_id"], "Idempotency failed"
        run_id = run["run_id"]
        deadline = time.monotonic() + 90
        while run["status"] in {"queued", "running"}:
            assert time.monotonic() < deadline, f"Run timed out: {run_id}"
            time.sleep(0.1)
            run = request(f"/runs/{run_id}")
        assert run["status"] == "succeeded", run
        result = request(f"/runs/{run_id}/results")
        assert len(result["models"]) >= 2
        assert len(result["test_cards"]) >= 3
        assert result["release"]["decision"] in {
            "insufficient_evidence",
            "retain",
            "promote",
        }
        for artifact in result["artifacts"]:
            with urllib.request.urlopen(
                base + f"/runs/{run_id}/artifacts/" + artifact["filename"]
            ) as response:
                payload = response.read()
            assert hashlib.sha256(payload).hexdigest() == artifact["sha256"]
        events = request(f"/runs/{run_id}/events?after=0")["events"]
        assert events, "No persisted events"
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(set(seqs)), "Event sequences not strictly increasing"
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "name": spec["name"],
                    "decision": result["release"]["decision"],
                    "artifacts": len(result["artifacts"]),
                    "checks": len(result["test_cards"]),
                }
            )
        )
        return result

    defaults = {
        "brief": "Engineering replay to test the factory pipeline",
        "seed": 42,
        "sample_count": 360,
        "issue_time": "2026-12-05T00:00:00Z",
        "stress": "none",
    }
    for recipe in ("surface-water", "canopy-stress"):
        result = exercise({**defaults, "name": "Smoke " + recipe, "recipe_id": recipe})
        assert result["release"]["decision"] == "insufficient_evidence"

    degraded = exercise(
        {
            **defaults,
            "name": "Degraded model gate",
            "recipe_id": "surface-water",
            "stress": "degraded_candidate",
        }
    )
    assert any(g["status"] == "fail" for g in degraded["release"]["gates"]), (
        "Degradation was not detected"
    )

    csv_rows = ["signal,temperature,outcome"]
    for i in range(180):
        signal = (i * 17 % 101) / 100
        csv_rows.append(f"{signal},{10 + i % 30},{int(signal > 0.48)}")
    dataset = request(
        "/datasets", {"name": "Generic classifier", "csv": "\n".join(csv_rows)}
    )
    custom = exercise(
        {
            **defaults,
            "name": "Custom dataset mission",
            "recipe_id": "custom-csv",
            "dataset_id": dataset["dataset_id"],
            "target_column": "outcome",
            "feature_columns": ["signal", "temperature"],
        }
    )
    assert custom["dataset"]["row_count"] == 180
    print(
        "PASS: two recipes, degraded candidate, custom dataset, idempotency, events and checksummed downloads"
    )


if __name__ == "__main__":
    main()
