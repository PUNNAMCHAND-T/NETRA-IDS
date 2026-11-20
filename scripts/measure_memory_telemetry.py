"""Measure and document process RSS working set memory at 4 key lifecycle checkpoints.

Lifecycle checkpoints:
1. Right after startup (initial /health check)
2. After the first /predict request (loads XGBoost / model into memory)
3. After the first /explain request (loads TreeSHAP explainer into memory)
4. After 100 requests (measures stability / memory leak resistance)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

# Load key from .env without printing or logging it
env_vals = dotenv_values(".env")
api_key = env_vals.get("NETRA_VIEWER_API_KEY") or env_vals.get("NETRA_ADMIN_API_KEY")
if not api_key:
    # Fallback to test key if NETRA_TEST_MODE is set
    from ids.api.auth import TEST_VIEWER_API_KEY

    api_key = TEST_VIEWER_API_KEY

BASE_URL = "http://127.0.0.1:8000"


def make_request(
    path: str,
    method: str = "GET",
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{BASE_URL}{path}"
    headers = {
        "X-API-Key": str(api_key),
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=10.0) as client:
        if method.upper() == "POST":
            resp = client.post(url, json=data, headers=headers)
        else:
            resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]


def main() -> None:
    print("=== Step 1: Health check right after startup ===")
    h1 = make_request("/health")
    print(f"Status: {h1.get('status')}")
    print(f"PID: {h1.get('pid')}, Process: {h1.get('process_name')}")
    print(f"Uptime: {h1.get('uptime_seconds')}s")
    print(f"Loaded models: {h1.get('models_loaded')}")
    print(f"Memory RSS: {h1.get('memory_mb')} MB")

    # Load a real sample from curated_examples
    examples_path = Path("frontend/src/data/curated_examples.json")
    with examples_path.open("r", encoding="utf-8") as f:
        examples = json.load(f)
    sample_flow = list(examples[0]["raw_features"].values())

    print("\n=== Step 2: After first /predict ===")
    p_res = make_request(
        "/predict", method="POST", data={"features": sample_flow, "model": "xgb_ova"}
    )
    print(f"Predicted class: {p_res.get('predicted_class')}, Confidence: {p_res.get('confidence')}")
    h2 = make_request("/health")
    print(f"Loaded models: {h2.get('models_loaded')}")
    print(f"Memory RSS: {h2.get('memory_mb')} MB")

    print("\n=== Step 3: After first /explain ===")
    e_res = make_request(
        "/explain", method="POST", data={"features": sample_flow, "model": "xgb_ova"}
    )
    print(f"Top features count: {len(e_res.get('top_features', []))}")
    h3 = make_request("/health")
    print(f"Loaded models: {h3.get('models_loaded')}")
    print(f"Memory RSS: {h3.get('memory_mb')} MB")

    print("\n=== Step 4: After 100 requests ===")
    for i in range(100):
        # alternate predict and health
        if i % 2 == 0:
            make_request(
                "/predict", method="POST", data={"features": sample_flow, "model": "xgb_ova"}
            )
        else:
            make_request("/health")
    h4 = make_request("/health")
    print(f"Memory RSS after 100 requests: {h4.get('memory_mb')} MB")

    telemetry = {
        "pid": h4.get("pid"),
        "process_name": h4.get("process_name"),
        "startup_rss_mb": h1.get("memory_mb"),
        "post_predict_rss_mb": h2.get("memory_mb"),
        "post_explain_rss_mb": h3.get("memory_mb"),
        "post_100_requests_rss_mb": h4.get("memory_mb"),
        "models_loaded": h4.get("models_loaded"),
    }
    out_path = Path("artifacts/memory_telemetry.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2)
    print(f"\nSaved telemetry to {out_path}")


if __name__ == "__main__":
    main()
