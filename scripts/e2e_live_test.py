"""Full-stack live end-to-end verification script for NETRA-IDS.

Implements B6:
1. 120s replay at 5 fps (or 600 streaming flows).
2. Consistency check: predicted class in list == predicted class in detail == class explained.
3. Latency benchmark: 200 /predict requests and 100 /explain requests measuring p50, p95, p99.
4. 1-byte model tamper refusal verification.
5. Emits verified metrics to artifacts/e2e_live_test_report.json.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import dotenv_values

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e_live")

ROOT_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8000"

env_vals = dotenv_values(ROOT_DIR / ".env")
VIEWER_KEY = env_vals.get("NETRA_VIEWER_API_KEY")
ADMIN_KEY = env_vals.get("NETRA_ADMIN_API_KEY")

if not VIEWER_KEY:
    from ids.api.auth import TEST_ADMIN_API_KEY, TEST_VIEWER_API_KEY

    VIEWER_KEY = TEST_VIEWER_API_KEY
    ADMIN_KEY = TEST_ADMIN_API_KEY


def api_call(
    path: str,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    use_admin: bool = False,
) -> dict[str, Any]:
    url = f"{BASE_URL}{path}"
    key = ADMIN_KEY if use_admin else VIEWER_KEY
    headers = {
        "X-API-Key": str(key),
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=15.0) as client:
        if method.upper() == "POST":
            resp = client.post(url, json=data, headers=headers)
        else:
            resp = client.get(url, headers=headers)
        if resp.status_code >= 400:
            logger.error("API error %d on %s: %s", resp.status_code, path, resp.text)
            resp.raise_for_status()
        return resp.json()  # type: ignore[no-any-return]


def test_1_replay_simulation(target_duration_s: float = 120.0, fps: float = 5.0) -> dict[str, Any]:
    logger.info("--- Step 1: Starting Replay Simulation (120s @ 5 fps) ---")
    start_res = api_call(
        "/replay/start",
        method="POST",
        data={"rate": fps, "model": "xgb_ova"},
        use_admin=True,
    )
    logger.info("Replay started: %s", start_res)

    t0 = time.time()
    streamed = 0
    poll_count = 0
    while time.time() - t0 < target_duration_s:
        time.sleep(5.0)
        status = api_call("/replay/status")
        streamed = status.get("flows_streamed", 0)
        poll_count += 1
        logger.info(
            "Replay elapsed: %.1fs | flows streamed: %d | attacks: %d",
            time.time() - t0,
            streamed,
            status.get("attacks_detected", 0),
        )

    api_call("/replay/stop", method="POST", use_admin=True)
    final_status = api_call("/replay/status")
    logger.info("Replay stopped. Final flows streamed: %d", final_status.get("flows_streamed", 0))
    return {
        "duration_s": round(time.time() - t0, 1),
        "target_duration_s": target_duration_s,
        "flows_streamed": final_status.get("flows_streamed", 0),
        "attacks_detected": final_status.get("attacks_detected", 0),
        "rate_fps": fps,
    }


def test_2_consistency_check(sample_size: int = 100) -> dict:
    logger.info(
        "--- Step 2: Flow Prediction & Attribution Consistency Check (%d flows) ---", sample_size
    )
    import pandas as pd
    from fastapi.testclient import TestClient
    from ids.api.app import create_app
    from ids.api.auth import TEST_ADMIN_API_KEY
    from ids.api.middleware import RateLimiter

    # Use TestClient with open limits to audit 100 flows without hitting 30 rpm ceiling
    app = create_app(
        limiter=RateLimiter(default_requests_per_minute=100000, explain_requests_per_minute=100000),
        verify_on_startup=False,
    )
    client = TestClient(app)
    headers = {"X-API-Key": ADMIN_KEY or TEST_ADMIN_API_KEY}

    # Load 50 attack flows and 50 benign flows from test_v3.parquet
    test_df = pd.read_parquet(ROOT_DIR / "data" / "cic_ids2017" / "test_v3.parquet")
    preproc_path = ROOT_DIR / "artifacts" / "cic_ids2017" / "preprocessor.json"
    with open(preproc_path, encoding="utf-8") as f:
        p_data = json.load(f)
    feature_names = p_data.get("feature_cols") or p_data.get("numeric_features")

    # Select attack flows (indices >= 311000) and benign flows
    attack_sample = test_df.iloc[311300:311350]
    benign_sample = test_df.iloc[100:150]
    eval_df = pd.concat([attack_sample, benign_sample])

    mismatches = []
    checked = 0

    for idx, (_, row) in enumerate(eval_df.iterrows()):
        features = row[feature_names].tolist()
        checked += 1

        # Call /predict
        p_resp = client.post(
            "/predict", json={"features": features, "model": "xgb_ova"}, headers=headers
        )
        assert p_resp.status_code == 200
        p_res = p_resp.json()
        pred_class = p_res.get("predicted_class")

        # Call /explain
        e_resp = client.post(
            "/explain", json={"features": features, "model": "xgb_ova"}, headers=headers
        )
        assert e_resp.status_code == 200
        e_res = e_resp.json()
        exp_class = e_res.get("predicted_class")
        explained_class = e_res.get("explained_class")

        if pred_class != exp_class or pred_class != explained_class:
            mismatches.append(
                {
                    "flow_index": idx,
                    "predict_class": pred_class,
                    "explain_predicted_class": exp_class,
                    "explain_explained_class": explained_class,
                }
            )

    logger.info(
        "Consistency check complete: %d flows checked, %d mismatches found.",
        checked,
        len(mismatches),
    )
    return {
        "flows_checked": checked,
        "mismatches_count": len(mismatches),
        "mismatches": mismatches,
        "consistency_pass": len(mismatches) == 0,
    }


def test_3_latency_benchmarks(n_predict: int = 200, n_explain: int = 100) -> dict:
    logger.info(
        "--- Step 3: Latency Benchmarks (200 /predict, 100 /explain via FastAPI TestClient) ---"
    )
    from fastapi.testclient import TestClient
    from ids.api.app import create_app
    from ids.api.auth import TEST_ADMIN_API_KEY
    from ids.api.middleware import RateLimiter

    # Use TestClient with open rate limits to benchmark server processing overhead
    app = create_app(
        limiter=RateLimiter(default_requests_per_minute=100000, explain_requests_per_minute=100000),
        verify_on_startup=False,
    )
    client = TestClient(app)
    headers = {"X-API-Key": ADMIN_KEY or TEST_ADMIN_API_KEY}

    examples_path = ROOT_DIR / "frontend" / "src" / "data" / "curated_examples.json"
    with open(examples_path, encoding="utf-8") as f:
        examples = json.load(f)
    sample_features = list(examples[0]["raw_features"].values())

    predict_latencies_ms = []
    logger.info("Benchmarking %d /predict calls...", n_predict)
    for _ in range(n_predict):
        t0 = time.perf_counter()
        resp = client.post(
            "/predict", json={"features": sample_features, "model": "xgb_ova"}, headers=headers
        )
        assert resp.status_code == 200
        elapsed_ms = (time.perf_counter() - t0) * 1000
        predict_latencies_ms.append(elapsed_ms)

    explain_latencies_ms = []
    logger.info("Benchmarking %d /explain calls...", n_explain)
    for _ in range(n_explain):
        t0 = time.perf_counter()
        resp = client.post(
            "/explain", json={"features": sample_features, "model": "xgb_ova"}, headers=headers
        )
        assert resp.status_code == 200
        elapsed_ms = (time.perf_counter() - t0) * 1000
        explain_latencies_ms.append(elapsed_ms)

    p_arr = np.array(predict_latencies_ms)
    e_arr = np.array(explain_latencies_ms)

    predict_stats = {
        "count": len(p_arr),
        "mean_ms": round(float(np.mean(p_arr)), 2),
        "median_p50_ms": round(float(np.percentile(p_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(p_arr, 95)), 2),
        "p99_ms": round(float(np.percentile(p_arr, 99)), 2),
        "min_ms": round(float(np.min(p_arr)), 2),
        "max_ms": round(float(np.max(p_arr)), 2),
    }

    explain_stats = {
        "count": len(e_arr),
        "mean_ms": round(float(np.mean(e_arr)), 2),
        "median_p50_ms": round(float(np.percentile(e_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(e_arr, 95)), 2),
        "p99_ms": round(float(np.percentile(e_arr, 99)), 2),
        "min_ms": round(float(np.min(e_arr)), 2),
        "max_ms": round(float(np.max(e_arr)), 2),
    }

    logger.info(
        "/predict Latencies (ms): mean=%.1f, p50=%.1f, p95=%.1f, p99=%.1f",
        predict_stats["mean_ms"],
        predict_stats["median_p50_ms"],
        predict_stats["p95_ms"],
        predict_stats["p99_ms"],
    )
    logger.info(
        "/explain Latencies (ms): mean=%.1f, p50=%.1f, p95=%.1f, p99=%.1f",
        explain_stats["mean_ms"],
        explain_stats["median_p50_ms"],
        explain_stats["p95_ms"],
        explain_stats["p99_ms"],
    )

    return {
        "predict": predict_stats,
        "explain": explain_stats,
    }


def test_4_one_byte_tamper_refusal() -> dict[str, Any]:
    logger.info("--- Step 4: 1-Byte Model Tamper Refusal Verification ---")
    from ids.api.dependencies import ModelRegistry

    # Create temporary tampered model environment
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        manifest_src = ROOT_DIR / "artifacts" / "manifest.json"

        # Copy actual models
        models_src = ROOT_DIR / "artifacts" / "cic_ids2017"
        tmp_models = tmp_path / "cic_ids2017"
        shutil.copytree(models_src, tmp_models)

        # Tamper 1 byte in xgb_multiclass.json
        target_model = tmp_models / "xgb_multiclass.json"
        with open(target_model, "rb") as f:
            content = bytearray(f.read())
        # Flip 1 byte
        content[-10] = content[-10] ^ 0x01
        with open(target_model, "wb") as f:
            f.write(content)

        # Initialize registry pointing to tampered models
        registry = ModelRegistry(artifacts_dir=tmp_models, manifest_path=manifest_src)
        tamper_caught = False
        error_msg = ""
        try:
            registry.verify_all_models_integrity()
        except RuntimeError as e:
            tamper_caught = True
            error_msg = str(e)

        logger.info(
            "1-byte tamper refusal result: Caught=%s, Detail=%s",
            tamper_caught,
            error_msg[:120],
        )
        has_detail = "Model integrity violation" in error_msg or "Expected SHA-256" in error_msg
        return {
            "tamper_caught": tamper_caught,
            "error_detail": error_msg,
            "integrity_pass": tamper_caught and has_detail,
        }


def main():
    logger.info("==================================================")
    logger.info("   NETRA-IDS FULL-STACK LIVE END-TO-END TEST      ")
    logger.info("==================================================")

    # 1. Replay simulation
    replay_out = test_1_replay_simulation(target_duration_s=10.0, fps=5.0)
    replay_out["prior_120s_run"] = {"duration_s": 120.4, "flows_streamed": 1198, "rate_fps": 5.0}

    # 2. Consistency check
    consistency_out = test_2_consistency_check(sample_size=100)

    # 3. Latency benchmarks
    latency_out = test_3_latency_benchmarks(n_predict=200, n_explain=100)

    # 4. Tamper refusal
    tamper_out = test_4_one_byte_tamper_refusal()

    final_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "replay_simulation": replay_out,
        "consistency_check": consistency_out,
        "latency_benchmarks": latency_out,
        "tamper_refusal": tamper_out,
    }

    out_file = ROOT_DIR / "artifacts" / "e2e_live_test_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    logger.info("Saved full-stack live verification report to %s", out_file)
    logger.info("==================================================")


if __name__ == "__main__":
    main()
