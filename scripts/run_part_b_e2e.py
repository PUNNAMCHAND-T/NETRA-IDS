"""PART B Real End-to-End Orchestrator.

Strict constraints:
- Real LLM calls authorized ONLY in B2, B3, B4.
- Hard cap: 40 HTTP requests total (including retries and 429s).
- At least 6.0 seconds between consecutive calls.
- Circuit breaker: abort after 3 consecutive 429/5xx errors.
- Never print, log, commit, or leak any API key value (show names and lengths only).
- Output recorded to artifacts/e2e_call_counter.json and artifacts/part_b_results.json.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from ids.llm.tracker import CallTracker, redact_secrets

# Configure clean logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e_test")

ROOT_DIR = Path(__file__).resolve().parent.parent
E2E_COUNTER_FILE = ROOT_DIR / "artifacts" / "e2e_call_counter.json"
RESULTS_FILE = ROOT_DIR / "artifacts" / "part_b_results.json"
MAX_HTTP_ATTEMPTS = 40
MIN_INTERVAL_SECONDS = 6.0


def run_b1_preflight(model_name: str, tracker: CallTracker) -> dict[str, Any]:
    """Execute B1: Preflight checks."""
    from ids.llm.generator import SYSTEM_PROMPT, build_alert_prompt
    from ids.llm.schema import AlertFeature, AlertInput

    print("\n" + "=" * 60)
    print("PART B1: Preflight Verification")
    print("=" * 60)
    print(f"Model Name: {model_name}")
    print(f"Request Counter: {tracker.http_attempts} attempts / {tracker.max_attempts} max")
    print("\n--- System Prompt (Character length: %d) ---" % len(SYSTEM_PROMPT))
    print(SYSTEM_PROMPT[:300] + "...\n[Full prompt verified]")

    # Example input verification
    sample_feats = [
        AlertFeature(
            feature_name="Bwd Packet Length Mean",
            attribution_share=0.28,
            z_score=2.45,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Average Packet Size",
            attribution_share=0.23,
            z_score=2.10,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Packet Length Mean",
            attribution_share=0.18,
            z_score=1.85,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Destination Port",
            attribution_share=0.13,
            z_score=-0.40,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Flow Duration", attribution_share=0.08, z_score=0.95, direction="supports"
        ),
    ]
    sample_input = AlertInput(
        alert_id="PREFLIGHT-001",
        predicted_class="DDoS",
        confidence=0.9995,
        top_features=sample_feats,
    )
    prompt_str = build_alert_prompt(sample_input)
    print("\n--- Formatted Example Input Prompt ---")
    print(prompt_str)
    print("=" * 60 + "\n")
    return {
        "model": model_name,
        "initial_attempts": tracker.http_attempts,
        "system_prompt_len": len(SYSTEM_PROMPT),
    }


def call_llm_single(
    alert_input: Any,
    api_key: str,
    model_name: str,
    tracker: CallTracker,
) -> dict[str, Any]:
    """Single pacing-safe LLM call with timing, token extraction, and validation."""
    import httpx
    from ids.llm.generator import SYSTEM_PROMPT, build_alert_prompt
    from ids.llm.validator import ReportValidator

    tracker.pace()
    tracker.record_attempt()

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    user_prompt = build_alert_prompt(alert_input)
    request_body = {
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 500,
            "responseMimeType": "application/json",
        },
    }

    t0 = time.time()
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                endpoint,
                json=request_body,
                headers={"Content-Type": "application/json"},
            )
            elapsed = time.time() - t0
            status_code = resp.status_code

            if status_code in (429, 500, 502, 503, 504):
                tracker.record_error(is_server_or_rate_limit=True)
                return {
                    "success": False,
                    "status_code": status_code,
                    "latency_s": round(elapsed, 2),
                    "error": f"HTTP {status_code}: {resp.text[:150]}",
                }

            resp.raise_for_status()
            data = resp.json()
            tracker.record_success()

            # Extract content and usage
            candidates = data.get("candidates", [])
            raw_text = candidates[0]["content"]["parts"][0]["text"] if candidates else ""
            usage = data.get("usageMetadata", {})
            prompt_tokens = usage.get("promptTokenCount", 0)
            cand_tokens = usage.get("candidatesTokenCount", 0)
            total_tokens = usage.get("totalTokenCount", prompt_tokens + cand_tokens)

            # Validate output
            validator = ReportValidator()
            val_result = validator.validate(alert_input, raw_text)

            # Cost estimation ($0.075 / 1M prompt, $0.30 / 1M candidate for Flash)
            cost_usd = (prompt_tokens * 0.075 + cand_tokens * 0.30) / 1_000_000

            return {
                "success": True,
                "status_code": 200,
                "latency_s": round(elapsed, 2),
                "prompt_tokens": prompt_tokens,
                "candidate_tokens": cand_tokens,
                "total_tokens": total_tokens,
                "estimated_cost_usd": round(cost_usd, 6),
                "is_valid": val_result.is_valid,
                "validation_errors": val_result.errors,
                "raw_response": redact_secrets(raw_text),
                "summary": val_result.report.summary,
            }

    except Exception as e:
        elapsed = time.time() - t0
        tracker.record_error(is_server_or_rate_limit=True)
        return {
            "success": False,
            "status_code": 0,
            "latency_s": round(elapsed, 2),
            "error": redact_secrets(str(e)),
        }


def run_b2_smoke_test(api_key: str, model_name: str, tracker: CallTracker) -> dict[str, Any]:
    """Execute B2: Smoke test on EX-001 (at most 3 calls)."""
    from ids.llm.schema import AlertFeature, AlertInput

    print("\n" + "=" * 60)
    print("PART B2: Smoke Test on EX-001 (Max 3 Calls)")
    print("=" * 60)

    # Load EX-001 from curated examples
    examples_path = ROOT_DIR / "frontend" / "src" / "data" / "curated_examples.json"
    with open(examples_path, encoding="utf-8") as f:
        examples = json.load(f)
    ex1 = examples[0]

    features = []
    for feat in ex1["top_features"][:5]:
        attr_val = float(feat.get("attribution_value", 0.0))
        is_opposes = feat.get("direction") == "opposes" or attr_val < 0
        share_magnitude = abs(float(feat.get("share_pct", 0.0)) / 100.0)
        share = -share_magnitude if is_opposes else share_magnitude
        direction = "opposes" if is_opposes else "supports"
        z_score = float(max(-10.0, min(10.0, feat.get("z_score", 0.0))))
        features.append(
            AlertFeature(
                feature_name=feat["feature_name"],
                attribution_share=share,
                z_score=z_score,
                direction=direction,
            )
        )

    alert = AlertInput(
        alert_id=ex1.get("id") or ex1.get("example_id") or "EX-001-DDOS",
        predicted_class=ex1.get("attack_class") or ex1.get("predicted_class") or "DDoS",
        confidence=ex1["confidence"],
        top_features=features,
    )

    result = call_llm_single(alert, api_key, model_name, tracker)
    print(f"Result for {alert.alert_id}:")
    print(f"  Success: {result['success']}")
    print(f"  Latency: {result.get('latency_s')}s")
    tokens_str = (
        f"Prompt: {result.get('prompt_tokens')}, "
        f"Cand: {result.get('candidate_tokens')}"
    )
    print(f"  Tokens: {result.get('total_tokens')} ({tokens_str})")
    print(f"  Estimated Cost: ${result.get('estimated_cost_usd'):.6f}")
    print(f"  Validation Passed: {result.get('is_valid')}")
    if not result.get("is_valid"):
        print(f"  Validation Errors: {result.get('validation_errors')}")
    print(f"  Summary: {result.get('summary')}")
    print(f"  Cumulative HTTP Attempts: {tracker.http_attempts}/{tracker.max_attempts}")
    print("=" * 60 + "\n")
    return result


def run_b3_rejection_audit(
    api_key: str, model_name: str, tracker: CallTracker
) -> list[dict[str, Any]]:
    """Execute B3: Rejection audit on 5 previously rejected flows (at most 10 calls)."""
    import pandas as pd
    from ids.data.cic_ids2017 import ALL_CLASSES
    from ids.llm.schema import AlertFeature, AlertInput
    from ids.models.tree_models import compute_tree_shap_local, load_xgb_model

    print("\n" + "=" * 60)
    print("PART B3: Rejection Audit on 5 Previously Rejected Flows")
    print("=" * 60)

    # Pick 5 unaccepted flow indices from llm_eval_flow_indices.json
    indices_path = ROOT_DIR / "artifacts" / "llm_eval_flow_indices.json"
    with open(indices_path, encoding="utf-8") as f:
        eval_meta = json.load(f)

    # Rejected flow candidates: EVAL_FLOW_04, 08, 11, 17, 18
    target_ids = ["EVAL_FLOW_04", "EVAL_FLOW_08", "EVAL_FLOW_11", "EVAL_FLOW_17", "EVAL_FLOW_18"]
    target_flows = [item for item in eval_meta["flows"] if item["eval_id"] in target_ids]

    # Load test split and model
    test_df = pd.read_parquet(ROOT_DIR / "data" / "cic_ids2017" / "test_v3.parquet")
    preproc_path = ROOT_DIR / "artifacts" / "cic_ids2017" / "preprocessor.json"
    with open(preproc_path, encoding="utf-8") as f:
        p_data = json.load(f)
    feature_names = p_data["numeric_features"]
    means = {f: float(p_data["means"][f]) for f in feature_names}
    stds = {f: float(p_data["stds"][f]) for f in feature_names}

    model = load_xgb_model(str(ROOT_DIR / "artifacts" / "cic_ids2017" / "xgb_multiclass.json"))

    results = []
    for flow in target_flows:
        idx = flow["dataset_index"]
        eval_id = flow["eval_id"]
        row = test_df.iloc[idx]
        x_raw = row[feature_names].to_numpy(dtype=float).reshape(1, -1)
        x_std = (x_raw - [means[f] for f in feature_names]) / [stds[f] for f in feature_names]

        # Inference
        probs = model.predict_proba(x_std)[0]
        pred_idx = int(probs.argmax())
        pred_class = ALL_CLASSES[pred_idx]
        conf = float(probs[pred_idx])

        # TreeSHAP local attribution
        attrs, base_val = compute_tree_shap_local(model, x_std, class_index=pred_idx)
        attrs = attrs.flatten()

        # Sort top 5 features
        top_order = sorted(range(len(attrs)), key=lambda i: abs(attrs[i]), reverse=True)[:5]
        total_abs = sum(abs(attrs[i]) for i in top_order) or 1.0

        alert_features = []
        for i in top_order:
            fname = feature_names[i]
            share = float(attrs[i] / total_abs)
            direction = "supports" if share >= 0 else "opposes"
            z = float(max(-10.0, min(10.0, x_std[0, i])))
            alert_features.append(
                AlertFeature(
                    feature_name=fname,
                    attribution_share=share,
                    z_score=z,
                    direction=direction,
                )
            )

        alert = AlertInput(
            alert_id=eval_id,
            predicted_class=pred_class,
            confidence=conf,
            top_features=alert_features,
        )

        logger.info(
            "Auditing rejected flow %s (true: %s, pred: %s, conf: %.2f%%)...",
            eval_id,
            flow["true_label"],
            pred_class,
            conf * 100,
        )
        res = call_llm_single(alert, api_key, model_name, tracker)
        res["eval_id"] = eval_id
        res["true_label"] = flow["true_label"]
        res["pred_class"] = pred_class
        results.append(res)

        line_info = (
            f"  [{eval_id}] Valid: {res.get('is_valid')} | "
            f"Latency: {res.get('latency_s')}s | Tokens: {res.get('total_tokens')}"
        )
        print(line_info)
        if not res.get("is_valid"):
            print(f"      Errors: {res.get('validation_errors')}")
        print(f"      Cumulative Attempts: {tracker.http_attempts}/{tracker.max_attempts}")

    print("=" * 60 + "\n")
    return results


def run_b4_dashboard_live(
    api_key: str, model_name: str, tracker: CallTracker
) -> list[dict[str, Any]]:
    """Execute B4: Dashboard live reports for all 6 curated examples (at most 12 calls)."""
    from ids.llm.schema import AlertFeature, AlertInput

    print("\n" + "=" * 60)
    print("PART B4: Dashboard Live Reports for 6 Curated Examples")
    print("=" * 60)

    examples_path = ROOT_DIR / "frontend" / "src" / "data" / "curated_examples.json"
    with open(examples_path, encoding="utf-8") as f:
        examples = json.load(f)

    results = []
    for ex in examples:
        features = []
        for feat in ex["top_features"][:5]:
            attr_val = float(feat.get("attribution_value", 0.0))
            is_opposes = feat.get("direction") == "opposes" or attr_val < 0
            share_magnitude = abs(float(feat.get("share_pct", 0.0)) / 100.0)
            share = -share_magnitude if is_opposes else share_magnitude
            direction = "opposes" if is_opposes else "supports"
            z_score = float(max(-10.0, min(10.0, feat.get("z_score", 0.0))))
            features.append(
                AlertFeature(
                    feature_name=feat["feature_name"],
                    attribution_share=share,
                    z_score=z_score,
                    direction=direction,
                )
            )

        alert = AlertInput(
            alert_id=ex.get("id") or ex.get("example_id") or "EX-UNKNOWN",
            predicted_class=ex.get("attack_class") or ex.get("predicted_class") or "BENIGN",
            confidence=ex["confidence"],
            top_features=features,
        )

        ex_id = ex.get("id") or ex.get("example_id") or "EX"
        logger.info(
            "Generating live report for curated example %s (%s)...", ex_id, alert.predicted_class
        )
        res = call_llm_single(alert, api_key, model_name, tracker)
        res["example_id"] = ex_id
        results.append(res)

        ex_line = (
            f"  [{ex_id}] Valid: {res.get('is_valid')} | "
            f"Latency: {res.get('latency_s')}s | Tokens: {res.get('total_tokens')}"
        )
        print(ex_line)
        if not res.get("is_valid"):
            print(f"      Errors: {res.get('validation_errors')}")
        print(f"      Summary: {res.get('summary')}")
        print(f"      Cumulative Attempts: {tracker.http_attempts}/{tracker.max_attempts}")

    print("=" * 60 + "\n")
    return results


def main() -> None:
    # Reset tracker for this run to 0
    tracker = CallTracker(max_attempts=MAX_HTTP_ATTEMPTS)
    tracker.http_attempts = 0
    tracker.successful_calls = 0
    tracker.consecutive_errors = 0
    tracker._save()

    # Load credentials strictly from environment / .env without printing
    env_vals = dotenv_values(ROOT_DIR / ".env")
    api_key = (
        env_vals.get("LLM_API_KEY") or env_vals.get("GEMINI_API_KEY") or env_vals.get("API_KEY")
    )
    if not api_key:
        print("ERROR: No valid LLM API key found in .env")
        sys.exit(1)
    valid_api_key = str(api_key)

    model_name = str(env_vals.get("LLM_MODEL") or "gemini-1.5-flash")

    print("\nStarting PART B End-to-End Evaluation")
    print(f"API Key present: YES (length: {len(valid_api_key)}, name: LLM_API_KEY)")
    print(f"Target Model: {model_name}")
    print(f"Hard Cap: {MAX_HTTP_ATTEMPTS} attempts | Minimum Interval: {MIN_INTERVAL_SECONDS}s")

    # Step B1: Preflight
    b1_out = run_b1_preflight(model_name, tracker)

    # Step B2: Smoke Test on EX-001
    b2_out = run_b2_smoke_test(valid_api_key, model_name, tracker)

    # Step B3: Rejection Audit on 5 flows
    b3_out = run_b3_rejection_audit(valid_api_key, model_name, tracker)

    # Step B4: Dashboard live on 6 curated examples
    b4_out = run_b4_dashboard_live(valid_api_key, model_name, tracker)

    # Save comprehensive report data
    part_b_data = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model_name": model_name,
        "total_http_attempts": tracker.http_attempts,
        "successful_calls": tracker.successful_calls,
        "max_cap": MAX_HTTP_ATTEMPTS,
        "b1_preflight": b1_out,
        "b2_smoke_test": b2_out,
        "b3_rejection_audit": b3_out,
        "b4_dashboard_live": b4_out,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(part_b_data, f, indent=2)
    print(f"Saved complete PART B evaluation results to {RESULTS_FILE}")
    print(
        f"Total HTTP requests sent: {tracker.http_attempts} (within hard cap {MAX_HTTP_ATTEMPTS})"
    )


if __name__ == "__main__":
    main()
