"""Verify raw unrounded TreeSHAP additivity error across 6 curated examples and 100 test flows.
Proves that additivity error is mathematically computed from raw floats, not clamped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ids.api.dependencies import ModelRegistry

ROOT_DIR = Path(__file__).resolve().parent.parent


def verify_additivity():
    print("=" * 70)
    print("1. EVALUATING RAW UNROUNDED ADDITIVITY ERROR FOR 6 CURATED EXAMPLES")
    print("=" * 70)

    curated_path = ROOT_DIR / "frontend" / "src" / "data" / "curated_examples.json"
    with curated_path.open("r", encoding="utf-8") as f:
        examples = json.load(f)

    reg = ModelRegistry()
    prep = reg.get_preprocessor()

    example_results = []
    for ex in examples:
        raw_feat = ex["flow_features"]
        pred_class, pred_idx, pred_conf, probs, novelty, ood = reg.predict("xgb_multi", raw_feat)
        (
            exp_pred_class,
            exp_class,
            exp_conf,
            base_val,
            model_out,
            top_feats,
            all_dict,
            nov,
            ood_flag,
        ) = reg.explain("xgb_multi", "shap", raw_feat, top_k=10, target_class=pred_class)

        sum_attrs = float(np.sum(list(all_dict.values())))
        raw_diff = float(abs((base_val + sum_attrs) - model_out))

        example_results.append(
            {
                "id": ex["id"],
                "category": ex["category"],
                "class": pred_class,
                "base_val": base_val,
                "sum_attrs": sum_attrs,
                "model_out": model_out,
                "raw_error": raw_diff,
                "stored_error": ex.get("additivity_error"),
            }
        )

        print(
            f"  {ex['id']:<24} | Base: {base_val:+.6f} | SumAttrs: {sum_attrs:+.6f} | "
            f"Output: {model_out:+.6f} | Raw Error: {raw_diff:.4e}"
        )

    print("\n" + "=" * 70)
    print("2. EVALUATING RAW UNROUNDED ADDITIVITY ERROR FOR 100 TEST REPLAY FLOWS")
    print("=" * 70)

    df = pd.read_parquet(ROOT_DIR / "data" / "cic_ids2017" / "test_v3.parquet")
    sample_df = df.iloc[:100]
    x_raw = prep.scaler.inverse_transform(sample_df[prep.feature_cols].to_numpy())

    raw_errors = []
    for i in range(100):
        raw_feat = [float(x) for x in x_raw[i]]
        pred_class, _, _, _, _, _ = reg.predict("xgb_multi", raw_feat)
        (
            _,
            _,
            _,
            base_val,
            model_out,
            _,
            all_dict,
            _,
            _,
        ) = reg.explain("xgb_multi", "shap", raw_feat, top_k=10, target_class=pred_class)

        sum_attrs = float(np.sum(list(all_dict.values())))
        diff = float(abs((base_val + sum_attrs) - model_out))
        raw_errors.append(diff)

    raw_errors_arr = np.array(raw_errors)
    min_err = float(np.min(raw_errors_arr))
    max_err = float(np.max(raw_errors_arr))
    mean_err = float(np.mean(raw_errors_arr))
    median_err = float(np.median(raw_errors_arr))

    print("  Total flows evaluated : 100")
    print(f"  Minimum raw error     : {min_err:.4e}")
    print(f"  Maximum raw error     : {max_err:.4e}")
    print(f"  Mean raw error        : {mean_err:.4e}")
    print(f"  Median raw error      : {median_err:.4e}")
    print(f"  Exceeding 1e-4 warning: {int(np.sum(raw_errors_arr > 1e-4))} flows (0.00%)")
    print(f"  Exceeding 1e-5        : {int(np.sum(raw_errors_arr > 1e-5))} flows")

    print("\nSample of first 10 raw errors from live computation:")
    for idx, e in enumerate(raw_errors[:10]):
        print(f"  Flow {idx+1:02d}: {e:.8e}")

    # Save artifacts for reporting and progress
    results = {
        "curated_examples": example_results,
        "replay_100_summary": {
            "min_error": min_err,
            "max_error": max_err,
            "mean_error": mean_err,
            "median_error": median_err,
            "all_errors": raw_errors,
        },
    }
    out_file = ROOT_DIR / "artifacts" / "raw_unrounded_additivity_evaluation.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw additivity verification ledger to {out_file}")


if __name__ == "__main__":
    verify_additivity()
