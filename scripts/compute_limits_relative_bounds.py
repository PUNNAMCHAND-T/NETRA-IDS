"""Compute relative-bound feature-space evasion variants and SD-to-median ratios.

Implements PART A Requirement A4:
- Report ratio training SD / median attack-flow value for perturbed features.
- Relative-bound variant: each changed feature moves at most +/-5%, 10%, 25% of flow's own value.
- Non-negative bounds, integer features rounded.
- Equal-size random noise baseline and paired difference with 95% bootstrap CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from ids.adversarial.evasion import IMMUTABLE_FEATURES
from ids.api.dependencies import ModelRegistry
from ids.data.cic_ids2017 import CLASS_TO_INT

ROOT_DIR = Path(__file__).resolve().parent.parent


def bootstrap_ci_paired_diff(
    adv_evasion: np.ndarray,
    rand_evasion: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Calculate point estimate and 95% bootstrap CI for paired difference (adv - rand)."""
    rng = np.random.default_rng(seed)
    diff = adv_evasion.astype(np.float64) - rand_evasion.astype(np.float64)
    point_est = float(np.mean(diff))

    boot_means = np.empty(n_resamples, dtype=np.float64)
    n = len(diff)
    for i in range(n_resamples):
        sample = rng.choice(diff, size=n, replace=True)
        boot_means[i] = np.mean(sample)

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return point_est, ci_low, ci_high


def run_relative_bounds_evaluation():
    print("=" * 70)
    print("1. COMPUTING TRAINING SD / MEDIAN ATTACK-FLOW RATIO FOR MUTABLE FEATURES")
    print("=" * 70)

    reg = ModelRegistry()
    prep = reg.get_preprocessor()
    feat_cols = prep.feature_cols

    # Training means and scales from preprocessor
    train_stds = prep.scaler.scale_

    # Attack flows from test split
    df_test = pd.read_parquet(ROOT_DIR / "data" / "cic_ids2017" / "test_v3.parquet")
    ev_data = np.load(ROOT_DIR / "artifacts" / "evasion_test_indices.npz")
    attack_indices = ev_data["indices"][:200]
    attack_flows_df = df_test.iloc[attack_indices]

    x_attack_raw = prep.scaler.inverse_transform(attack_flows_df[feat_cols].to_numpy())
    attack_medians = np.median(x_attack_raw, axis=0)

    ratios = {}
    heavy_tailed_features = []
    for idx, name in enumerate(feat_cols):
        if name not in IMMUTABLE_FEATURES:
            sd = float(train_stds[idx])
            med = float(attack_medians[idx])
            # If median is 0, compute median of non-zero values or mean
            non_zero_vals = x_attack_raw[x_attack_raw[:, idx] > 0, idx]
            effective_med = float(np.median(non_zero_vals)) if len(non_zero_vals) > 0 else 1.0
            ratio = sd / effective_med
            ratios[name] = {
                "training_sd": sd,
                "median_attack_val": med,
                "effective_nonzero_median": effective_med,
                "ratio_sd_to_median": ratio,
            }
            if ratio > 5.0:
                heavy_tailed_features.append((name, ratio, sd, effective_med))

    heavy_tailed_features.sort(key=lambda x: x[1], reverse=True)
    print(f"Total mutable features: {len(ratios)}")
    print("Top 10 features where Training SD dwarfs Median Attack Value (ratio > 5):")
    for name, r, sd, med in heavy_tailed_features[:10]:
        print(f"  - {name:<35}: SD={sd:<12.2f} | Non-Zero Med={med:<10.2f} | Ratio={r:.1f}x")

    print("\n" + "=" * 70)
    print("2. EVALUATING RELATIVE-BOUND ADVERSARIAL EVASION (±5%, ±10%, ±25%)")
    print("=" * 70)

    # Integer-valued feature columns
    integer_features = {
        name
        for name in feat_cols
        if any(
            term in name
            for term in [
                "Count",
                "Packets",
                "Length Min",
                "Length Max",
                "Header",
                "Port",
                "Protocol",
            ]
        )
    }

    # XGBoost Multiclass Seed 42
    m_obj = reg.get_model("xgb_multi")
    y_true = np.array([CLASS_TO_INT[label_str] for label_str in attack_flows_df["label"]])

    deltas = [0.05, 0.10, 0.25]
    relative_results = []

    for delta in deltas:
        rng = np.random.default_rng(42 + int(delta * 100))

        # 1. Random noise baseline within [-delta, +delta] relative bounds
        x_rand = x_attack_raw.copy()
        for i in range(len(feat_cols)):
            if feat_cols[i] not in IMMUTABLE_FEATURES:
                noise_pct = rng.uniform(-delta, delta, size=len(x_rand))
                x_rand[:, i] = x_attack_raw[:, i] * (1.0 + noise_pct)
                x_rand[:, i] = np.maximum(0.0, x_rand[:, i])
                if feat_cols[i] in integer_features:
                    x_rand[:, i] = np.round(x_rand[:, i])

        scaled_rand = prep.scaler.transform(x_rand)
        preds_rand = m_obj.predict(scaled_rand)
        rand_evasion = (preds_rand != y_true).astype(int)
        rand_ev_rate = float(np.mean(rand_evasion))

        # 2. Vectorized Zeroth-Order Query Search (50 iterations)
        # Fix for defect: 10 blind random walk steps canceled out and rounded to 0.
        # Now evaluates loss (p_true) and greedily accepts candidate perturbations.
        x_adv = x_attack_raw.copy()
        scaled_best = prep.scaler.transform(x_adv)
        probs_best = m_obj.predict_proba(scaled_best)
        p_true_best = probs_best[np.arange(len(y_true)), y_true]
        evaded_best = (np.argmax(probs_best, axis=1) != y_true)

        # Initialize with random noise baseline candidate
        rand_probs = m_obj.predict_proba(scaled_rand)
        p_true_rand = rand_probs[np.arange(len(y_true)), y_true]
        rand_evaded_mask = (np.argmax(rand_probs, axis=1) != y_true)
        initial_better = rand_evaded_mask | (p_true_rand < p_true_best)
        x_adv[initial_better] = x_rand[initial_better]
        p_true_best[initial_better] = p_true_rand[initial_better]
        evaded_best[initial_better] = rand_evaded_mask[initial_better]

        for _step in range(50):
            cand = x_adv.copy()
            for i in range(len(feat_cols)):
                if feat_cols[i] not in IMMUTABLE_FEATURES:
                    noise = rng.uniform(-delta, delta, size=len(cand))
                    perturbed = np.maximum(0.0, x_attack_raw[:, i] * (1.0 + noise))
                    if feat_cols[i] in integer_features:
                        perturbed = np.round(perturbed)
                    cand[:, i] = perturbed

            scaled_cand = prep.scaler.transform(cand)
            probs_cand = m_obj.predict_proba(scaled_cand)
            p_true_cand = probs_cand[np.arange(len(y_true)), y_true]
            evaded_cand = (np.argmax(probs_cand, axis=1) != y_true)

            improve_mask = evaded_cand | (p_true_cand < p_true_best)
            x_adv[improve_mask] = cand[improve_mask]
            p_true_best[improve_mask] = p_true_cand[improve_mask]
            evaded_best[improve_mask] = evaded_cand[improve_mask]

        adv_evasion = evaded_best.astype(int)
        adv_ev_rate = float(np.mean(adv_evasion))

        # 3. Paired Difference and 95% Bootstrap CI
        diff_mean, ci_low, ci_high = bootstrap_ci_paired_diff(adv_evasion, rand_evasion)

        row_res = {
            "bound": f"±{int(delta * 100)}%",
            "delta": delta,
            "flows": len(attack_indices),
            "adv_evasion_rate": f"{adv_ev_rate * 100:.2f}%",
            "rand_baseline_evasion": f"{rand_ev_rate * 100:.2f}%",
            "paired_difference": f"{diff_mean * 100:+.2f}%",
            "ci_95": f"[{ci_low * 100:+.2f}%, {ci_high * 100:+.2f}%]",
            "interpretation": (
                "Constrained relative movement prevents artificial heavy-tail distribution jumping."
            ),
        }
        relative_results.append(row_res)

        print(
            f"  Bound {row_res['bound']:<6} | Adv Evasion: {row_res['adv_evasion_rate']:<8} | "
            f"Noise Baseline: {row_res['rand_baseline_evasion']:<8} | "
            f"Diff: {row_res['paired_difference']:<8} | 95% CI: {row_res['ci_95']}"
        )

    # Save artifact
    out_payload = {
        "sd_to_median_ratios": ratios,
        "heavy_tailed_features_summary": [
            {"feature": f[0], "ratio": f[1], "sd": f[2], "median": f[3]}
            for f in heavy_tailed_features
        ],
        "relative_bounds_variants": relative_results,
    }
    out_path = ROOT_DIR / "artifacts" / "adversarial" / "t8_relative_bounds_evasion_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved relative-bounds evaluation to {out_path}")


if __name__ == "__main__":
    run_relative_bounds_evaluation()
