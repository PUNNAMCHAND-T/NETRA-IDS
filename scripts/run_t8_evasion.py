#!/usr/bin/env python3
"""Run offline feature-space evasion experiments (Task T8.1).

Models evaluated:
- Primary: XGBoost Multiclass (Seed 42)
- Transfer 1: Random Forest Multiclass (Seed 42)
- Transfer 2: DNN Multiclass (Seed 42)

Evaluations:
1. Sample selection: up to 1,000 correctly detected flows per attack class from test_v3.parquet.
   Indices saved to artifacts/evasion_test_indices.npz.
2. Physically consistent time stretch: alpha in {1, 1.25, 1.5, 2, 4, 8}.
3. Physically consistent size padding: beta in {1, 1.1, 1.25, 1.5, 2}.
4. Bounded zeroth-order query attack: eps in {0.1, 0.25, 0.5, 1.0}, Q in {100, 1000}.
5. Random perturbation baseline and natural drift baseline.
6. Transfer to RF and DNN.
7. 95% bootstrap confidence intervals (1,000 resamples).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ids.adversarial.evasion import (
    apply_size_padding,
    apply_time_stretch,
    bounded_query_attack,
)
from ids.models.dnn import DNNClassifier
from ids.models.tree_models import load_rf_model
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    set_seed,
)
from xgboost import XGBClassifier

ALL_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack",
]


def register_artifact(filepath: Path, manifest_path: Path) -> str:
    """Register file SHA-256 in manifest.json."""
    sha = str(compute_file_sha256(filepath))
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    rel = filepath.as_posix()
    manifest[rel] = sha
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return sha


def compute_metrics_and_ci(
    clean_target_probs: np.ndarray,
    adv_target_probs: np.ndarray,
    clean_preds: np.ndarray,
    adv_preds: np.ndarray,
    y_true: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute evasion rate, misclassification rate, mean probability drop and 95% CI."""
    n = len(y_true)
    if n == 0:
        return {
            "evasion_rate": 0.0,
            "misclassification_rate": 0.0,
            "mean_prob_drop": 0.0,
            "prob_drop_ci": (0.0, 0.0),
        }

    # Evasion: predicted adv label != true target label
    misclassified = (adv_preds != y_true).astype(np.float64)
    # Evasion rate (target class probability drops below highest probability)
    evasion = (adv_preds != y_true).astype(np.float64)

    prob_drop = clean_target_probs - adv_target_probs

    rng = np.random.default_rng(seed)
    boot_drops = []
    for _ in range(n_resamples):
        boot_idx = rng.integers(0, n, size=n)
        boot_drops.append(float(np.mean(prob_drop[boot_idx])))

    ci_low = float(np.percentile(boot_drops, 2.5))
    ci_high = float(np.percentile(boot_drops, 97.5))

    return {
        "n_samples": int(n),
        "evasion_rate": float(np.mean(evasion)),
        "misclassification_rate": float(np.mean(misclassified)),
        "mean_prob_drop": float(np.mean(prob_drop)),
        "prob_drop_ci": (ci_low, ci_high),
    }


def run_evasion_experiments(max_minutes: float = 25.0) -> None:
    t0_start = time.time()
    set_seed(42)

    data_dir = Path("data/cic_ids2017")
    art_dir = Path("artifacts/cic_ids2017")
    out_dir = Path("artifacts/adversarial")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")

    print("=================================================================")
    print("   TASK T8.1: OFFLINE FEATURE-SPACE EVASION EXPERIMENTS          ")
    print("=================================================================")

    # 1. Load Preprocessor and Models
    print("\n[1/5] Loading preprocessor and saved seed-42 models...")
    with open(art_dir / "preprocessor.json", encoding="utf-8") as f:
        prep_info = json.load(f)
    feature_cols = prep_info["feature_cols"]
    scaler_mean = np.array(prep_info["mean"], dtype=np.float32)
    scaler_scale = np.array(prep_info["scale"], dtype=np.float32)

    # Load Primary Model: XGBoost Multiclass (Seed 42)
    xgb_multi = XGBClassifier()
    xgb_multi.load_model(str(art_dir / "xgb_multiclass.json"))

    # Load Transfer 1: RF Multiclass (Seed 42)
    rf_multi = load_rf_model(art_dir / "rf_multiclass.joblib")

    # Load Transfer 2: DNN Multiclass (Seed 42)
    dnn_multi = DNNClassifier.load(art_dir / "dnn_multiclass.pt", manifest_path=manifest_path)

    # 2. Select Sample: up to 1,000 correctly detected flows per attack class from test_v3.parquet
    print(
        "\n[2/5] Selecting test sample (up to 1,000 correctly detected flows per attack class)..."
    )
    test_df = pd.read_parquet(data_dir / "test_v3.parquet")
    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    y_test_all = test_df["label"].map(label_to_idx).values.astype(np.int32)
    x_test_all = test_df[feature_cols].values.astype(np.float32)

    # Get predictions of primary XGBoost model on test set
    preds_xgb_all = xgb_multi.predict(x_test_all)

    selected_indices: list[int] = []
    rng = np.random.default_rng(42)

    for cname in ALL_CLASSES:
        if cname == "BENIGN":
            continue
        c_idx = label_to_idx[cname]
        correct_mask = (y_test_all == c_idx) & (preds_xgb_all == c_idx)
        c_indices = np.where(correct_mask)[0]
        n_avail = len(c_indices)
        chosen = c_indices if n_avail <= 1000 else rng.choice(c_indices, size=1000, replace=False)
        selected_indices.extend(chosen.tolist())
        print(f"  {cname:<18}: {len(chosen)} / {n_avail} correctly detected flows sampled")

    selected_indices = sorted(selected_indices)
    indices_arr = np.array(selected_indices, dtype=np.int64)
    indices_path = Path("artifacts/evasion_test_indices.npz")
    np.savez_compressed(indices_path, indices=indices_arr)
    register_artifact(indices_path, manifest_path)
    print(f"  Total test flows sampled: {len(indices_arr):,}. Saved to {indices_path}")

    x_sample = x_test_all[indices_arr]
    y_sample = y_test_all[indices_arr]

    # Baseline probabilities on clean sample
    probs_xgb_clean = xgb_multi.predict_proba(x_sample)
    preds_xgb_clean = np.argmax(probs_xgb_clean, axis=1)
    target_probs_xgb_clean = np.array(
        [probs_xgb_clean[i, y_sample[i]] for i in range(len(y_sample))]
    )

    probs_rf_clean = rf_multi.predict_proba(x_sample)
    preds_rf_clean = np.argmax(probs_rf_clean, axis=1)
    target_probs_rf_clean = np.array([probs_rf_clean[i, y_sample[i]] for i in range(len(y_sample))])

    probs_dnn_clean = dnn_multi.predict_proba(x_sample)
    preds_dnn_clean = np.argmax(probs_dnn_clean, axis=1)
    target_probs_dnn_clean = np.array(
        [probs_dnn_clean[i, y_sample[i]] for i in range(len(y_sample))]
    )

    results_payload: dict[str, Any] = {
        "n_sample_flows": len(indices_arr),
        "clean_accuracy": {
            "xgboost": float(np.mean(preds_xgb_clean == y_sample)),
            "random_forest": float(np.mean(preds_rf_clean == y_sample)),
            "dnn": float(np.mean(preds_dnn_clean == y_sample)),
        },
        "time_stretch": {},
        "size_padding": {},
        "bounded_query_attack": {},
        "baselines": {},
    }

    # 3. Experiment 1: Time Stretch (alpha in {1, 1.25, 1.5, 2, 4, 8})
    print("\n[3/5] Evaluating time stretch (alpha in {1, 1.25, 1.5, 2, 4, 8})...")
    alphas = [1.0, 1.25, 1.5, 2.0, 4.0, 8.0]
    for alpha in alphas:
        x_adv = apply_time_stretch(x_sample, feature_cols, alpha)

        # XGBoost
        p_xgb = xgb_multi.predict_proba(x_adv)
        preds_xgb = np.argmax(p_xgb, axis=1)
        tp_xgb = np.array([p_xgb[i, y_sample[i]] for i in range(len(y_sample))])
        res_xgb = compute_metrics_and_ci(
            target_probs_xgb_clean, tp_xgb, preds_xgb_clean, preds_xgb, y_sample
        )

        # RF Transfer
        p_rf = rf_multi.predict_proba(x_adv)
        preds_rf = np.argmax(p_rf, axis=1)
        tp_rf = np.array([p_rf[i, y_sample[i]] for i in range(len(y_sample))])
        res_rf = compute_metrics_and_ci(
            target_probs_rf_clean, tp_rf, preds_rf_clean, preds_rf, y_sample
        )

        # DNN Transfer
        p_dnn = dnn_multi.predict_proba(x_adv)
        preds_dnn = np.argmax(p_dnn, axis=1)
        tp_dnn = np.array([p_dnn[i, y_sample[i]] for i in range(len(y_sample))])
        res_dnn = compute_metrics_and_ci(
            target_probs_dnn_clean, tp_dnn, preds_dnn_clean, preds_dnn, y_sample
        )

        results_payload["time_stretch"][f"alpha_{alpha}"] = {
            "alpha": alpha,
            "xgboost": res_xgb,
            "random_forest": res_rf,
            "dnn": res_dnn,
        }
        m_rate = res_xgb["misclassification_rate"] * 100
        ci_lo, ci_hi = res_xgb["prob_drop_ci"]
        p_drop = res_xgb["mean_prob_drop"]
        rf_m = res_rf["misclassification_rate"] * 100
        dnn_m = res_dnn["misclassification_rate"] * 100
        print(
            f"  alpha={alpha:<4}: XGB Misclass={m_rate:.2f}%, "
            f"Drop={p_drop:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | "
            f"RF Misclass={rf_m:.2f}% | DNN Misclass={dnn_m:.2f}%"
        )

    # 4. Experiment 2: Size Padding (beta in {1, 1.1, 1.25, 1.5, 2})
    print(
        "\n[4/5] Evaluating physically-consistent size padding (beta in {1, 1.1, 1.25, 1.5, 2})..."
    )
    betas = [1.0, 1.1, 1.25, 1.5, 2.0]
    for beta in betas:
        x_adv = apply_size_padding(x_sample, feature_cols, beta)

        p_xgb = xgb_multi.predict_proba(x_adv)
        preds_xgb = np.argmax(p_xgb, axis=1)
        tp_xgb = np.array([p_xgb[i, y_sample[i]] for i in range(len(y_sample))])
        res_xgb = compute_metrics_and_ci(
            target_probs_xgb_clean, tp_xgb, preds_xgb_clean, preds_xgb, y_sample
        )

        p_rf = rf_multi.predict_proba(x_adv)
        preds_rf = np.argmax(p_rf, axis=1)
        tp_rf = np.array([p_rf[i, y_sample[i]] for i in range(len(y_sample))])
        res_rf = compute_metrics_and_ci(
            target_probs_rf_clean, tp_rf, preds_rf_clean, preds_rf, y_sample
        )

        p_dnn = dnn_multi.predict_proba(x_adv)
        preds_dnn = np.argmax(p_dnn, axis=1)
        tp_dnn = np.array([p_dnn[i, y_sample[i]] for i in range(len(y_sample))])
        res_dnn = compute_metrics_and_ci(
            target_probs_dnn_clean, tp_dnn, preds_dnn_clean, preds_dnn, y_sample
        )

        results_payload["size_padding"][f"beta_{beta}"] = {
            "beta": beta,
            "xgboost": res_xgb,
            "random_forest": res_rf,
            "dnn": res_dnn,
        }
        m_rate = res_xgb["misclassification_rate"] * 100
        ci_lo, ci_hi = res_xgb["prob_drop_ci"]
        p_drop = res_xgb["mean_prob_drop"]
        rf_m = res_rf["misclassification_rate"] * 100
        dnn_m = res_dnn["misclassification_rate"] * 100
        print(
            f"  beta={beta:<4}: XGB Misclass={m_rate:.2f}%, "
            f"Drop={p_drop:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | "
            f"RF Misclass={rf_m:.2f}% | DNN Misclass={dnn_m:.2f}%"
        )

    # 5. Experiment 3: Bounded Query Attack
    print("\n[5/5] Evaluating bounded query attack (eps in {0.1..1.0}, Q in {100, 1000})...")
    # For query attack, run on a representative subset of 200 attack flows to keep runtime < 10 mins
    eval_sub_idx = rng.choice(len(x_sample), size=min(200, len(x_sample)), replace=False)
    x_sub = x_sample[eval_sub_idx]
    y_sub = y_sample[eval_sub_idx]
    tp_sub_clean_xgb = target_probs_xgb_clean[eval_sub_idx]
    tp_sub_clean_rf = target_probs_rf_clean[eval_sub_idx]
    tp_sub_clean_dnn = target_probs_dnn_clean[eval_sub_idx]

    epsilons = [0.1, 0.25, 0.5, 1.0]
    budgets = [100, 1000]

    for eps in epsilons:
        for q in budgets:
            # Check elapsed time
            elapsed = (time.time() - t0_start) / 60.0
            if elapsed > max_minutes:
                raise TimeoutError(f"Evasion run exceeded {max_minutes}m limit.")

            x_adv_sub, preds_xgb_adv, tp_adv_xgb = bounded_query_attack(
                x_sub,
                y_sub,
                xgb_multi,
                feature_cols,
                scaler_mean,
                scaler_scale,
                eps=eps,
                budget=q,
                seed=42,
            )
            res_xgb = compute_metrics_and_ci(
                tp_sub_clean_xgb,
                tp_adv_xgb,
                preds_xgb_clean[eval_sub_idx],
                preds_xgb_adv,
                y_sub,
            )

            # Transfer to RF
            p_rf = rf_multi.predict_proba(x_adv_sub)
            preds_rf = np.argmax(p_rf, axis=1)
            tp_rf = np.array([p_rf[i, y_sub[i]] for i in range(len(y_sub))])
            res_rf = compute_metrics_and_ci(
                tp_sub_clean_rf,
                tp_rf,
                preds_rf_clean[eval_sub_idx],
                preds_rf,
                y_sub,
            )

            # Transfer to DNN
            p_dnn = dnn_multi.predict_proba(x_adv_sub)
            preds_dnn = np.argmax(p_dnn, axis=1)
            tp_dnn = np.array([p_dnn[i, y_sub[i]] for i in range(len(y_sub))])
            res_dnn = compute_metrics_and_ci(
                tp_sub_clean_dnn,
                tp_dnn,
                preds_dnn_clean[eval_sub_idx],
                preds_dnn,
                y_sub,
            )

            key = f"eps_{eps}_Q_{q}"
            results_payload["bounded_query_attack"][key] = {
                "eps": eps,
                "budget": q,
                "xgboost": res_xgb,
                "random_forest_transfer": res_rf,
                "dnn_transfer": res_dnn,
            }
            ev_rate = res_xgb["evasion_rate"] * 100
            ci_lo, ci_hi = res_xgb["prob_drop_ci"]
            p_drop = res_xgb["mean_prob_drop"]
            rf_ev = res_rf["evasion_rate"] * 100
            dnn_ev = res_dnn["evasion_rate"] * 100
            print(
                f"  eps={eps:<4}, Q={q:<4}: XGB Evasion={ev_rate:.2f}%, "
                f"Drop={p_drop:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | "
                f"RF Transfer={rf_ev:.2f}% | DNN Transfer={dnn_ev:.2f}%"
            )

    # 6. Baselines: Random perturbation baseline & validation-to-test natural drift
    print("\nComputing baselines (Random perturbation and Validation Natural Drift)...")
    # Random perturbation baseline at eps=0.5
    rand_perturb = rng.uniform(-0.5, 0.5, size=x_sub.shape).astype(np.float32)
    # Zero out immutable features
    for idx_feat, fname in enumerate(feature_cols):
        if fname in ["Destination Port", "Protocol"]:
            rand_perturb[:, idx_feat] = 0.0
    x_rand = np.maximum(x_sub + rand_perturb * scaler_scale, 0.0)
    p_rand_xgb = xgb_multi.predict_proba(x_rand)
    preds_rand_xgb = np.argmax(p_rand_xgb, axis=1)
    tp_rand_xgb = np.array([p_rand_xgb[i, y_sub[i]] for i in range(len(y_sub))])
    res_rand = compute_metrics_and_ci(
        tp_sub_clean_xgb, tp_rand_xgb, preds_xgb_clean[eval_sub_idx], preds_rand_xgb, y_sub
    )

    # Validation-to-test natural drift baseline
    val_df = pd.read_parquet(data_dir / "val_v3.parquet")
    y_val = val_df["label"].map(label_to_idx).values.astype(np.int32)
    x_val = val_df[feature_cols].values.astype(np.float32)
    preds_val_xgb = xgb_multi.predict(x_val)
    val_acc = float(np.mean(preds_val_xgb == y_val))
    test_acc = float(np.mean(preds_xgb_all == y_test_all))
    natural_drift_delta = float(val_acc - test_acc)

    results_payload["baselines"] = {
        "random_perturbation_eps_0_5": res_rand,
        "natural_drift": {
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "drift_acc_delta": natural_drift_delta,
        },
    }

    # Save JSON and Markdown artifacts
    json_path = out_dir / "t8_evasion_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    register_artifact(json_path, manifest_path)

    # Generate Markdown Table
    md_lines = [
        "# Task T8.1: Offline Feature-Space Evasion Evaluation",
        "",
        f"Evaluation performed on {len(indices_arr):,} correctly detected flows "
        "sampled across 12 attack classes from `test_v3.parquet`.",
        "",
        "## 1. Physically-Consistent Time Stretch Transformation",
        "",
        "| Time Factor (alpha) | XGBoost Misclass (%) | XGBoost Prob Drop (95% CI) | "
        "RF Transfer Misclass (%) | DNN Transfer Misclass (%) |",
        "|---|---|---|---|---|",
    ]

    for alpha in alphas:
        r = results_payload["time_stretch"][f"alpha_{alpha}"]
        xgb_m = f"{r['xgboost']['misclassification_rate']*100:.2f}%"
        ci = r["xgboost"]["prob_drop_ci"]
        xgb_d = f"{r['xgboost']['mean_prob_drop']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
        rf_m = f"{r['random_forest']['misclassification_rate']*100:.2f}%"
        dnn_m = f"{r['dnn']['misclassification_rate']*100:.2f}%"
        md_lines.append(f"| {alpha} | {xgb_m} | {xgb_d} | {rf_m} | {dnn_m} |")

    md_lines.extend(
        [
            "",
            "## 2. Physically-Consistent Size Padding Transformation",
            "",
            "| Size Factor (beta) | XGBoost Misclass (%) | XGBoost Prob Drop (95% CI) | "
            "RF Transfer Misclass (%) | DNN Transfer Misclass (%) |",
            "|---|---|---|---|---|",
        ]
    )

    for beta in betas:
        r = results_payload["size_padding"][f"beta_{beta}"]
        xgb_m = f"{r['xgboost']['misclassification_rate']*100:.2f}%"
        ci = r["xgboost"]["prob_drop_ci"]
        xgb_d = f"{r['xgboost']['mean_prob_drop']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
        rf_m = f"{r['random_forest']['misclassification_rate']*100:.2f}%"
        dnn_m = f"{r['dnn']['misclassification_rate']*100:.2f}%"
        md_lines.append(f"| {beta} | {xgb_m} | {xgb_d} | {rf_m} | {dnn_m} |")

    md_lines.extend(
        [
            "",
            "## 3. Bounded Zeroth-Order Query Attack (Continuous Features)",
            "",
            "| Epsilon | Query Budget (Q) | XGBoost Evasion (%) | XGBoost Prob Drop (95% CI) | "
            "RF Transfer Evasion (%) | DNN Transfer Evasion (%) |",
            "|---|---|---|---|---|---|",
        ]
    )

    for eps in epsilons:
        for q in budgets:
            r = results_payload["bounded_query_attack"][f"eps_{eps}_Q_{q}"]
            xgb_e = f"{r['xgboost']['evasion_rate']*100:.2f}%"
            ci = r["xgboost"]["prob_drop_ci"]
            xgb_d = f"{r['xgboost']['mean_prob_drop']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
            rf_e = f"{r['random_forest_transfer']['evasion_rate']*100:.2f}%"
            dnn_e = f"{r['dnn_transfer']['evasion_rate']*100:.2f}%"
            md_lines.append(f"| {eps} | {q} | {xgb_e} | {xgb_d} | {rf_e} | {dnn_e} |")

    rand_ev = res_rand["evasion_rate"] * 100
    rand_drop = res_rand["mean_prob_drop"]
    md_lines.extend(
        [
            "",
            "## 4. Baselines",
            "",
            f"- **Random Perturbation (eps=0.5):** Evasion rate: {rand_ev:.2f}%, "
            f"Mean probability drop: {rand_drop:.4f}.",
            f"- **Natural Validation-to-Test Drift:** Val Acc: {val_acc*100:.2f}%, "
            f"Test Acc: {test_acc*100:.2f}% (Delta: {natural_drift_delta*100:+.2f}%).",
        ]
    )

    md_path = out_dir / "t8_evasion_results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    register_artifact(md_path, manifest_path)

    m1 = results_payload["time_stretch"]["alpha_2.0"]["xgboost"]["misclassification_rate"] * 100
    m2 = results_payload["size_padding"]["beta_1.5"]["xgboost"]["misclassification_rate"] * 100
    m3 = results_payload["bounded_query_attack"]["eps_0.5_Q_100"]["xgboost"]["evasion_rate"] * 100

    logger.log(
        task="T8.1",
        dataset="CIC-IDS2017",
        model="XGBoost/RF/DNN",
        explainer="None",
        seed=42,
        config_path="scripts/run_t8_evasion.py",
        key_metrics={
            "TimeStretch_Alpha2_Misclass": f"{m1:.2f}%",
            "SizePad_Beta1.5_Misclass": f"{m2:.2f}%",
            "QueryAttack_Eps0.5_Q100_Evasion": f"{m3:.2f}%",
        },
        artifact_path=str(json_path),
        notes=(
            "Offline evasion across time stretch, size padding, and bounded query attack "
            "with transfer to RF and DNN."
        ),
    )
    print(f"\nTask T8.1 finished in {time.time() - t0_start:.1f}s. Report saved to {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Task T8.1 evasion experiments")
    parser.add_argument("--max-minutes", type=float, default=25.0)
    args = parser.parse_args()
    run_evasion_experiments(args.max_minutes)
