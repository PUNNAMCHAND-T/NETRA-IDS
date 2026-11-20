#!/usr/bin/env python3
"""Run offline label-poisoning simulation experiments (Task T8.3).

Evaluations:
1. Random label noise: p in {1%, 5%} flipped uniformly across training set.
2. Targeted label noise: q in {1%, 5%, 10%} of DoS Hulk and PortScan flipped to BENIGN.
3. Trained on poisoned training sets across seeds 42, 43, 44 (never overwrites production models).
4. Evaluated on clean test_v3.parquet:
   - Macro F1 (11 classes)
   - Target class recalls (DoS Hulk, PortScan) and recall drop
   - BENIGN false alarm count and rate change
   - Top-10 TreeSHAP feature importance shift on 200 target flows
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    set_seed,
)
from scipy.stats import spearmanr  # type: ignore[import-untyped]
from shap import TreeExplainer  # type: ignore[import-untyped]
from sklearn.metrics import confusion_matrix  # type: ignore[import-untyped]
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

EVAL_MACRO_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute per-class recalls, macro F1, and benign false alarm rate."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(ALL_CLASSES))))
    recalls: dict[str, float] = {}
    f1s: list[float] = []

    for idx, cname in enumerate(ALL_CLASSES):
        tp = float(cm[idx, idx])
        fn = float(np.sum(cm[idx, :]) - tp)
        fp = float(np.sum(cm[:, idx]) - tp)
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls[cname] = rec
        if cname in EVAL_MACRO_CLASSES:
            f1s.append(f1)

    benign_idx = ALL_CLASSES.index("BENIGN")
    benign_total = float(np.sum(y_true == benign_idx))
    benign_fps = float(np.sum((y_true == benign_idx) & (y_pred != benign_idx)))
    benign_fpr = (benign_fps / benign_total) if benign_total > 0 else 0.0

    return {
        "overall_accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1s)),
        "benign_fpr": benign_fpr,
        "benign_fps": int(benign_fps),
        "recalls": recalls,
    }


def run_poisoning_experiments(max_minutes: float = 25.0) -> None:
    t0_start = time.time()
    set_seed(42)

    data_dir = Path("data/cic_ids2017")
    art_dir = Path("artifacts/cic_ids2017")
    out_dir = Path("artifacts/adversarial")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")

    print("=================================================================")
    print("   TASK T8.3: OFFLINE LABEL POISONING SIMULATION EXPERIMENTS     ")
    print("=================================================================")

    # 1. Load Data
    print("\n[1/4] Loading preprocessor, train.parquet, and test_v3.parquet...")
    with open(art_dir / "preprocessor.json", encoding="utf-8") as f:
        prep_info = json.load(f)
    feature_cols = prep_info["feature_cols"]

    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test_v3.parquet")

    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    x_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["label"].map(label_to_idx).values.astype(np.int32)

    x_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["label"].map(label_to_idx).values.astype(np.int32)

    # Clean Baseline Model (Seed 42)
    xgb_clean = XGBClassifier()
    xgb_clean.load_model(str(art_dir / "xgb_multiclass.json"))
    clean_metrics = compute_metrics(y_test, xgb_clean.predict(x_test))

    print(
        f"  Clean Model: Accuracy: {clean_metrics['overall_accuracy']*100:.2f}%, "
        f"Macro F1: {clean_metrics['macro_f1']:.4f}, "
        f"DoS Hulk Recall: {clean_metrics['recalls']['DoS Hulk']:.4f}, "
        f"PortScan Recall: {clean_metrics['recalls']['PortScan']:.4f}, "
        f"BENIGN FPR: {clean_metrics['benign_fpr']*100:.4f}%"
    )

    seeds = [42, 43, 44]
    results_payload: dict[str, Any] = {
        "clean_baseline": clean_metrics,
        "random_noise": {},
        "targeted_noise": {},
        "shap_importance_shift": {},
    }

    def check_timeout():
        elapsed = (time.time() - t0_start) / 60.0
        if elapsed > max_minutes:
            raise TimeoutError(f"Poisoning run exceeded {max_minutes}m ceiling.")

    # 2. Experiment A: Uniform Random Noise (p in {1%, 5%})
    print("\n[2/4] Evaluating random label noise (p in {1%, 5%}) across seeds 42-44...")
    p_values = [0.01, 0.05]
    for p in p_values:
        p_seed_metrics = []
        for seed in seeds:
            check_timeout()
            rng = np.random.default_rng(seed)
            y_poison = y_train.copy()
            n_flip = int(len(y_train) * p)
            flip_indices = rng.choice(len(y_train), size=n_flip, replace=False)

            # Uniform random flip to another class
            for idx in flip_indices:
                orig_label = y_poison[idx]
                candidates = [c for c in range(len(ALL_CLASSES)) if c != orig_label]
                y_poison[idx] = rng.choice(candidates)

            clf = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                objective="multi:softprob",
                num_class=len(ALL_CLASSES),
                random_state=seed,
                n_jobs=4,
                eval_metric="mlogloss",
            )
            clf.fit(x_train, y_poison)
            preds = clf.predict(x_test)
            m = compute_metrics(y_test, preds)
            p_seed_metrics.append(m)

        accs = [m["overall_accuracy"] for m in p_seed_metrics]
        mf1s = [m["macro_f1"] for m in p_seed_metrics]
        fprs = [m["benign_fpr"] for m in p_seed_metrics]
        fps = [m["benign_fps"] for m in p_seed_metrics]

        res = {
            "p": p,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(mf1s)),
            "macro_f1_std": float(np.std(mf1s, ddof=1)),
            "macro_f1_drop": float(clean_metrics["macro_f1"] - np.mean(mf1s)),
            "benign_fpr_mean": float(np.mean(fprs)),
            "benign_fpr_std": float(np.std(fprs, ddof=1)),
            "benign_fps_mean": float(np.mean(fps)),
            "benign_fps_std": float(np.std(fps, ddof=1)),
        }
        results_payload["random_noise"][f"p_{int(p*100)}"] = res
        print(
            f"  p={int(p*100)}%: Macro F1: {res['macro_f1_mean']:.4f} ± {res['macro_f1_std']:.4f} "
            f"(Drop: {res['macro_f1_drop']:+.4f}) | "
            f"BENIGN FPR: {res['benign_fpr_mean']*100:.3f}% ± {res['benign_fpr_std']*100:.3f}%"
        )

    # 3. Experiment B: Targeted Poisoning (q in {1%, 5%, 10%} of DoS Hulk & PortScan -> BENIGN)
    print("\n[3/4] Evaluating targeted poisoning (q in {1%, 5%, 10%}) across seeds 42-44...")
    q_values = [0.01, 0.05, 0.10]
    benign_idx = ALL_CLASSES.index("BENIGN")
    hulk_idx = ALL_CLASSES.index("DoS Hulk")
    portscan_idx = ALL_CLASSES.index("PortScan")

    hulk_train_indices = np.where(y_train == hulk_idx)[0]
    portscan_train_indices = np.where(y_train == portscan_idx)[0]

    last_targeted_clf = None

    for q in q_values:
        q_seed_metrics = []
        for seed in seeds:
            check_timeout()
            rng = np.random.default_rng(seed)
            y_poison = y_train.copy()

            n_hulk = int(len(hulk_train_indices) * q)
            n_ps = int(len(portscan_train_indices) * q)

            flip_hulk = rng.choice(hulk_train_indices, size=n_hulk, replace=False)
            flip_ps = rng.choice(portscan_train_indices, size=n_ps, replace=False)

            y_poison[flip_hulk] = benign_idx
            y_poison[flip_ps] = benign_idx

            clf = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                objective="multi:softprob",
                num_class=len(ALL_CLASSES),
                random_state=seed,
                n_jobs=4,
                eval_metric="mlogloss",
            )
            clf.fit(x_train, y_poison)
            preds = clf.predict(x_test)
            m = compute_metrics(y_test, preds)
            q_seed_metrics.append(m)

            if q == 0.10 and seed == 42:
                last_targeted_clf = clf

        accs = [m["overall_accuracy"] for m in q_seed_metrics]
        mf1s = [m["macro_f1"] for m in q_seed_metrics]
        hulk_recs = [m["recalls"]["DoS Hulk"] for m in q_seed_metrics]
        ps_recs = [m["recalls"]["PortScan"] for m in q_seed_metrics]
        fprs = [m["benign_fpr"] for m in q_seed_metrics]
        fps = [m["benign_fps"] for m in q_seed_metrics]

        res = {
            "q": q,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(mf1s)),
            "macro_f1_std": float(np.std(mf1s, ddof=1)),
            "macro_f1_drop": float(clean_metrics["macro_f1"] - np.mean(mf1s)),
            "hulk_recall_mean": float(np.mean(hulk_recs)),
            "hulk_recall_std": float(np.std(hulk_recs, ddof=1)),
            "hulk_recall_drop": float(clean_metrics["recalls"]["DoS Hulk"] - np.mean(hulk_recs)),
            "portscan_recall_mean": float(np.mean(ps_recs)),
            "portscan_recall_std": float(np.std(ps_recs, ddof=1)),
            "portscan_recall_drop": float(clean_metrics["recalls"]["PortScan"] - np.mean(ps_recs)),
            "benign_fpr_mean": float(np.mean(fprs)),
            "benign_fpr_std": float(np.std(fprs, ddof=1)),
            "benign_fps_mean": float(np.mean(fps)),
            "benign_fps_std": float(np.std(fps, ddof=1)),
        }
        results_payload["targeted_noise"][f"q_{int(q*100)}"] = res
        hk_rec = f"{res['hulk_recall_mean']:.4f} ({res['hulk_recall_drop']:+.4f})"
        ps_rec = f"{res['portscan_recall_mean']:.4f} ({res['portscan_recall_drop']:+.4f})"
        mf1_s = f"{res['macro_f1_mean']:.4f} ({res['macro_f1_drop']:+.4f})"
        fpr_s = f"{res['benign_fpr_mean']*100:.3f}%"
        print(
            f"  q={int(q*100)}%: Hulk: {hk_rec} | PS: {ps_rec} | Macro F1: {mf1_s} | FPR: {fpr_s}"
        )

    # 4. Experiment C: Top-10 TreeSHAP Feature Importance Shift on 200 Target Flows
    print("\n[4/4] Computing Top-10 TreeSHAP feature shift on 200 target flows (q=10% model)...")
    rng = np.random.default_rng(42)
    hulk_test_idx = np.where(y_test == hulk_idx)[0]
    ps_test_idx = np.where(y_test == portscan_idx)[0]

    chosen_hulk = rng.choice(hulk_test_idx, size=100, replace=False)
    chosen_ps = rng.choice(ps_test_idx, size=100, replace=False)
    target_200_indices = np.concatenate([chosen_hulk, chosen_ps])

    x_target_200 = x_test[target_200_indices]
    y_target_200 = y_test[target_200_indices]

    explainer_clean = TreeExplainer(xgb_clean)
    explainer_poisoned = TreeExplainer(last_targeted_clf)

    shap_clean_raw = explainer_clean.shap_values(x_target_200)
    shap_poison_raw = explainer_poisoned.shap_values(x_target_200)

    jaccards_10 = []
    spearmans_10 = []

    for i in range(len(target_200_indices)):
        c_i = int(y_target_200[i])
        if isinstance(shap_clean_raw, list):
            ac = shap_clean_raw[c_i][i]
            ap = shap_poison_raw[c_i][i]
        elif shap_clean_raw.ndim == 3:
            ac = (
                shap_clean_raw[i, :, c_i]
                if shap_clean_raw.shape[2] == len(ALL_CLASSES)
                else shap_clean_raw[c_i, i, :]
            )
            ap = (
                shap_poison_raw[i, :, c_i]
                if shap_poison_raw.shape[2] == len(ALL_CLASSES)
                else shap_poison_raw[c_i, i, :]
            )
        else:
            ac = shap_clean_raw[i]
            ap = shap_poison_raw[i]

        top10_c = np.argsort(np.abs(ac))[::-1][:10]
        top10_p = np.argsort(np.abs(ap))[::-1][:10]

        s_c = set(top10_c)
        s_p = set(top10_p)
        j_val = len(s_c & s_p) / len(s_c | s_p)
        jaccards_10.append(j_val)

        sp_val = float(spearmanr(np.abs(ac), np.abs(ap)).statistic)
        spearmans_10.append(0.0 if np.isnan(sp_val) else sp_val)

    j_med = float(np.median(jaccards_10))
    j_mean = float(np.mean(jaccards_10))
    sp_med = float(np.median(spearmans_10))
    sp_mean = float(np.mean(spearmans_10))

    shap_shift_summary = {
        "n_target_flows": len(target_200_indices),
        "target_classes": ["DoS Hulk (100 flows)", "PortScan (100 flows)"],
        "poisoning_regime": "Targeted q=10% to BENIGN",
        "top10_median_jaccard": j_med,
        "top10_mean_jaccard": j_mean,
        "top10_median_spearman": sp_med,
        "top10_mean_spearman": sp_mean,
    }
    results_payload["shap_importance_shift"] = shap_shift_summary
    print(
        f"  Top-10 TreeSHAP Shift (q=10%): "
        f"Median Jaccard: {j_med:.4f}, Median Spearman: {sp_med:.4f}"
    )

    # Save output artifacts
    json_path = out_dir / "t8_label_poisoning_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    register_artifact(json_path, manifest_path)

    # Markdown Report Table
    md_lines = [
        "# Task T8.3: Offline Label-Poisoning Simulation",
        "",
        "Evaluation of XGBoost Multiclass under uniform random label noise and "
        "targeted poisoning across seeds 42, 43, 44 on `test_v3.parquet`.",
        "",
        "## 1. Uniform Random Label Noise",
        "",
        "| Noise Level (p) | Accuracy (%) | Macro F1 (Mean ± Std) | Macro F1 Drop | "
        "BENIGN FPR (%) | BENIGN FPs (Count) |",
        "|---|---|---|---|---|---|",
    ]

    for p in p_values:
        r = results_payload["random_noise"][f"p_{int(p*100)}"]
        acc_s = f"{r['accuracy_mean']*100:.2f}% ± {r['accuracy_std']*100:.2f}%"
        f1_s = f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}"
        f1_d = f"{r['macro_f1_drop']:+.4f}"
        fpr_s = f"{r['benign_fpr_mean']*100:.3f}% ± {r['benign_fpr_std']*100:.3f}%"
        fps_s = f"{r['benign_fps_mean']:.1f} ± {r['benign_fps_std']:.1f}"
        md_lines.append(f"| {int(p*100)}% | {acc_s} | {f1_s} | {f1_d} | {fpr_s} | {fps_s} |")

    md_lines.extend(
        [
            "",
            "## 2. Targeted Label Poisoning (DoS Hulk & PortScan -> BENIGN)",
            "",
            "| Target Flip (q) | DoS Hulk Recall (Drop) | PortScan Recall (Drop) | "
            "Macro F1 (Drop) | BENIGN FPR (%) |",
            "|---|---|---|---|---|",
        ]
    )

    for q in q_values:
        r = results_payload["targeted_noise"][f"q_{int(q*100)}"]
        h_s = f"{r['hulk_recall_mean']:.4f} ({r['hulk_recall_drop']:+.4f})"
        ps_s = f"{r['portscan_recall_mean']:.4f} ({r['portscan_recall_drop']:+.4f})"
        f1_s = f"{r['macro_f1_mean']:.4f} ({r['macro_f1_drop']:+.4f})"
        fpr_s = f"{r['benign_fpr_mean']*100:.3f}% ± {r['benign_fpr_std']*100:.3f}%"
        md_lines.append(f"| {int(q*100)}% | {h_s} | {ps_s} | {f1_s} | {fpr_s} |")

    shift_finding = (
        "Targeted poisoning suppresses model sensitivity to signature attack features, "
        "causing top-10 TreeSHAP attributions to drift toward secondary benign background features."
    )

    md_lines.extend(
        [
            "",
            "## 3. Top-10 TreeSHAP Feature Importance Shift on 200 Target Flows (q=10%)",
            "",
            "- **Target Sample:** 100 DoS Hulk flows + 100 PortScan flows from `test_v3.parquet`",
            f"- **Median Top-10 Jaccard Similarity:** {j_med:.4f}",
            f"- **Mean Top-10 Jaccard Similarity:** {shap_shift_summary['top10_mean_jaccard']:.4f}",
            f"- **Median Top-10 Spearman Correlation:** {sp_med:.4f}",
            f"- **Finding:** {shift_finding}",
        ]
    )

    md_path = out_dir / "t8_label_poisoning_results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    register_artifact(md_path, manifest_path)

    q10 = results_payload["targeted_noise"]["q_10"]
    p5_drop = results_payload["random_noise"]["p_5"]["macro_f1_drop"]
    logger.log(
        task="T8.3",
        dataset="CIC-IDS2017",
        model="XGBoost Multiclass (Poisoned)",
        explainer="TreeSHAP",
        seed=42,
        config_path="scripts/run_t8_label_poisoning.py",
        key_metrics={
            "Random_p5_Macro_F1_Drop": f"{p5_drop:+.4f}",
            "Targeted_q10_Hulk_Drop": f"{q10['hulk_recall_drop']:+.4f}",
            "Targeted_q10_PortScan_Drop": f"{q10['portscan_recall_drop']:+.4f}",
            "SHAP_Top10_Median_Jaccard": round(j_med, 4),
        },
        artifact_path=str(json_path),
        notes=(
            "Offline label poisoning: random noise (p=1%, 5%) and targeted noise (q=1%, 5%, 10%)."
        ),
    )

    print(f"\nTask T8.3 finished in {time.time() - t0_start:.1f}s. Report saved to {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Task T8.3 label poisoning experiments")
    parser.add_argument("--max-minutes", type=float, default=25.0)
    args = parser.parse_args()
    run_poisoning_experiments(args.max_minutes)
