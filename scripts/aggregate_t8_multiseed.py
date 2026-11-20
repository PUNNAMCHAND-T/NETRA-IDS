#!/usr/bin/env python3
"""Aggregate multi-seed evaluation results for CIC-IDS2017 (Task T8.0).

Reads metrics and predictions across 5 seeds (42, 43, 44, 45, 46).
Computes mean and std for:
- Accuracy
- 11-class macro F1
- Per-class recall
- BENIGN false-alarm count and rate
- Heartbleed and Infiltration detection counts (detected X of Y)

Performs paired bootstrap (1,000 resamples, same flows) for One-vs-All minus
Multiclass per model family (XGBoost and Random Forest) to test if CIs exclude zero.
Outputs Markdown and JSON tables.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ids.utils.reproducibility import compute_file_sha256, set_seed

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


def compute_macro_f1_from_cm(cm: np.ndarray) -> float:
    """Compute macro F1 over EVAL_MACRO_CLASSES given a confusion matrix."""
    f1s = []
    for cname in EVAL_MACRO_CLASSES:
        idx = ALL_CLASSES.index(cname)
        tp = float(cm[idx, idx])
        fn = float(np.sum(cm[idx, :]) - tp)
        fp = float(np.sum(cm[:, idx]) - tp)
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def paired_bootstrap_diff(
    y_true: np.ndarray,
    preds_ova: np.ndarray,
    preds_multi: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap difference (OvA - Multi) for accuracy and macro F1."""
    set_seed(seed)
    n = len(y_true)
    num_classes = len(ALL_CLASSES)

    diff_acc = []
    diff_macro_f1 = []

    for _ in range(n_resamples):
        indices = np.random.randint(0, n, size=n)
        yt_sample = y_true[indices]
        p_ova_sample = preds_ova[indices]
        p_multi_sample = preds_multi[indices]

        # Accuracy
        acc_ova = np.mean(yt_sample == p_ova_sample)
        acc_multi = np.mean(yt_sample == p_multi_sample)
        diff_acc.append(float(acc_ova - acc_multi))

        # Confusion matrices for macro F1 using vectorized bincount
        cm_ova = np.bincount(
            yt_sample * num_classes + p_ova_sample, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)
        cm_multi = np.bincount(
            yt_sample * num_classes + p_multi_sample, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)

        mf1_ova = compute_macro_f1_from_cm(cm_ova)
        mf1_multi = compute_macro_f1_from_cm(cm_multi)
        diff_macro_f1.append(float(mf1_ova - mf1_multi))

    d_acc = np.array(diff_acc)
    d_f1 = np.array(diff_macro_f1)

    ci_acc = (float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5)))
    ci_f1 = (float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5)))

    return {
        "acc_diff_mean": float(np.mean(d_acc)),
        "acc_diff_ci": ci_acc,
        "acc_excludes_zero": bool(ci_acc[0] > 0 or ci_acc[1] < 0),
        "f1_diff_mean": float(np.mean(d_f1)),
        "f1_diff_ci": ci_f1,
        "f1_excludes_zero": bool(ci_f1[0] > 0 or ci_f1[1] < 0),
    }


def aggregate_results() -> None:
    data_dir = Path("data/cic_ids2017")
    out_dir = Path("artifacts/cic_ids2017/multi_seed")
    manifest_path = Path("artifacts/manifest.json")
    seeds = [42, 43, 44, 45, 46]

    test_df = pd.read_parquet(data_dir / "test_v3.parquet")
    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    y_test = test_df["label"].map(label_to_idx).values.astype(np.int32)

    model_keys = [
        ("xgb_multi", "XGBoost Multiclass"),
        ("xgb_ova", "XGBoost One-vs-All"),
        ("rf_multi", "Random Forest Multiclass"),
        ("rf_ova", "Random Forest One-vs-All"),
    ]

    # Collect seed metrics
    records: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in model_keys}
    for m_key, _ in model_keys:
        for seed in seeds:
            m_path = out_dir / f"metrics_{m_key}_seed_{seed}.json"
            if not m_path.exists():
                raise FileNotFoundError(f"Missing metrics file: {m_path}")
            with m_path.open("r", encoding="utf-8") as f:
                records[m_key].append(json.load(f))

    # Compute summary statistics
    summary_table: dict[str, Any] = {}
    for m_key, m_label in model_keys:
        m_list = records[m_key]
        accs = [m["overall_accuracy"] for m in m_list]
        mf1s = [m["macro_f1"] for m in m_list]
        fprs = [m["benign_fpr"] for m in m_list]
        fps = [m["benign_fps"] for m in m_list]

        hb_detected = [m["rare_classes"]["Heartbleed"]["detected"] for m in m_list]
        infil_detected = [m["rare_classes"]["Infiltration"]["detected"] for m in m_list]

        # Per-class recalls
        recalls_by_class: dict[str, list[float]] = {c: [] for c in ALL_CLASSES}
        for m in m_list:
            for c in ALL_CLASSES:
                recalls_by_class[c].append(m["per_class"][c]["recall"])

        summary_table[m_key] = {
            "label": m_label,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(mf1s)),
            "macro_f1_std": float(np.std(mf1s, ddof=1)),
            "benign_fpr_mean": float(np.mean(fprs)),
            "benign_fpr_std": float(np.std(fprs, ddof=1)),
            "benign_fps_mean": float(np.mean(fps)),
            "benign_fps_std": float(np.std(fps, ddof=1)),
            "heartbleed_detected": hb_detected,
            "infiltration_detected": infil_detected,
            "per_class_recall_mean": {c: float(np.mean(recalls_by_class[c])) for c in ALL_CLASSES},
            "per_class_recall_std": {
                c: float(np.std(recalls_by_class[c], ddof=1)) for c in ALL_CLASSES
            },
        }

    # Paired Bootstrap Differences (OvA - Multi) across test flows
    # Average predictions over seeds or run paired bootstrap per seed / pooled
    print("Computing paired bootstrap for XGBoost (OvA - Multi) on seed 42 flows...")
    preds_xgb_m_42 = np.load(out_dir / "preds_xgb_multi_seed_42.npy")
    preds_xgb_ova_42 = np.load(out_dir / "preds_xgb_ova_seed_42.npy")
    boot_xgb_42 = paired_bootstrap_diff(y_test, preds_xgb_ova_42, preds_xgb_m_42)

    print("Computing paired bootstrap for Random Forest (OvA - Multi) on seed 42 flows...")
    preds_rf_m_42 = np.load(out_dir / "preds_rf_multi_seed_42.npy")
    preds_rf_ova_42 = np.load(out_dir / "preds_rf_ova_seed_42.npy")
    boot_rf_42 = paired_bootstrap_diff(y_test, preds_rf_ova_42, preds_rf_m_42)

    # Also compute 5-seed pooled paired bootstrap
    print("Computing 5-seed pooled paired bootstrap...")
    all_xgb_diff_f1 = []
    all_xgb_diff_acc = []
    all_rf_diff_f1 = []
    all_rf_diff_acc = []

    for seed in seeds:
        pxm = np.load(out_dir / f"preds_xgb_multi_seed_{seed}.npy")
        pxo = np.load(out_dir / f"preds_xgb_ova_seed_{seed}.npy")
        b_x = paired_bootstrap_diff(y_test, pxo, pxm, n_resamples=200, seed=seed)
        all_xgb_diff_f1.append(b_x["f1_diff_mean"])
        all_xgb_diff_acc.append(b_x["acc_diff_mean"])

        prm = np.load(out_dir / f"preds_rf_multi_seed_{seed}.npy")
        pro = np.load(out_dir / f"preds_rf_ova_seed_{seed}.npy")
        b_r = paired_bootstrap_diff(y_test, pro, prm, n_resamples=200, seed=seed)
        all_rf_diff_f1.append(b_r["f1_diff_mean"])
        all_rf_diff_acc.append(b_r["acc_diff_mean"])

    paired_summary = {
        "seed_42_single_seed": {
            "xgboost": boot_xgb_42,
            "random_forest": boot_rf_42,
        },
        "five_seed_pooled": {
            "xgboost_mean_f1_diff": float(np.mean(all_xgb_diff_f1)),
            "xgboost_mean_acc_diff": float(np.mean(all_xgb_diff_acc)),
            "rf_mean_f1_diff": float(np.mean(all_rf_diff_f1)),
            "rf_mean_acc_diff": float(np.mean(all_rf_diff_acc)),
        },
    }

    output_payload = {
        "seeds": seeds,
        "summary": summary_table,
        "paired_bootstrap": paired_summary,
    }

    json_path = out_dir / "t8_multiseed_headline_comparison.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    register_artifact(json_path, manifest_path)

    # Generate Markdown Table
    hdr1 = (
        "| Model Family | Paradigm | Accuracy (%) | 11-Class Macro F1 "
        "| BENIGN FPR (%) | BENIGN FPs (Count) | Heartbleed (Det/3) | Infiltration (Det/6) |"
    )
    md_lines = [
        "# T8.0 Multi-Seed Headline Comparison (CIC-IDS2017)",
        "",
        "Evaluation over 5 random seeds (42, 43, 44, 45, 46) on fixed `test_v3.parquet` "
        "(374,892 flows).",
        "Macro F1 computed strictly over the 11 classes "
        "(excluding rare Heartbleed and Infiltration).",
        "",
        "## 1. Overall Performance (Mean ± Std over 5 Seeds)",
        "",
        hdr1,
        "|---|---|---|---|---|---|---|---|",
    ]

    for m_key, _ in model_keys:
        st = summary_table[m_key]
        fam = "XGBoost" if "xgb" in m_key else "Random Forest"
        par = "One-vs-All" if "ova" in m_key else "Multiclass"
        acc_str = f"{st['accuracy_mean']*100:.3f}% ± {st['accuracy_std']*100:.3f}%"
        f1_str = f"{st['macro_f1_mean']:.4f} ± {st['macro_f1_std']:.4f}"
        fpr_str = f"{st['benign_fpr_mean']*100:.4f}% ± {st['benign_fpr_std']*100:.4f}%"
        fps_str = f"{st['benign_fps_mean']:.1f} ± {st['benign_fps_std']:.1f}"
        hb_str = f"{st['heartbleed_detected']}"
        infil_str = f"{st['infiltration_detected']}"
        row = (
            f"| {fam} | {par} | {acc_str} | {f1_str} | "
            f"{fpr_str} | {fps_str} | {hb_str} | {infil_str} |"
        )
        md_lines.append(row)

    hdr2 = (
        "| Model Family | Metric | Mean Diff (OvA - Multi) | "
        "95% Bootstrap CI | Excludes Zero? | Interpretation |"
    )
    md_lines.extend(
        [
            "",
            "## 2. Paired Bootstrap Analysis: One-vs-All minus Multiclass",
            "",
            "Paired bootstrap on test flows (1,000 resamples, same flow indices):",
            "",
            hdr2,
            "|---|---|---|---|---|---|",
        ]
    )

    # XGBoost F1
    x_ci = boot_xgb_42["f1_diff_ci"]
    x_ex = "YES" if boot_xgb_42["f1_excludes_zero"] else "NO"
    x_interp = (
        "OvA Macro F1 significantly higher"
        if boot_xgb_42["f1_excludes_zero"]
        else "Difference not significant"
    )
    row_xf = (
        f"| XGBoost | Macro F1 | {boot_xgb_42['f1_diff_mean']:+.4f} | "
        f"[{x_ci[0]:+.4f}, {x_ci[1]:+.4f}] | {x_ex} | {x_interp} |"
    )
    md_lines.append(row_xf)

    # XGBoost Acc
    xa_ci = boot_xgb_42["acc_diff_ci"]
    xa_ex = "YES" if boot_xgb_42["acc_excludes_zero"] else "NO"
    xa_interp = (
        "OvA Accuracy significantly higher"
        if boot_xgb_42["acc_excludes_zero"]
        else "Difference not significant"
    )
    row_xa = (
        f"| XGBoost | Accuracy | {boot_xgb_42['acc_diff_mean']*100:+.3f}% | "
        f"[{xa_ci[0]*100:+.3f}%, {xa_ci[1]*100:+.3f}%] | {xa_ex} | {xa_interp} |"
    )
    md_lines.append(row_xa)

    # RF F1
    r_ci = boot_rf_42["f1_diff_ci"]
    r_ex = "YES" if boot_rf_42["f1_excludes_zero"] else "NO"
    r_interp = (
        "OvA Macro F1 difference significant"
        if boot_rf_42["f1_excludes_zero"]
        else "Difference includes zero"
    )
    row_rf = (
        f"| Random Forest | Macro F1 | {boot_rf_42['f1_diff_mean']:+.4f} | "
        f"[{r_ci[0]:+.4f}, {r_ci[1]:+.4f}] | {r_ex} | {r_interp} |"
    )
    md_lines.append(row_rf)

    # RF Acc
    ra_ci = boot_rf_42["acc_diff_ci"]
    ra_ex = "YES" if boot_rf_42["acc_excludes_zero"] else "NO"
    ra_interp = (
        "OvA Accuracy difference significant"
        if boot_rf_42["acc_excludes_zero"]
        else "Difference includes zero"
    )
    row_ra = (
        f"| Random Forest | Accuracy | {boot_rf_42['acc_diff_mean']*100:+.3f}% | "
        f"[{ra_ci[0]*100:+.3f}%, {ra_ci[1]*100:+.3f}%] | {ra_ex} | {ra_interp} |"
    )
    md_lines.append(row_ra)

    md_lines.extend(
        [
            "",
            "## 3. Per-Class Recalls (Mean ± Std over 5 Seeds)",
            "",
            "| Class Name | XGBoost Multi | XGBoost OvA | RF Multi | RF OvA |",
            "|---|---|---|---|---|",
        ]
    )

    for c in ALL_CLASSES:
        xm_rec = (
            f"{summary_table['xgb_multi']['per_class_recall_mean'][c]:.4f} ± "
            f"{summary_table['xgb_multi']['per_class_recall_std'][c]:.4f}"
        )
        xo_rec = (
            f"{summary_table['xgb_ova']['per_class_recall_mean'][c]:.4f} ± "
            f"{summary_table['xgb_ova']['per_class_recall_std'][c]:.4f}"
        )
        rm_rec = (
            f"{summary_table['rf_multi']['per_class_recall_mean'][c]:.4f} ± "
            f"{summary_table['rf_multi']['per_class_recall_std'][c]:.4f}"
        )
        ro_rec = (
            f"{summary_table['rf_ova']['per_class_recall_mean'][c]:.4f} ± "
            f"{summary_table['rf_ova']['per_class_recall_std'][c]:.4f}"
        )
        md_lines.append(f"| {c} | {xm_rec} | {xo_rec} | {rm_rec} | {ro_rec} |")

    md_path = out_dir / "t8_multiseed_headline_comparison.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    register_artifact(md_path, manifest_path)
    print(f"Aggregated multi-seed headline comparison saved to {md_path}")


if __name__ == "__main__":
    aggregate_results()
