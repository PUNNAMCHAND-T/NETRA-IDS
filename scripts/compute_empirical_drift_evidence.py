"""Compute empirical evidence for Bot drift and DNN Hulk inductive bias (Review Item 3).

1. Bot test flows vs BENIGN test flows:
   - Share of BENIGN test flows with Total Length of Fwd Packets == 0
   - Feature distribution comparison (mean, std, median) across 5 key features
2. DoS Hulk DNN misclassification analysis:
   - Check if PyTorch DNN Multiclass and One-vs-All miss the exact same test flows
   - Compute feature z-scores of misclassified Hulk flows vs training range
   - Compare top z-score features against correctly classified Hulk test flows
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ids.models.dnn import PyTorchMLP
from ids.utils.reproducibility import compute_file_sha256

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

KEY_FEATURES = [
    "Total Length of Fwd Packets",
    "Fwd Packet Length Mean",
    "Flow Duration",
    "Flow Packets/s",
    "Bwd Packet Length Mean",
]


def main() -> None:
    data_dir = Path("data/cic_ids2017")
    artifacts_dir = Path("artifacts/cic_ids2017")
    manifest_path = Path("artifacts/manifest.json")

    print("[1/4] Loading train and test Parquet splits...")
    train_df = pd.read_parquet(data_dir / "train.parquet", engine="fastparquet")
    test_df = pd.read_parquet(data_dir / "test.parquet", engine="fastparquet")

    feature_cols = [c for c in train_df.columns if c not in ["label", "original_label"]]

    # -----------------------------------------------------------------------
    # Part 1: Bot vs BENIGN Comparison (Item 3c)
    # -----------------------------------------------------------------------
    print("\n[2/4] Evaluating Bot-test vs BENIGN-test distributions...")
    benign_test = test_df[test_df["label"] == "BENIGN"]
    bot_test = test_df[test_df["label"] == "Bot"]

    benign_total = len(benign_test)
    bot_total = len(bot_test)

    # Load preprocessor to convert standardized values back to raw physical units
    with (artifacts_dir / "preprocessor.json").open("r", encoding="utf-8") as f:
        prep = json.load(f)
    prep_means = dict(zip(prep["feature_cols"], prep["mean"], strict=False))
    prep_scales = dict(zip(prep["feature_cols"], prep["scale"], strict=False))

    # Unstandardize for physical analysis
    fwd_len_mean = prep_means["Total Length of Fwd Packets"]
    fwd_len_scale = prep_scales["Total Length of Fwd Packets"]
    zero_fwd_scaled = (0.0 - fwd_len_mean) / fwd_len_scale

    zero_fwd_benign = int(
        np.isclose(benign_test["Total Length of Fwd Packets"], zero_fwd_scaled, atol=1e-5).sum()
    )
    zero_fwd_benign_pct = (zero_fwd_benign / benign_total) * 100

    zero_fwd_bot = int(
        np.isclose(bot_test["Total Length of Fwd Packets"], zero_fwd_scaled, atol=1e-5).sum()
    )
    zero_fwd_bot_pct = (zero_fwd_bot / bot_total) * 100

    print(f"  BENIGN test flows: {benign_total:,}")
    print(
        f"  BENIGN test flows with Total Length of Fwd Packets == 0: "
        f"{zero_fwd_benign:,} ({zero_fwd_benign_pct:.2f}%)"
    )
    print(f"  Bot test flows: {bot_total}")
    print(
        f"  Bot test flows with Total Length of Fwd Packets == 0: "
        f"{zero_fwd_bot:,} ({zero_fwd_bot_pct:.2f}%)"
    )

    dist_comparison: dict[str, dict[str, Any]] = {}
    raw_dist_comparison: dict[str, dict[str, Any]] = {}

    for feat in KEY_FEATURES:
        b_series = benign_test[feat]
        bot_series = bot_test[feat]
        m = prep_means[feat]
        s = prep_scales[feat]

        b_raw = b_series * s + m
        bot_raw = bot_series * s + m

        dist_comparison[feat] = {
            "benign": {
                "mean": float(b_series.mean()),
                "std": float(b_series.std()),
                "median": float(b_series.median()),
            },
            "bot": {
                "mean": float(bot_series.mean()),
                "std": float(bot_series.std()),
                "median": float(bot_series.median()),
            },
        }

        raw_dist_comparison[feat] = {
            "benign": {
                "mean": float(b_raw.mean()),
                "std": float(b_raw.std()),
                "median": float(b_raw.median()),
                "min": float(b_raw.min()),
                "max": float(b_raw.max()),
            },
            "bot": {
                "mean": float(bot_raw.mean()),
                "std": float(bot_raw.std()),
                "median": float(bot_raw.median()),
                "min": float(bot_raw.min()),
                "max": float(bot_raw.max()),
            },
        }

    # -----------------------------------------------------------------------
    # Part 2: DNN Misclassified DoS Hulk Analysis (Item 3a)
    # -----------------------------------------------------------------------
    print("\n[3/4] Evaluating DNN DoS Hulk misclassifications...")
    class_to_idx = {name: idx for idx, name in enumerate(ALL_CLASSES)}
    hulk_idx = class_to_idx["DoS Hulk"]

    hulk_test_mask = test_df["label"] == "DoS Hulk"
    hulk_test_df = test_df[hulk_test_mask].reset_index(drop=True)
    x_hulk_test = hulk_test_df[feature_cols].to_numpy(dtype=np.float32)

    # 1. DNN Multiclass predictions
    dnn_mc_ckpt = torch.load(
        artifacts_dir / "dnn_multiclass.pt", map_location="cpu", weights_only=True
    )
    dnn_mc = PyTorchMLP(input_dim=len(feature_cols), num_classes=len(ALL_CLASSES))
    dnn_mc.load_state_dict(dnn_mc_ckpt)
    dnn_mc.eval()
    with torch.no_grad():
        mc_logits = dnn_mc(torch.from_numpy(x_hulk_test))
        mc_preds = torch.argmax(mc_logits, dim=1).numpy()

    # 2. DNN One-vs-All predictions
    ova_probs = []
    for cname in ALL_CLASSES:
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = artifacts_dir / "dnn_ova_models" / f"dnn_ova_{safe_name}.pt"
        ckpt = torch.load(m_path, map_location="cpu", weights_only=True)
        b_dnn = PyTorchMLP(input_dim=len(feature_cols), num_classes=1)
        b_dnn.load_state_dict(ckpt)
        b_dnn.eval()
        with torch.no_grad():
            prob = torch.sigmoid(b_dnn(torch.from_numpy(x_hulk_test)).squeeze(1)).numpy()
            ova_probs.append(prob)
    ova_preds = np.argmax(np.column_stack(ova_probs), axis=1)

    mc_miss_mask = mc_preds != hulk_idx
    ova_miss_mask = ova_preds != hulk_idx

    mc_miss_count = int(mc_miss_mask.sum())
    ova_miss_count = int(ova_miss_mask.sum())
    both_miss_count = int((mc_miss_mask & ova_miss_mask).sum())
    either_miss_count = int((mc_miss_mask | ova_miss_mask).sum())
    jaccard_overlap = (both_miss_count / either_miss_count) if either_miss_count > 0 else 1.0

    print(f"  DoS Hulk Test flows: {len(hulk_test_df):,}")
    print(
        f"  DNN Multiclass misses: {mc_miss_count:,} ({mc_miss_count/len(hulk_test_df)*100:.2f}%)"
    )
    print(
        f"  DNN One-vs-All misses: {ova_miss_count:,} ({ova_miss_count/len(hulk_test_df)*100:.2f}%)"
    )
    print(
        f"  Exact same flows missed by BOTH DNN models: {both_miss_count:,} / {either_miss_count:,}"
    )
    print(f"  Jaccard overlap between DNN Multiclass & OVA error sets: {jaccard_overlap*100:.2f}%")

    # -----------------------------------------------------------------------
    # Part 3: Feature Z-Scores Against Training Range (Item 3a)
    # -----------------------------------------------------------------------
    print(
        "\n[4/4] Computing feature z-scores for misclassified vs correctly classified Hulk flows..."
    )
    hulk_train_mask = train_df["label"] == "DoS Hulk"
    hulk_train_df = train_df[hulk_train_mask]

    train_means = hulk_train_df[feature_cols].mean()
    train_stds = hulk_train_df[feature_cols].std().replace(0.0, np.nan)

    # For misclassified Hulk flows
    hulk_miss_df = hulk_test_df[mc_miss_mask]
    miss_means = hulk_miss_df[feature_cols].mean()
    miss_zscores = (miss_means - train_means) / train_stds
    miss_zscores_clean = miss_zscores.dropna()

    # For correctly classified Hulk flows
    hulk_correct_df = hulk_test_df[~mc_miss_mask]
    correct_means = hulk_correct_df[feature_cols].mean()
    correct_zscores = (correct_means - train_means) / train_stds

    # Sort by absolute z-score on misclassified flows
    abs_miss_z = miss_zscores_clean.abs().sort_values(ascending=False)
    top15_features = abs_miss_z.index[:15].tolist()

    zscore_table = []
    for feat in top15_features:
        zscore_table.append(
            {
                "feature": feat,
                "abs_z_misclassified": float(abs_miss_z[feat]),
                "z_misclassified": float(miss_zscores[feat]),
                "z_correct": float(correct_zscores[feat]) if feat in correct_zscores else 0.0,
                "train_mean": float(train_means[feat]),
                "train_std": float(train_stds[feat]),
                "miss_mean": float(miss_means[feat]),
                "correct_mean": float(correct_means[feat]),
            }
        )

    out_data = {
        "bot_benign_comparison": {
            "benign_total": benign_total,
            "benign_zero_fwd_packets": zero_fwd_benign,
            "benign_zero_fwd_packets_pct": zero_fwd_benign_pct,
            "bot_total": bot_total,
            "bot_zero_fwd_packets": zero_fwd_bot,
            "bot_zero_fwd_packets_pct": zero_fwd_bot_pct,
            "distributions": dist_comparison,
            "raw_distributions": raw_dist_comparison,
        },
        "hulk_dnn_miss_analysis": {
            "total_hulk_test": len(hulk_test_df),
            "mc_miss_count": mc_miss_count,
            "ova_miss_count": ova_miss_count,
            "both_miss_count": both_miss_count,
            "either_miss_count": either_miss_count,
            "jaccard_overlap": jaccard_overlap,
            "top_zscore_features": zscore_table,
        },
    }

    out_file = artifacts_dir / "empirical_drift_evidence.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    # Register in manifest
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    sha = str(compute_file_sha256(out_file))
    manifest[out_file.name] = sha
    manifest[f"cic_ids2017/{out_file.name}"] = sha
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nEmpirical drift evidence successfully computed and saved to {out_file}!")


if __name__ == "__main__":
    main()
