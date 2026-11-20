"""Recompute NSL-KDD TreeSHAP feature importance using relative shares (Review Item 4).

Computes feature share:
    share_i = mean(|SHAP|_i) / sum_j(mean(|SHAP|_j))
and feature rank for Multiclass vs One-vs-All on R2L (500 flows) and U2R (67 flows).
Regenerates artifacts/nsl_kdd/shap_top_features.md and shap_top_features.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import shap
from ids.data.nsl_kdd import load_and_preprocess_nsl_kdd
from ids.models.tree_models import load_xgb_model
from ids.utils.reproducibility import compute_file_sha256, set_seed

TARGET_FEATURES = ["hot", "num_failed_logins", "is_guest_login", "root_shell"]


def get_relative_share_rankings(
    shap_matrix: np.ndarray, feature_names: list[str]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute mean |SHAP|, relative feature share, and ranks."""
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    total_attribution = float(np.sum(mean_abs))
    shares = mean_abs / total_attribution if total_attribution > 0 else np.zeros_like(mean_abs)

    sorted_indices = np.argsort(-shares)

    rankings: list[dict[str, Any]] = []
    lookup: dict[str, dict[str, Any]] = {}
    for rank, idx in enumerate(sorted_indices, start=1):
        feat = feature_names[idx]
        item = {
            "rank": rank,
            "feature": feat,
            "mean_abs_shap": float(mean_abs[idx]),
            "feature_share": float(shares[idx]),
            "feature_share_pct": float(shares[idx] * 100),
        }
        rankings.append(item)
        lookup[feat] = item

    return rankings, lookup


def generate_relative_share_markdown(
    r2l_mc_top: list[dict[str, Any]],
    r2l_ova_top: list[dict[str, Any]],
    u2r_mc_top: list[dict[str, Any]],
    u2r_ova_top: list[dict[str, Any]],
    target_analysis: dict[str, Any],
    r2l_sample_size: int,
    u2r_sample_size: int,
    output_path: Path,
) -> None:
    lines = [
        "# NSL-KDD TreeSHAP Top Features: Relative Share & Rank Analysis (Review Item 4)",
        "",
        "## Methodology: Scale Normalization via Relative Attribution Share",
        "Because Multiclass and One-vs-All models operate on different objective functions "
        "and scales",
        "(multiclass softmax logit margins vs binary logistic log-odds), direct percentage "
        "comparisons",
        "of raw mean |SHAP| values are mathematically invalid. Here, feature importance is "
        "normalized",
        "as a **relative attribution share**:",
        "",
        r"$$\text{Feature Share}_i = \frac{\text{mean}(|\text{SHAP}|_i)}"
        r"{\sum_j \text{mean}(|\text{SHAP}|_j)}$$",
        "",
        "## Evaluation Protocol & Sample Sizes",
        f"- **R2L Sample Size**: Exactly **{r2l_sample_size} random test flows** (seed 42).",
        f"- **U2R Sample Size**: **All {u2r_sample_size} U2R test flows** in cleaned test set.",
        "- **Dataset**: NSL-KDD (Cleaned test set, 21,833 samples; no duplicate leakage).",
        "",
        "## 1. R2L Attack Class: Top 10 Features by Relative Attribution Share",
        "",
        "| Rank | Multiclass Feature | MC Share (%) | MC Mean |SHAP| | "
        "One-vs-All Feature | OVA Share (%) | OVA Mean |SHAP| |",
        "|---|---|---|---|---|---|---|",
    ]

    for i in range(10):
        mc = r2l_mc_top[i]
        ova = r2l_ova_top[i]
        lines.append(
            f"| {i+1} | `{mc['feature']}` | {mc['feature_share_pct']:.2f}% | "
            f"{mc['mean_abs_shap']:.4f} | `{ova['feature']}` | "
            f"{ova['feature_share_pct']:.2f}% | {ova['mean_abs_shap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. U2R Attack Class: Top 10 Features by Relative Attribution Share",
            "",
            "| Rank | Multiclass Feature | MC Share (%) | MC Mean |SHAP| | "
            "One-vs-All Feature | OVA Share (%) | OVA Mean |SHAP| |",
            "|---|---|---|---|---|---|---|",
        ]
    )

    for i in range(10):
        mc = u2r_mc_top[i]
        ova = u2r_ova_top[i]
        lines.append(
            f"| {i+1} | `{mc['feature']}` | {mc['feature_share_pct']:.2f}% | "
            f"{mc['mean_abs_shap']:.4f} | `{ova['feature']}` | "
            f"{ova['feature_share_pct']:.2f}% | {ova['mean_abs_shap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Targeted Indicator Features Analysis (Multiclass vs One-vs-All)",
            "",
            "| Class | Feature Name | MC Rank | MC Share (%) | OVA Rank | "
            "OVA Share (%) | Rank Shift | Share Ratio (OVA/MC) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for cls_name in ["r2l", "u2r"]:
        for feat in TARGET_FEATURES:
            d = target_analysis[cls_name][feat]
            mc_rank = d["multiclass"]["rank"]
            mc_share = d["multiclass"]["feature_share_pct"]
            ova_rank = d["one_vs_all"]["rank"]
            ova_share = d["one_vs_all"]["feature_share_pct"]

            rank_shift = "STABLE"
            if ova_rank < mc_rank:
                rank_shift = f"UP (#{mc_rank} -> #{ova_rank})"
            elif ova_rank > mc_rank:
                rank_shift = f"DOWN (#{mc_rank} -> #{ova_rank})"

            ratio_str = f"{ova_share / mc_share:.2f}x" if mc_share > 0 else "N/A"

            lines.append(
                f"| {cls_name.upper()} | `{feat}` | #{mc_rank} | {mc_share:.2f}% | "
                f"#{ova_rank} | {ova_share:.2f}% | **{rank_shift}** | {ratio_str} |"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    set_seed(42)
    artifacts_dir = Path("artifacts/nsl_kdd")
    manifest_path = Path("artifacts/manifest.json")

    print("[1/4] Loading NSL-KDD test dataset...")
    dataset = load_and_preprocess_nsl_kdd(
        train_path="data/nsl_kdd/KDDTrain+.txt",
        test_path="data/nsl_kdd/KDDTest+.txt",
        scaler_type="standard",
        remove_cross_split_duplicates=True,
    )
    x_test = dataset.X_test
    y_test = dataset.y_test_multi
    feat_names = dataset.feature_names

    # All 67 U2R test flows
    u2r_idx = np.where(y_test == 4)[0]
    x_u2r = x_test[u2r_idx]

    # 500 random R2L test flows
    rng = np.random.default_rng(42)
    r2l_all_idx = np.where(y_test == 3)[0]
    chosen_r2l_idx = rng.choice(r2l_all_idx, size=500, replace=False)
    x_r2l = x_test[chosen_r2l_idx]

    print("[2/4] Loading saved XGBoost models...")
    xgb_mc = load_xgb_model(artifacts_dir / "xgb_multiclass.json", manifest_path=manifest_path)
    xgb_ova_r2l = load_xgb_model(
        artifacts_dir / "xgb_ova" / "xgb_ova_r2l.json", manifest_path=manifest_path
    )
    xgb_ova_u2r = load_xgb_model(
        artifacts_dir / "xgb_ova" / "xgb_ova_u2r.json", manifest_path=manifest_path
    )

    print("[3/4] Computing TreeSHAP attributions...")
    mc_explainer = shap.TreeExplainer(xgb_mc)
    r2l_ova_explainer = shap.TreeExplainer(xgb_ova_r2l)
    u2r_ova_explainer = shap.TreeExplainer(xgb_ova_u2r)

    mc_r2l_raw = mc_explainer.shap_values(x_r2l)  # shape (500, n_feat, 5)
    mc_r2l_shap = mc_r2l_raw[:, :, 3]

    mc_u2r_raw = mc_explainer.shap_values(x_u2r)  # shape (67, n_feat, 5)
    mc_u2r_shap = mc_u2r_raw[:, :, 4]

    ova_r2l_shap = r2l_ova_explainer.shap_values(x_r2l)  # shape (500, n_feat)
    ova_u2r_shap = u2r_ova_explainer.shap_values(x_u2r)  # shape (67, n_feat)

    print("[4/4] Extracting relative shares and ranks...")
    r2l_mc_top, r2l_mc_lookup = get_relative_share_rankings(mc_r2l_shap, feat_names)
    r2l_ova_top, r2l_ova_lookup = get_relative_share_rankings(ova_r2l_shap, feat_names)

    u2r_mc_top, u2r_mc_lookup = get_relative_share_rankings(mc_u2r_shap, feat_names)
    u2r_ova_top, u2r_ova_lookup = get_relative_share_rankings(ova_u2r_shap, feat_names)

    targeted_analysis = {
        "r2l": {
            feat: {
                "multiclass": r2l_mc_lookup.get(feat, {"rank": -1, "feature_share_pct": 0.0}),
                "one_vs_all": r2l_ova_lookup.get(feat, {"rank": -1, "feature_share_pct": 0.0}),
            }
            for feat in TARGET_FEATURES
        },
        "u2r": {
            feat: {
                "multiclass": u2r_mc_lookup.get(feat, {"rank": -1, "feature_share_pct": 0.0}),
                "one_vs_all": u2r_ova_lookup.get(feat, {"rank": -1, "feature_share_pct": 0.0}),
            }
            for feat in TARGET_FEATURES
        },
    }

    # Save artifacts
    json_path = artifacts_dir / "shap_top_features.json"
    md_path = artifacts_dir / "shap_top_features.md"

    output_data = {
        "sample_sizes": {"r2l": 500, "u2r": 67},
        "normalization": "feature_share = mean(|SHAP|_i) / sum_j(mean(|SHAP|_j))",
        "r2l": {"multiclass_top10": r2l_mc_top[:10], "one_vs_all_top10": r2l_ova_top[:10]},
        "u2r": {"multiclass_top10": u2r_mc_top[:10], "one_vs_all_top10": u2r_ova_top[:10]},
        "targeted_features": targeted_analysis,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    generate_relative_share_markdown(
        r2l_mc_top[:10],
        r2l_ova_top[:10],
        u2r_mc_top[:10],
        u2r_ova_top[:10],
        targeted_analysis,
        500,
        67,
        md_path,
    )

    # Register in manifest
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest[json_path.name] = str(compute_file_sha256(json_path))
    manifest[f"nsl_kdd/{json_path.name}"] = str(compute_file_sha256(json_path))
    manifest[md_path.name] = str(compute_file_sha256(md_path))
    manifest[f"nsl_kdd/{md_path.name}"] = str(compute_file_sha256(md_path))
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("NSL-KDD TreeSHAP relative shares computed and registered successfully!")


if __name__ == "__main__":
    main()
