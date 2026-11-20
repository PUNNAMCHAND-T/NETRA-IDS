"""Generate SHAP local and global explanations for Phase 1 (Task T1.3).

Reproduces figures from the reference paper:
- Multiclass global summary plots (RF and XGBoost).
- Beeswarm distribution plots for DoS, Probe, R2L, and U2R attacks.
- Local waterfall alert explanations for representative attack instances.
- Comparative feature importance plots: Multiclass vs One-vs-All on minority classes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from ids.data.nsl_kdd import (
    CLASS_NAMES,
    load_and_preprocess_nsl_kdd,
)
from ids.explain.shap_explainer import (
    TreeSHAPExplainer,
    plot_beeswarm,
    plot_global_summary_bar,
    plot_local_waterfall,
    plot_multiclass_vs_ova_comparison,
    save_shap_values,
)
from ids.models.tree_models import load_rf_model
from ids.utils.reproducibility import set_seed
from xgboost import XGBClassifier  # type: ignore[import-untyped]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAP figures for NSL-KDD models.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of stratified test samples for SHAP computation (default: 1000)",
    )
    args = parser.parse_args()

    seed = 42
    set_seed(seed)

    artifacts_dir = Path("artifacts/nsl_kdd")
    figures_dir = artifacts_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")

    print("=== T1.3: Generating SHAP Local and Global Explanations ===")

    # 1. Load preprocessed test dataset
    print("[1/5] Loading NSL-KDD test dataset...")
    dataset = load_and_preprocess_nsl_kdd(
        train_path="data/nsl_kdd/KDDTrain+.txt",
        test_path="data/nsl_kdd/KDDTest+.txt",
        scaler_type="standard",
        remove_cross_split_duplicates=True,
    )
    x_test = dataset.X_test
    y_test = dataset.y_test_multi
    feature_names = dataset.feature_names

    # Stratified sampling of test set for explanation computation
    rng = np.random.default_rng(seed)
    sampled_list: list[int] = []
    classes, counts = np.unique(y_test, return_counts=True)
    for c, count in zip(classes, counts, strict=False):
        c_idx = np.where(y_test == c)[0]
        n_c = max(10, int(args.sample_size * (count / len(y_test))))
        n_c = min(n_c, len(c_idx))
        chosen = rng.choice(c_idx, size=n_c, replace=False)
        sampled_list.extend(chosen)

    sampled_indices: np.ndarray = np.array(sampled_list, dtype=np.int64)
    x_sample = x_test[sampled_indices]
    y_sample = y_test[sampled_indices]
    print(f"Stratified sample shape for SHAP: {x_sample.shape}")

    # 2. Random Forest Multiclass Explanations
    print("[2/5] Explaining Random Forest (Multiclass)...")
    rf_multi_path = artifacts_dir / "rf_multiclass.joblib"
    rf_multi = load_rf_model(rf_multi_path, manifest_path=manifest_path)
    rf_explainer = TreeSHAPExplainer(rf_multi, feature_names)

    rf_shap = rf_explainer.explain(x_sample)
    rf_additivity_ok = rf_explainer.verify_additivity(x_sample, rf_shap)
    print(f"  RF Multiclass SHAP shape: {rf_shap.shape} (Additivity verified: {rf_additivity_ok})")

    save_shap_values(
        artifacts_dir / "shap_rf_multiclass.npz",
        rf_shap,
        feature_names,
        rf_explainer.get_expected_value(),
        manifest_path=manifest_path,
    )

    plot_global_summary_bar(
        rf_shap,
        feature_names,
        CLASS_NAMES,
        figures_dir / "fig1_shap_summary_rf_multiclass.png",
        title="Global Feature Importance — Random Forest Multiclass (NSL-KDD)",
    )

    # 3. XGBoost Multiclass Explanations
    print("[3/5] Explaining XGBoost (Multiclass)...")
    xgb_multi = XGBClassifier()
    xgb_multi.load_model(str(artifacts_dir / "xgb_multiclass.json"))
    xgb_explainer = TreeSHAPExplainer(xgb_multi, feature_names)

    xgb_shap = xgb_explainer.explain(x_sample)
    xgb_additivity_ok = xgb_explainer.verify_additivity(x_sample, xgb_shap)
    print(f"  XGBoost Multiclass SHAP shape: {xgb_shap.shape} (Additivity: {xgb_additivity_ok})")

    save_shap_values(
        artifacts_dir / "shap_xgb_multiclass.npz",
        xgb_shap,
        feature_names,
        xgb_explainer.get_expected_value(),
        manifest_path=manifest_path,
    )

    plot_global_summary_bar(
        xgb_shap,
        feature_names,
        CLASS_NAMES,
        figures_dir / "fig2_shap_summary_xgb_multiclass.png",
        title="Global Feature Importance — XGBoost Multiclass (NSL-KDD)",
    )

    # 4. One-vs-All Explanations & Comparisons for Minority Classes (R2L and U2R)
    print("[4/5] Explaining One-vs-All Ensembles & Comparing with Multiclass...")
    xgb_ova_models: dict[str, Any] = {}
    xgb_ova_shap_dict: dict[str, np.ndarray] = {}

    for cls_name in CLASS_NAMES:
        model_file = artifacts_dir / "xgb_ova" / f"xgb_ova_{cls_name}.json"
        clf = XGBClassifier()
        clf.load_model(str(model_file))
        xgb_ova_models[cls_name] = clf

        exp = TreeSHAPExplainer(clf, feature_names)
        s_val = exp.explain(x_sample)
        xgb_ova_shap_dict[cls_name] = s_val

        save_shap_values(
            artifacts_dir / f"shap_xgb_ova_{cls_name}.npz",
            s_val,
            feature_names,
            exp.get_expected_value(),
            manifest_path=manifest_path,
        )

    # Generate beeswarm plots for R2L (class idx 3) and U2R (class idx 4)
    r2l_idx = CLASS_NAMES.index("r2l")
    u2r_idx = CLASS_NAMES.index("u2r")

    plot_beeswarm(
        xgb_shap[:, :, r2l_idx],
        x_sample,
        feature_names,
        figures_dir / "fig3_shap_beeswarm_r2l_multiclass.png",
        title="SHAP Impact Distribution — R2L Attacks (XGBoost Multiclass)",
    )
    plot_beeswarm(
        xgb_shap[:, :, u2r_idx],
        x_sample,
        feature_names,
        figures_dir / "fig4_shap_beeswarm_u2r_multiclass.png",
        title="SHAP Impact Distribution — U2R Attacks (XGBoost Multiclass)",
    )

    plot_beeswarm(
        xgb_ova_shap_dict["r2l"],
        x_sample,
        feature_names,
        figures_dir / "fig5_shap_beeswarm_r2l_ova.png",
        title="SHAP Impact Distribution — R2L Attack (XGBoost One-vs-All)",
    )
    plot_beeswarm(
        xgb_ova_shap_dict["u2r"],
        x_sample,
        feature_names,
        figures_dir / "fig6_shap_beeswarm_u2r_ova.png",
        title="SHAP Impact Distribution — U2R Attack (XGBoost One-vs-All)",
    )

    # Generate comparison plots (Paper Figure 6/7 reproduction)
    plot_multiclass_vs_ova_comparison(
        multi_shap_class=xgb_shap[:, :, r2l_idx],
        ova_shap_class=xgb_ova_shap_dict["r2l"],
        feature_names=feature_names,
        class_name="r2l",
        out_path=figures_dir / "fig7_multiclass_vs_ova_r2l_comparison.png",
        top_k=10,
    )
    plot_multiclass_vs_ova_comparison(
        multi_shap_class=xgb_shap[:, :, u2r_idx],
        ova_shap_class=xgb_ova_shap_dict["u2r"],
        feature_names=feature_names,
        class_name="u2r",
        out_path=figures_dir / "fig8_multiclass_vs_ova_u2r_comparison.png",
        top_k=10,
    )

    # 5. Local Alert Explanations for each attack class
    print("[5/5] Generating Local Waterfall Plots for Representative Alerts...")
    for cls_name in ["dos", "probe", "r2l", "u2r"]:
        target_int = CLASS_NAMES.index(cls_name)
        # Find first true positive sample of this class in test set
        candidates = np.where(y_sample == target_int)[0]
        if len(candidates) > 0:
            sample_idx = candidates[0]
            sample_x = x_sample[sample_idx]
            sample_shap = xgb_shap[sample_idx, :, target_int]
            base_v = float(xgb_explainer.get_expected_value()[target_int])

            plot_local_waterfall(
                sample_shap=sample_shap,
                base_value=base_v,
                sample_features=sample_x,
                feature_names=feature_names,
                out_path=figures_dir / f"fig_{cls_name}_local_waterfall.png",
                title=f"Local Explanation for True {cls_name.upper()} Intrusion Alert",
            )

    print("\n==============================================")
    print("   ALL T1.3 SHAP FIGURES GENERATED & SAVED    ")
    print(f"   Destination: {figures_dir}")
    print("==============================================")


if __name__ == "__main__":
    main()
