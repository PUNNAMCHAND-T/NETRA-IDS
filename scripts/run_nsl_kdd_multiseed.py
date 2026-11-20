"""Multi-seed evaluation and uncertainty estimation on NSL-KDD (Task T1.6).

Runs seeds 42, 43, 44, 45, 46 for all 9 configurations:
1. Random Forest (Multiclass)
2. Random Forest (One-vs-All)
3. XGBoost (Multiclass)
4. XGBoost (One-vs-All)
5. PyTorch DNN (Multiclass) [with 10% stratified holdout validation early stopping]
6. PyTorch DNN (One-vs-All) [with 10% stratified holdout validation early stopping]
7. Linear SVM (OvR Multiclass)
8. Linear SVM (Crammer-Singer Multiclass)
9. Linear SVM (One-vs-All)

Computes:
- Mean +/- std across seeds for accuracy, macro F1, and per-class recall and F1.
- 1,000-sample bootstrap 95% confidence intervals for R2L and U2R recall.
- Evaluates on BOTH:
  - Cleaned test set (21,833 samples) = PRIMARY
  - Official unmodified KDDTest+ (22,544 samples) = SECONDARY (for paper comparison)
- Generates markdown tables via script per Rule H14.
- Measures peak RAM via tracemalloc.
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from ids.data.nsl_kdd import (
    ATTACK_MAPPING,
    CATEGORICAL_FEATURES,
    CLASS_NAMES,
    CLASS_TO_INT,
    COLUMN_NAMES,
    NUMERICAL_FEATURES,
    load_and_preprocess_nsl_kdd,
)
from ids.metrics.evaluation import evaluate_predictions
from ids.models.dnn import train_dnn_multiclass, train_dnn_ova
from ids.models.svm import (
    train_svm_crammer_singer,
    train_svm_ova,
    train_svm_ovr,
)
from ids.models.tree_models import (
    train_rf_multiclass,
    train_rf_ova,
    train_xgb_multiclass,
    train_xgb_ova,
)
from ids.utils.reproducibility import set_seed


def compute_bootstrap_recall_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_class_idx: int,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and 1,000-sample bootstrap 95% CI for class recall.

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)

    # Point estimate
    pos_mask = y_true == target_class_idx
    denom = np.sum(pos_mask)
    if denom == 0:
        return 0.0, 0.0, 0.0
    point_est = float(np.sum((y_pred == target_class_idx) & pos_mask) / denom)

    # Bootstrap sampling
    boot_recalls = np.empty(n_bootstraps, dtype=np.float64)
    for i in range(n_bootstraps):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        b_true = y_true[boot_idx]
        b_pred = y_pred[boot_idx]
        b_mask = b_true == target_class_idx
        b_denom = np.sum(b_mask)
        if b_denom > 0:
            boot_recalls[i] = np.sum((b_pred == target_class_idx) & b_mask) / b_denom
        else:
            boot_recalls[i] = 0.0

    ci_lower = float(np.percentile(boot_recalls, 2.5))
    ci_upper = float(np.percentile(boot_recalls, 97.5))
    return point_est, ci_lower, ci_upper


def main() -> None:
    tracemalloc.start()
    start_time = time.time()

    print("=============================================================")
    print("    TASK T1.6: MULTI-SEED & UNCERTAINTY ESTIMATION (NSL-KDD) ")
    print("=============================================================")

    parser = argparse.ArgumentParser(description="Multi-seed evaluation on NSL-KDD")
    all_model_names = [
        "RF (Multiclass)",
        "RF (One-vs-All)",
        "XGBoost (Multiclass)",
        "XGBoost (One-vs-All)",
        "DNN (Multiclass)",
        "DNN (One-vs-All)",
        "Linear SVM (OvR)",
        "Linear SVM (Crammer-Singer)",
        "Linear SVM (One-vs-All)",
    ]
    parser.add_argument(
        "--models",
        nargs="+",
        default=all_model_names,
        help="Subset of models to train and evaluate",
    )
    args = parser.parse_args()
    selected_models = set(args.models)

    seeds = [42, 43, 44, 45, 46]
    config_path = Path("configs/nsl_kdd_models.yaml")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_cfg = config.get("data", {})
    train_path = Path(data_cfg.get("train_path", "data/nsl_kdd/KDDTrain+.txt"))
    test_path = Path(data_cfg.get("test_path", "data/nsl_kdd/KDDTest+.txt"))
    scaler_type = str(data_cfg.get("scaler_type", "standard"))

    artifacts_dir = Path("artifacts/nsl_kdd")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rf_cfg = config.get("random_forest", {})
    xgb_cfg = config.get("xgboost", {})
    dnn_cfg = config.get("dnn", {})
    svm_cfg = config.get("svm", {})

    active_models = [m for m in all_model_names if m in selected_models]

    # Structure to hold metrics: split -> model_name -> metric -> list of values across seeds
    results: dict[str, dict[str, dict[str, list[float]]]] = {
        "cleaned": {m: {} for m in active_models},
        "unmodified": {m: {} for m in active_models},
    }

    # Bootstrap CIs for R2L and U2R per seed
    bootstrap_results: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        "cleaned": {m: {"r2l": [], "u2r": []} for m in active_models},
        "unmodified": {m: {"r2l": [], "u2r": []} for m in active_models},
    }

    # Prepare raw unmodified test set once
    raw_test_df = pd.read_csv(test_path, names=COLUMN_NAMES, header=None)
    raw_test_df["class"] = raw_test_df["label"].map(ATTACK_MAPPING)
    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    y_test_unmod = np.array([CLASS_TO_INT[c] for c in raw_test_df["class"]], dtype=np.int64)

    for seed in seeds:
        print(f"\n==================== RUNNING SEED {seed} ====================")
        set_seed(seed)

        # Load and preprocess with 10% stratified holdout validation
        dataset = load_and_preprocess_nsl_kdd(
            train_path=train_path,
            test_path=test_path,
            scaler_type=scaler_type,
            remove_cross_split_duplicates=True,
            val_size=0.10,
            val_seed=seed,
        )

        x_train = dataset.X_train
        y_train = dataset.y_train_multi
        x_val = dataset.X_val
        y_val = dataset.y_val_multi
        y_train_ova = dataset.y_train_ova
        y_val_ova = dataset.y_val_ova

        x_test_clean = dataset.X_test
        y_test_clean = dataset.y_test_multi

        # Transform unmodified test set with seed's fitted scaler
        x_test_unmod = dataset.preprocessor.transform(raw_test_df[feature_cols])

        trained_models: list[tuple[str, Any]] = []

        # 1. Random Forest (Multiclass)
        if "RF (Multiclass)" in selected_models:
            print(f"[{seed}] Training Random Forest (Multiclass)...")
            rf_m = train_rf_multiclass(
                x_train=x_train,
                y_train=y_train,
                n_estimators=int(rf_cfg.get("n_estimators", 100)),
                max_depth=int(rf_cfg.get("max_depth", 20)),
                min_samples_split=int(rf_cfg.get("min_samples_split", 5)),
                class_weight=str(rf_cfg.get("class_weight", "balanced")),
                random_state=seed,
                n_jobs=int(rf_cfg.get("n_jobs", -1)),
            )
            trained_models.append(("RF (Multiclass)", rf_m))

        # 2. Random Forest (One-vs-All)
        if "RF (One-vs-All)" in selected_models:
            print(f"[{seed}] Training Random Forest (One-vs-All)...")
            rf_ova = train_rf_ova(
                x_train=x_train,
                y_train_ova=y_train_ova,
                class_names=CLASS_NAMES,
                n_estimators=int(rf_cfg.get("n_estimators", 100)),
                max_depth=int(rf_cfg.get("max_depth", 20)),
                min_samples_split=int(rf_cfg.get("min_samples_split", 5)),
                class_weight=str(rf_cfg.get("class_weight", "balanced")),
                random_state=seed,
                n_jobs=int(rf_cfg.get("n_jobs", -1)),
            )
            trained_models.append(("RF (One-vs-All)", rf_ova))

        # 3. XGBoost (Multiclass)
        if "XGBoost (Multiclass)" in selected_models:
            print(f"[{seed}] Training XGBoost (Multiclass)...")
            xgb_m = train_xgb_multiclass(
                x_train=x_train,
                y_train=y_train,
                n_estimators=int(xgb_cfg.get("n_estimators", 100)),
                max_depth=int(xgb_cfg.get("max_depth", 6)),
                learning_rate=float(xgb_cfg.get("learning_rate", 0.1)),
                subsample=float(xgb_cfg.get("subsample", 0.8)),
                colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
                tree_method=str(xgb_cfg.get("tree_method", "hist")),
                random_state=seed,
                n_jobs=int(xgb_cfg.get("n_jobs", -1)),
            )
            trained_models.append(("XGBoost (Multiclass)", xgb_m))

        # 4. XGBoost (One-vs-All)
        if "XGBoost (One-vs-All)" in selected_models:
            print(f"[{seed}] Training XGBoost (One-vs-All)...")
            xgb_ova = train_xgb_ova(
                x_train=x_train,
                y_train_ova=y_train_ova,
                class_names=CLASS_NAMES,
                n_estimators=int(xgb_cfg.get("n_estimators", 100)),
                max_depth=int(xgb_cfg.get("max_depth", 6)),
                learning_rate=float(xgb_cfg.get("learning_rate", 0.1)),
                subsample=float(xgb_cfg.get("subsample", 0.8)),
                colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
                tree_method=str(xgb_cfg.get("tree_method", "hist")),
                random_state=seed,
                n_jobs=int(xgb_cfg.get("n_jobs", -1)),
            )
            trained_models.append(("XGBoost (One-vs-All)", xgb_ova))

        # 5. DNN (Multiclass)
        if "DNN (Multiclass)" in selected_models:
            print(f"[{seed}] Training DNN (Multiclass)...")
            dnn_m = train_dnn_multiclass(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                hidden_dims=list(dnn_cfg.get("hidden_dims", [128, 64, 32])),
                dropout=float(dnn_cfg.get("dropout", 0.2)),
                learning_rate=float(dnn_cfg.get("learning_rate", 0.001)),
                weight_decay=float(dnn_cfg.get("weight_decay", 1e-4)),
                batch_size=int(dnn_cfg.get("batch_size", 256)),
                epochs=int(dnn_cfg.get("epochs", 25)),
                early_stopping_patience=int(dnn_cfg.get("early_stopping_patience", 5)),
                seed=seed,
            )
            trained_models.append(("DNN (Multiclass)", dnn_m))

        # 6. DNN (One-vs-All)
        if "DNN (One-vs-All)" in selected_models:
            print(f"[{seed}] Training DNN (One-vs-All)...")
            dnn_ova = train_dnn_ova(
                x_train=x_train,
                y_train_ova=y_train_ova,
                class_names=CLASS_NAMES,
                x_val=x_val,
                y_val_ova=y_val_ova,
                hidden_dims=list(dnn_cfg.get("hidden_dims", [128, 64, 32])),
                dropout=float(dnn_cfg.get("dropout", 0.2)),
                learning_rate=float(dnn_cfg.get("learning_rate", 0.001)),
                weight_decay=float(dnn_cfg.get("weight_decay", 1e-4)),
                batch_size=int(dnn_cfg.get("batch_size", 256)),
                epochs=int(dnn_cfg.get("epochs", 25)),
                early_stopping_patience=int(dnn_cfg.get("early_stopping_patience", 5)),
                seed=seed,
            )
            trained_models.append(("DNN (One-vs-All)", dnn_ova))

        # 7. Linear SVM (OvR)
        if "Linear SVM (OvR)" in selected_models:
            print(f"[{seed}] Training Linear SVM (OvR)...")
            svm_ovr = train_svm_ovr(
                x_train=x_train,
                y_train=y_train,
                c=float(svm_cfg.get("c", 1.0)),
                max_iter=int(svm_cfg.get("max_iter", 2000)),
                seed=seed,
            )
            trained_models.append(("Linear SVM (OvR)", svm_ovr))

        # 8. Linear SVM (Crammer-Singer)
        if "Linear SVM (Crammer-Singer)" in selected_models:
            print(f"[{seed}] Training Linear SVM (Crammer-Singer)...")
            svm_cs, cs_converged, cs_time = train_svm_crammer_singer(
                x_train=x_train,
                y_train=y_train,
                c=float(svm_cfg.get("c", 1.0)),
                max_iter=int(svm_cfg.get("max_iter", 2000)),
                seed=seed,
                timeout_seconds=600.0,
            )
            if not cs_converged or svm_cs is None:
                raise RuntimeError(f"Crammer-Singer SVM failed to converge for seed {seed}!")
            print(f"[{seed}] Crammer-Singer converged in {cs_time:.2f}s")
            trained_models.append(("Linear SVM (Crammer-Singer)", svm_cs))

        # 9. Linear SVM (One-vs-All)
        if "Linear SVM (One-vs-All)" in selected_models:
            print(f"[{seed}] Training Linear SVM (One-vs-All)...")
            svm_ova = train_svm_ova(
                x_train=x_train,
                y_train_ova=y_train_ova,
                class_names=CLASS_NAMES,
                c=float(svm_cfg.get("c", 1.0)),
                max_iter=int(svm_cfg.get("max_iter", 2000)),
                seed=seed,
            )
            trained_models.append(("Linear SVM (One-vs-All)", svm_ova))

        # Evaluate all models on both test sets
        for model_label, model_obj in trained_models:
            # Cleaned test set
            preds_clean = model_obj.predict(x_test_clean)
            met_clean = evaluate_predictions(y_test_clean, preds_clean, CLASS_NAMES)

            # Unmodified test set
            preds_unmod = model_obj.predict(x_test_unmod)
            met_unmod = evaluate_predictions(y_test_unmod, preds_unmod, CLASS_NAMES)

            # Record standard metrics
            for split_key, met_obj in [("cleaned", met_clean), ("unmodified", met_unmod)]:
                m_dict = results[split_key][model_label]
                m_dict.setdefault("accuracy", []).append(met_obj.accuracy)
                m_dict.setdefault("macro_f1", []).append(met_obj.macro_f1)
                m_dict.setdefault("weighted_f1", []).append(met_obj.weighted_f1)

                for c_name in CLASS_NAMES:
                    c_stats = met_obj.per_class_metrics[c_name]
                    m_dict.setdefault(f"{c_name}_recall", []).append(c_stats["recall"])
                    m_dict.setdefault(f"{c_name}_f1", []).append(c_stats["f1-score"])

            # Compute bootstrap 95% CIs for R2L (idx 3) and U2R (idx 4)
            # On cleaned test set
            r2l_pe_c, r2l_lo_c, r2l_hi_c = compute_bootstrap_recall_ci(
                y_test_clean, preds_clean, target_class_idx=3, n_bootstraps=1000, seed=seed
            )
            u2r_pe_c, u2r_lo_c, u2r_hi_c = compute_bootstrap_recall_ci(
                y_test_clean, preds_clean, target_class_idx=4, n_bootstraps=1000, seed=seed
            )
            bootstrap_results["cleaned"][model_label]["r2l"].append(
                {"seed": seed, "point": r2l_pe_c, "ci_lower": r2l_lo_c, "ci_upper": r2l_hi_c}
            )
            bootstrap_results["cleaned"][model_label]["u2r"].append(
                {"seed": seed, "point": u2r_pe_c, "ci_lower": u2r_lo_c, "ci_upper": u2r_hi_c}
            )

            # On unmodified test set
            r2l_pe_u, r2l_lo_u, r2l_hi_u = compute_bootstrap_recall_ci(
                y_test_unmod, preds_unmod, target_class_idx=3, n_bootstraps=1000, seed=seed
            )
            u2r_pe_u, u2r_lo_u, u2r_hi_u = compute_bootstrap_recall_ci(
                y_test_unmod, preds_unmod, target_class_idx=4, n_bootstraps=1000, seed=seed
            )
            bootstrap_results["unmodified"][model_label]["r2l"].append(
                {"seed": seed, "point": r2l_pe_u, "ci_lower": r2l_lo_u, "ci_upper": r2l_hi_u}
            )
            bootstrap_results["unmodified"][model_label]["u2r"].append(
                {"seed": seed, "point": u2r_pe_u, "ci_lower": u2r_lo_u, "ci_upper": u2r_hi_u}
            )

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_elapsed = time.time() - start_time

    print("\n=============================================================")
    print("           MULTI-SEED RUNS COMPLETE ACROSS ALL SEEDS        ")
    print("=============================================================")
    print(f"Total duration:  {total_elapsed:.2f} seconds ({total_elapsed / 60:.1f} minutes)")
    print(f"Peak memory:     {peak / (1024 * 1024):.2f} MB")

    out_file = artifacts_dir / "multiseed_results.json"
    if out_file.exists():
        with out_file.open("r", encoding="utf-8") as f:
            output_payload = json.load(f)
    else:
        output_payload = {
            "seeds": seeds,
            "performance": {"duration_seconds": 0.0, "peak_memory_mb": 0.0},
            "summary": {"cleaned": {}, "unmodified": {}},
            "bootstrap": {"cleaned": {}, "unmodified": {}},
        }

    # Aggregate mean +/- std across seeds for active models
    for split in ["cleaned", "unmodified"]:
        for m_name in active_models:
            if m_name not in output_payload["summary"][split]:
                output_payload["summary"][split][m_name] = {}
            for met_name, vals in results[split][m_name].items():
                arr = np.array(vals)
                output_payload["summary"][split][m_name][met_name] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)),
                    "raw": [float(x) for x in arr],
                }
            if m_name not in output_payload["bootstrap"][split]:
                output_payload["bootstrap"][split][m_name] = {}
            output_payload["bootstrap"][split][m_name]["r2l"] = bootstrap_results[split][m_name][
                "r2l"
            ]
            output_payload["bootstrap"][split][m_name]["u2r"] = bootstrap_results[split][m_name][
                "u2r"
            ]

    output_payload["performance"]["duration_seconds"] = (
        output_payload["performance"].get("duration_seconds", 0.0) + total_elapsed
    )
    output_payload["performance"]["peak_memory_mb"] = max(
        output_payload["performance"].get("peak_memory_mb", 0.0), peak / (1024 * 1024)
    )

    with out_file.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nMulti-seed raw results saved to {out_file}")


if __name__ == "__main__":
    main()
