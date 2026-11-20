"""Retrain PyTorch DNN models with stratified 10% validation early stopping (Condition 1).

Measures peak memory via tracemalloc/psutil, enforces Rule H11 (scaler fit on 90% train only),
evaluates on both Cleaned (21,833) and Official Unmodified (22,544) test sets,
updates model artifacts and manifest.json SHA-256, and logs runs E-008 and E-009.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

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
from ids.utils.reproducibility import ExperimentLogger, set_seed


def main() -> None:
    tracemalloc.start()
    start_time = time.time()

    print("=============================================================")
    print("  RETRAINING PYTORCH DNN WITH 10% STRATIFIED VALIDATION SET  ")
    print("=============================================================")

    config_path = Path("configs/nsl_kdd_models.yaml")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config.get("data", {})
    train_path = Path(data_cfg.get("train_path", "data/nsl_kdd/KDDTrain+.txt"))
    test_path = Path(data_cfg.get("test_path", "data/nsl_kdd/KDDTest+.txt"))
    scaler_type = str(data_cfg.get("scaler_type", "standard"))

    artifacts_dir = Path("artifacts/nsl_kdd")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    experiments_file = Path("docs/EXPERIMENTS.md")
    logger = ExperimentLogger(experiments_file)

    # 1. Load data with 10% stratified validation split
    print("\n--- 1. Loading data with 10% stratified validation split ---")
    dataset = load_and_preprocess_nsl_kdd(
        train_path=train_path,
        test_path=test_path,
        scaler_type=scaler_type,
        remove_cross_split_duplicates=True,
        val_size=0.10,
        val_seed=42,
        save_preprocessor_path=artifacts_dir / "preprocessor.joblib",
        manifest_path=manifest_path,
    )

    assert dataset.X_val is not None
    assert dataset.y_val_multi is not None
    assert dataset.y_val_ova is not None

    x_train = dataset.X_train
    y_train = dataset.y_train_multi
    x_val = dataset.X_val
    y_val = dataset.y_val_multi

    x_test_clean = dataset.X_test
    y_test_clean = dataset.y_test_multi

    print(f"X_train shape: {x_train.shape} (90% training fold)")
    print(f"X_val shape:   {x_val.shape} (10% holdout validation fold)")
    print(f"X_test shape:  {x_test_clean.shape} (Cleaned test set, 654 duplicates removed)")

    # Also prepare unmodified official KDDTest+
    raw_test_df = pd.read_csv(test_path, names=COLUMN_NAMES, header=None)
    raw_test_df["class"] = raw_test_df["label"].map(ATTACK_MAPPING)
    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    x_test_unmod = dataset.preprocessor.transform(raw_test_df[feature_cols])
    y_test_unmod = np.array(
        [CLASS_TO_INT[c] for c in raw_test_df["class"]],
        dtype=np.int64,
    )
    print(f"X_test_unmod shape: {x_test_unmod.shape} (Official unmodified KDDTest+)")

    current, peak = tracemalloc.get_traced_memory()
    curr_mb = current / (1024 * 1024)
    peak_mb = peak / (1024 * 1024)
    print(f"Memory after data prep: current={curr_mb:.2f} MB, peak={peak_mb:.2f} MB")

    dataset_tag = f"NSL-KDD ({dataset.cleaning_report.train_file_sha256[:8]})"
    dnn_cfg = config.get("dnn", {})
    hidden_dims = list(dnn_cfg.get("hidden_dims", [128, 64, 32]))
    dropout = float(dnn_cfg.get("dropout", 0.2))
    lr = float(dnn_cfg.get("learning_rate", 0.001))
    weight_decay = float(dnn_cfg.get("weight_decay", 1e-4))
    batch_size = int(dnn_cfg.get("batch_size", 256))
    epochs = int(dnn_cfg.get("epochs", 25))
    early_stopping_patience = int(dnn_cfg.get("early_stopping_patience", 5))

    # --- 2. Retrain DNN Multiclass ---
    print("\n--- 2. Retraining DNN (Multiclass) with Val Early Stopping ---")
    dnn_multi = train_dnn_multiclass(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        hidden_dims=hidden_dims,
        dropout=dropout,
        learning_rate=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
    )
    dnn_multi.save(artifacts_dir / "dnn_multiclass.pt", manifest_path=manifest_path)

    # Evaluate on Cleaned Test Set
    pred_clean_m = dnn_multi.predict(x_test_clean)
    metrics_clean_m = evaluate_predictions(y_test_clean, pred_clean_m, CLASS_NAMES)
    metrics_clean_m.save_json(artifacts_dir / "metrics_dnn_multiclass.json")

    # Evaluate on Unmodified Test Set
    pred_unmod_m = dnn_multi.predict(x_test_unmod)
    metrics_unmod_m = evaluate_predictions(y_test_unmod, pred_unmod_m, CLASS_NAMES)

    print("DNN Multiclass (Cleaned Test Set):")
    print(metrics_clean_m.to_markdown_table())
    print(f"Accuracy: {metrics_clean_m.accuracy:.4f}, Macro F1: {metrics_clean_m.macro_f1:.4f}")
    print(
        f"Official Unmodified Test Set Accuracy: {metrics_unmod_m.accuracy:.4f}, "
        f"Macro F1: {metrics_unmod_m.macro_f1:.4f}"
    )

    logger.log(
        task="T1.2",
        dataset=dataset_tag,
        model="DNN (Multiclass) [Val Early Stopping]",
        explainer="none",
        seed=seed,
        config_path=str(config_path),
        key_metrics={
            "acc": round(metrics_clean_m.accuracy, 4),
            "macro_f1": round(metrics_clean_m.macro_f1, 4),
            "weighted_f1": round(metrics_clean_m.weighted_f1, 4),
            "unmod_acc": round(metrics_unmod_m.accuracy, 4),
        },
        artifact_path=str(artifacts_dir / "metrics_dnn_multiclass.json"),
        notes="PyTorch MLP 5-class baseline on NSL-KDD with 10% stratified val early stopping",
    )

    current, peak = tracemalloc.get_traced_memory()
    c_mb = current / (1024 * 1024)
    p_mb = peak / (1024 * 1024)
    print(f"Memory after DNN Multiclass: current={c_mb:.2f} MB, peak={p_mb:.2f} MB")

    # --- 3. Retrain DNN One-vs-All ---
    print("\n--- 3. Retraining DNN (One-vs-All) with Val Early Stopping ---")
    dnn_ova = train_dnn_ova(
        x_train=x_train,
        y_train_ova=dataset.y_train_ova,
        class_names=CLASS_NAMES,
        x_val=x_val,
        y_val_ova=dataset.y_val_ova,
        hidden_dims=hidden_dims,
        dropout=dropout,
        learning_rate=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
    )
    dnn_ova_dir = artifacts_dir / "dnn_ova"
    dnn_ova_dir.mkdir(parents=True, exist_ok=True)
    for cls_name, submodel in dnn_ova.models.items():
        submodel.save(dnn_ova_dir / f"dnn_ova_{cls_name}.pt", manifest_path=manifest_path)

    # Evaluate on Cleaned Test Set
    pred_clean_ova = dnn_ova.predict(x_test_clean)
    metrics_clean_ova = evaluate_predictions(y_test_clean, pred_clean_ova, CLASS_NAMES)
    metrics_clean_ova.save_json(artifacts_dir / "metrics_dnn_ova.json")

    # Evaluate on Unmodified Test Set
    pred_unmod_ova = dnn_ova.predict(x_test_unmod)
    metrics_unmod_ova = evaluate_predictions(y_test_unmod, pred_unmod_ova, CLASS_NAMES)

    print("DNN One-vs-All (Cleaned Test Set):")
    print(metrics_clean_ova.to_markdown_table())
    print(f"Accuracy: {metrics_clean_ova.accuracy:.4f}, Macro F1: {metrics_clean_ova.macro_f1:.4f}")
    print(
        f"Official Unmodified Test Set Accuracy: {metrics_unmod_ova.accuracy:.4f}, "
        f"Macro F1: {metrics_unmod_ova.macro_f1:.4f}"
    )

    logger.log(
        task="T1.2",
        dataset=dataset_tag,
        model="DNN (One-vs-All) [Val Early Stopping]",
        explainer="none",
        seed=seed,
        config_path=str(config_path),
        key_metrics={
            "acc": round(metrics_clean_ova.accuracy, 4),
            "macro_f1": round(metrics_clean_ova.macro_f1, 4),
            "weighted_f1": round(metrics_clean_ova.weighted_f1, 4),
            "unmod_acc": round(metrics_unmod_ova.accuracy, 4),
        },
        artifact_path=str(artifacts_dir / "metrics_dnn_ova.json"),
        notes="PyTorch MLP 1-vs-all (5 binary models) with 10% stratified val early stopping",
    )

    # Record peak memory
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_duration = time.time() - start_time

    print("\n=============================================================")
    print("                    RETRAINING COMPLETE                      ")
    print("=============================================================")
    print(f"Total duration:     {total_duration:.2f} seconds")
    print(f"Tracemalloc Peak:   {peak / (1024 * 1024):.2f} MB")

    # Save summary artifact for progress reporting
    retrain_summary = {
        "dnn_multiclass": {
            "cleaned": {
                "accuracy": metrics_clean_m.accuracy,
                "macro_f1": metrics_clean_m.macro_f1,
                "weighted_f1": metrics_clean_m.weighted_f1,
                "per_class": metrics_clean_m.per_class_metrics,
            },
            "unmodified": {
                "accuracy": metrics_unmod_m.accuracy,
                "macro_f1": metrics_unmod_m.macro_f1,
                "weighted_f1": metrics_unmod_m.weighted_f1,
                "per_class": metrics_unmod_m.per_class_metrics,
            },
        },
        "dnn_ova": {
            "cleaned": {
                "accuracy": metrics_clean_ova.accuracy,
                "macro_f1": metrics_clean_ova.macro_f1,
                "weighted_f1": metrics_clean_ova.weighted_f1,
                "per_class": metrics_clean_ova.per_class_metrics,
            },
            "unmodified": {
                "accuracy": metrics_unmod_ova.accuracy,
                "macro_f1": metrics_unmod_ova.macro_f1,
                "weighted_f1": metrics_unmod_ova.weighted_f1,
                "per_class": metrics_unmod_ova.per_class_metrics,
            },
        },
        "performance": {
            "duration_seconds": total_duration,
            "peak_tracemalloc_mb": peak / (1024 * 1024),
        },
    }
    summary_path = artifacts_dir / "dnn_retrain_val_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(retrain_summary, f, indent=2)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
