"""Train and evaluate Linear SVM models for Phase 1 (Task T1.5).

Implements:
- Linear SVM OvR (LinearSVC default)
- Linear SVM Crammer-Singer multiclass variant (with 10-minute timeout)
- Linear SVM One-vs-All ensemble (5 binary models)

Safe .npz storage, SHA-256 manifest registration, peak RAM tracking,
and evaluation on both Cleaned (21,833) and Official Unmodified (22,544) test sets.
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
from ids.models.svm import (
    train_svm_crammer_singer,
    train_svm_ova,
    train_svm_ovr,
)
from ids.utils.reproducibility import ExperimentLogger, set_seed


def main() -> None:
    tracemalloc.start()
    start_time = time.time()

    print("=============================================================")
    print("      TASK T1.5: TRAINING LINEAR SVM ON NSL-KDD              ")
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
    print("\n--- 1. Loading NSL-KDD data ---")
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

    x_train = dataset.X_train
    y_train = dataset.y_train_multi
    x_test_clean = dataset.X_test
    y_test_clean = dataset.y_test_multi

    # Official unmodified test set
    raw_test_df = pd.read_csv(test_path, names=COLUMN_NAMES, header=None)
    raw_test_df["class"] = raw_test_df["label"].map(ATTACK_MAPPING)
    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    x_test_unmod = dataset.preprocessor.transform(raw_test_df[feature_cols])
    y_test_unmod = np.array(
        [CLASS_TO_INT[c] for c in raw_test_df["class"]],
        dtype=np.int64,
    )

    print(f"X_train shape: {x_train.shape} (scaled with train-only parameters)")
    print(f"X_test_clean shape: {x_test_clean.shape}")
    print(f"X_test_unmod shape: {x_test_unmod.shape}")

    dataset_tag = f"NSL-KDD ({dataset.cleaning_report.train_file_sha256[:8]})"
    svm_cfg = config.get("svm", {})
    c_param = float(svm_cfg.get("c", 1.0))
    max_iter = int(svm_cfg.get("max_iter", 2000))
    cs_timeout = float(svm_cfg.get("crammer_singer_timeout", 600.0))

    # --- 2. Linear SVM OvR ---
    print("\n--- 2. Training Linear SVM (OvR Multiclass) ---")
    t0 = time.time()
    svm_ovr = train_svm_ovr(
        x_train=x_train,
        y_train=y_train,
        c=c_param,
        max_iter=max_iter,
        seed=seed,
    )
    t_ovr = time.time() - t0
    ovr_path = artifacts_dir / "svm_ovr.npz"
    svm_ovr.save(ovr_path, manifest_path=manifest_path)
    print(f"OvR SVM trained in {t_ovr:.2f}s, saved to {ovr_path}")

    # Evaluate OvR
    pred_clean_ovr = svm_ovr.predict(x_test_clean)
    metrics_clean_ovr = evaluate_predictions(y_test_clean, pred_clean_ovr, CLASS_NAMES)
    metrics_clean_ovr.save_json(artifacts_dir / "metrics_svm_ovr.json")

    pred_unmod_ovr = svm_ovr.predict(x_test_unmod)
    metrics_unmod_ovr = evaluate_predictions(y_test_unmod, pred_unmod_ovr, CLASS_NAMES)

    print("Linear SVM OvR (Cleaned Test Set):")
    print(metrics_clean_ovr.to_markdown_table())
    print(
        f"Cleaned Acc: {metrics_clean_ovr.accuracy:.4f}, "
        f"Macro F1: {metrics_clean_ovr.macro_f1:.4f}"
    )
    print(
        f"Unmodified Acc: {metrics_unmod_ovr.accuracy:.4f}, "
        f"Macro F1: {metrics_unmod_ovr.macro_f1:.4f}"
    )

    logger.log(
        task="T1.5",
        dataset=dataset_tag,
        model="Linear SVM (OvR)",
        explainer="none",
        seed=seed,
        config_path=str(config_path),
        key_metrics={
            "acc": round(metrics_clean_ovr.accuracy, 4),
            "macro_f1": round(metrics_clean_ovr.macro_f1, 4),
            "weighted_f1": round(metrics_clean_ovr.weighted_f1, 4),
            "unmod_acc": round(metrics_unmod_ovr.accuracy, 4),
        },
        artifact_path=str(artifacts_dir / "metrics_svm_ovr.json"),
        notes=f"LinearSVC OvR (C={c_param}, balanced, max_iter={max_iter})",
    )

    # --- 3. Linear SVM Crammer-Singer ---
    print(f"\n--- 3. Training Linear SVM (Crammer-Singer, timeout={cs_timeout}s) ---")
    t0 = time.time()
    svm_cs, cs_converged, cs_elapsed = train_svm_crammer_singer(
        x_train=x_train,
        y_train=y_train,
        c=c_param,
        max_iter=max_iter,
        seed=seed,
        timeout_seconds=cs_timeout,
    )
    print(f"Crammer-Singer training completed in {cs_elapsed:.2f}s (converged: {cs_converged})")

    metrics_clean_cs = None
    metrics_unmod_cs = None
    if cs_converged and svm_cs is not None:
        cs_path = artifacts_dir / "svm_crammer_singer.npz"
        svm_cs.save(cs_path, manifest_path=manifest_path)

        pred_clean_cs = svm_cs.predict(x_test_clean)
        metrics_clean_cs = evaluate_predictions(y_test_clean, pred_clean_cs, CLASS_NAMES)
        metrics_clean_cs.save_json(artifacts_dir / "metrics_svm_crammer_singer.json")

        pred_unmod_cs = svm_cs.predict(x_test_unmod)
        metrics_unmod_cs = evaluate_predictions(y_test_unmod, pred_unmod_cs, CLASS_NAMES)

        print("Linear SVM Crammer-Singer (Cleaned Test Set):")
        print(metrics_clean_cs.to_markdown_table())
        print(
            f"Cleaned Acc: {metrics_clean_cs.accuracy:.4f}, "
            f"Macro F1: {metrics_clean_cs.macro_f1:.4f}"
        )
        print(
            f"Unmodified Acc: {metrics_unmod_cs.accuracy:.4f}, "
            f"Macro F1: {metrics_unmod_cs.macro_f1:.4f}"
        )

        logger.log(
            task="T1.5",
            dataset=dataset_tag,
            model="Linear SVM (Crammer-Singer)",
            explainer="none",
            seed=seed,
            config_path=str(config_path),
            key_metrics={
                "acc": round(metrics_clean_cs.accuracy, 4),
                "macro_f1": round(metrics_clean_cs.macro_f1, 4),
                "weighted_f1": round(metrics_clean_cs.weighted_f1, 4),
                "unmod_acc": round(metrics_unmod_cs.accuracy, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_svm_crammer_singer.json"),
            notes=f"LinearSVC Crammer-Singer (C={c_param}, time={cs_elapsed:.1f}s)",
        )
    else:
        print(
            f"Crammer-Singer did not converge within {cs_timeout}s; "
            f"proceeding with OvR only per T1.5."
        )

    # --- 4. Linear SVM One-vs-All ---
    print("\n--- 4. Training Linear SVM (One-vs-All Ensemble) ---")
    t0 = time.time()
    svm_ova = train_svm_ova(
        x_train=x_train,
        y_train_ova=dataset.y_train_ova,
        class_names=CLASS_NAMES,
        c=c_param,
        max_iter=max_iter,
        seed=seed,
    )
    t_ova = time.time() - t0
    ova_dir = artifacts_dir / "svm_ova"
    svm_ova.save(ova_dir, manifest_path=manifest_path)
    print(f"One-vs-All SVM trained in {t_ova:.2f}s, saved to {ova_dir}")

    pred_clean_ova = svm_ova.predict(x_test_clean)
    metrics_clean_ova = evaluate_predictions(y_test_clean, pred_clean_ova, CLASS_NAMES)
    metrics_clean_ova.save_json(artifacts_dir / "metrics_svm_ova.json")

    pred_unmod_ova = svm_ova.predict(x_test_unmod)
    metrics_unmod_ova = evaluate_predictions(y_test_unmod, pred_unmod_ova, CLASS_NAMES)

    print("Linear SVM One-vs-All (Cleaned Test Set):")
    print(metrics_clean_ova.to_markdown_table())
    print(
        f"Cleaned Acc: {metrics_clean_ova.accuracy:.4f}, "
        f"Macro F1: {metrics_clean_ova.macro_f1:.4f}"
    )
    print(
        f"Unmodified Acc: {metrics_unmod_ova.accuracy:.4f}, "
        f"Macro F1: {metrics_unmod_ova.macro_f1:.4f}"
    )

    logger.log(
        task="T1.5",
        dataset=dataset_tag,
        model="Linear SVM (One-vs-All)",
        explainer="none",
        seed=seed,
        config_path=str(config_path),
        key_metrics={
            "acc": round(metrics_clean_ova.accuracy, 4),
            "macro_f1": round(metrics_clean_ova.macro_f1, 4),
            "weighted_f1": round(metrics_clean_ova.weighted_f1, 4),
            "unmod_acc": round(metrics_unmod_ova.accuracy, 4),
        },
        artifact_path=str(artifacts_dir / "metrics_svm_ova.json"),
        notes=f"LinearSVC 5-class OVA ensemble (C={c_param}, balanced, max_iter={max_iter})",
    )

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_duration = time.time() - start_time

    print("\n=============================================================")
    print("               TASK T1.5 TRAINING COMPLETE                   ")
    print("=============================================================")
    print(f"Total duration:    {total_duration:.2f} seconds")
    print(f"Peak memory:       {peak / (1024 * 1024):.2f} MB")

    # Save summary artifact
    summary = {
        "svm_ovr": {
            "cleaned": {
                "accuracy": metrics_clean_ovr.accuracy,
                "macro_f1": metrics_clean_ovr.macro_f1,
                "weighted_f1": metrics_clean_ovr.weighted_f1,
                "per_class": metrics_clean_ovr.per_class_metrics,
            },
            "unmodified": {
                "accuracy": metrics_unmod_ovr.accuracy,
                "macro_f1": metrics_unmod_ovr.macro_f1,
                "weighted_f1": metrics_unmod_ovr.weighted_f1,
                "per_class": metrics_unmod_ovr.per_class_metrics,
            },
        },
        "svm_crammer_singer": {
            "converged": cs_converged,
            "elapsed_seconds": cs_elapsed,
            "cleaned": {
                "accuracy": metrics_clean_cs.accuracy if metrics_clean_cs else None,
                "macro_f1": metrics_clean_cs.macro_f1 if metrics_clean_cs else None,
                "weighted_f1": metrics_clean_cs.weighted_f1 if metrics_clean_cs else None,
                "per_class": metrics_clean_cs.per_class_metrics if metrics_clean_cs else None,
            },
            "unmodified": {
                "accuracy": metrics_unmod_cs.accuracy if metrics_unmod_cs else None,
                "macro_f1": metrics_unmod_cs.macro_f1 if metrics_unmod_cs else None,
                "weighted_f1": metrics_unmod_cs.weighted_f1 if metrics_unmod_cs else None,
                "per_class": metrics_unmod_cs.per_class_metrics if metrics_unmod_cs else None,
            },
        },
        "svm_ova": {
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
    with (artifacts_dir / "svm_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
