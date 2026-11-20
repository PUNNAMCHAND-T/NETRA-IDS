"""Train and evaluate NSL-KDD baseline models for Phase 1 (Task T1.2).

Trains Random Forest, XGBoost, and DNN (both multiclass and one-vs-all).
Computes per-class metrics, confusion matrices, saves artifacts, and logs to docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ids.data.nsl_kdd import CLASS_NAMES, load_and_preprocess_nsl_kdd
from ids.metrics.evaluation import evaluate_predictions
from ids.models.dnn import train_dnn_multiclass, train_dnn_ova
from ids.models.tree_models import (
    save_rf_model,
    save_xgb_model,
    save_xgb_ova_ensemble,
    train_rf_multiclass,
    train_rf_ova,
    train_xgb_multiclass,
    train_xgb_ova,
)
from ids.utils.reproducibility import ExperimentLogger, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate NSL-KDD baseline models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/nsl_kdd_models.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "rf", "xgb", "dnn"],
        help="Which model family to train",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config.get("data", {})
    train_path = Path(data_cfg.get("train_path", "data/nsl_kdd/KDDTrain+.txt"))
    test_path = Path(data_cfg.get("test_path", "data/nsl_kdd/KDDTest+.txt"))
    scaler_type = str(data_cfg.get("scaler_type", "standard"))
    remove_cross_split = bool(data_cfg.get("remove_cross_split_duplicates", True))

    artifacts_dir = Path("artifacts/nsl_kdd")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    experiments_file = Path("docs/EXPERIMENTS.md")
    logger = ExperimentLogger(experiments_file)

    print("=== T1.2: Loading and Preprocessing NSL-KDD ===")
    dataset = load_and_preprocess_nsl_kdd(
        train_path=train_path,
        test_path=test_path,
        scaler_type=scaler_type,
        remove_cross_split_duplicates=remove_cross_split,
        save_preprocessor_path=artifacts_dir / "preprocessor.joblib",
        manifest_path=manifest_path,
    )

    x_train = dataset.X_train
    y_train = dataset.y_train_multi
    y_train_ova = dataset.y_train_ova

    x_test = dataset.X_test
    y_test = dataset.y_test_multi

    dataset_tag = f"NSL-KDD ({dataset.cleaning_report.train_file_sha256[:8]})"
    models_to_run = ["rf", "xgb", "dnn"] if args.model == "all" else [args.model]

    # --- 1. Random Forest ---
    if "rf" in models_to_run:
        rf_cfg = config.get("random_forest", {})
        print("\n--- Training Random Forest (Multiclass) ---")
        rf_multi = train_rf_multiclass(
            x_train=x_train,
            y_train=y_train,
            n_estimators=int(rf_cfg.get("n_estimators", 100)),
            max_depth=int(rf_cfg.get("max_depth", 20)),
            min_samples_split=int(rf_cfg.get("min_samples_split", 5)),
            class_weight=str(rf_cfg.get("class_weight", "balanced")),
            random_state=seed,
            n_jobs=int(rf_cfg.get("n_jobs", -1)),
        )
        save_rf_model(rf_multi, artifacts_dir / "rf_multiclass.joblib", manifest_path=manifest_path)
        y_pred_rf_m = rf_multi.predict(x_test)
        metrics_rf_m = evaluate_predictions(y_test, y_pred_rf_m, CLASS_NAMES)
        metrics_rf_m.save_json(artifacts_dir / "metrics_rf_multiclass.json")
        print(metrics_rf_m.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="RandomForest (Multiclass)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_rf_m.accuracy, 4),
                "macro_f1": round(metrics_rf_m.macro_f1, 4),
                "weighted_f1": round(metrics_rf_m.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_rf_multiclass.json"),
            notes="RF 5-class baseline on NSL-KDD",
        )

        print("\n--- Training Random Forest (One-vs-All) ---")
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
        save_rf_model(rf_ova, artifacts_dir / "rf_ova_ensemble.joblib", manifest_path=manifest_path)
        y_pred_rf_ova = rf_ova.predict(x_test)
        metrics_rf_ova = evaluate_predictions(y_test, y_pred_rf_ova, CLASS_NAMES)
        metrics_rf_ova.save_json(artifacts_dir / "metrics_rf_ova.json")
        print(metrics_rf_ova.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="RandomForest (One-vs-All)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_rf_ova.accuracy, 4),
                "macro_f1": round(metrics_rf_ova.macro_f1, 4),
                "weighted_f1": round(metrics_rf_ova.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_rf_ova.json"),
            notes="RF 1-vs-all ensemble (5 binary models) on NSL-KDD",
        )

    # --- 2. XGBoost ---
    if "xgb" in models_to_run:
        xgb_cfg = config.get("xgboost", {})
        print("\n--- Training XGBoost (Multiclass) ---")
        xgb_multi = train_xgb_multiclass(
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
        xgb_save_path = artifacts_dir / "xgb_multiclass.json"
        save_xgb_model(xgb_multi, xgb_save_path, manifest_path=manifest_path)
        y_pred_xgb_m = xgb_multi.predict(x_test)
        metrics_xgb_m = evaluate_predictions(y_test, y_pred_xgb_m, CLASS_NAMES)
        metrics_xgb_m.save_json(artifacts_dir / "metrics_xgb_multiclass.json")
        print(metrics_xgb_m.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="XGBoost (Multiclass)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_xgb_m.accuracy, 4),
                "macro_f1": round(metrics_xgb_m.macro_f1, 4),
                "weighted_f1": round(metrics_xgb_m.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_xgb_multiclass.json"),
            notes="XGBoost 5-class baseline on NSL-KDD",
        )

        print("\n--- Training XGBoost (One-vs-All) ---")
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
        save_xgb_ova_ensemble(xgb_ova, artifacts_dir / "xgb_ova", manifest_path=manifest_path)
        y_pred_xgb_ova = xgb_ova.predict(x_test)
        metrics_xgb_ova = evaluate_predictions(y_test, y_pred_xgb_ova, CLASS_NAMES)
        metrics_xgb_ova.save_json(artifacts_dir / "metrics_xgb_ova.json")
        print(metrics_xgb_ova.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="XGBoost (One-vs-All)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_xgb_ova.accuracy, 4),
                "macro_f1": round(metrics_xgb_ova.macro_f1, 4),
                "weighted_f1": round(metrics_xgb_ova.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_xgb_ova.json"),
            notes="XGBoost 1-vs-all ensemble (5 binary models) on NSL-KDD",
        )

    # --- 3. Deep Neural Network (PyTorch) ---
    if "dnn" in models_to_run:
        dnn_cfg = config.get("dnn", {})
        print("\n--- Training PyTorch DNN (Multiclass) ---")
        dnn_multi = train_dnn_multiclass(
            x_train=x_train,
            y_train=y_train,
            hidden_dims=list(dnn_cfg.get("hidden_dims", [128, 64, 32])),
            dropout=float(dnn_cfg.get("dropout", 0.2)),
            learning_rate=float(dnn_cfg.get("learning_rate", 0.001)),
            weight_decay=float(dnn_cfg.get("weight_decay", 1e-4)),
            batch_size=int(dnn_cfg.get("batch_size", 256)),
            epochs=int(dnn_cfg.get("epochs", 25)),
            early_stopping_patience=int(dnn_cfg.get("early_stopping_patience", 5)),
            seed=seed,
        )
        dnn_multi.save(artifacts_dir / "dnn_multiclass.pt", manifest_path=manifest_path)
        y_pred_dnn_m = dnn_multi.predict(x_test)
        metrics_dnn_m = evaluate_predictions(y_test, y_pred_dnn_m, CLASS_NAMES)
        metrics_dnn_m.save_json(artifacts_dir / "metrics_dnn_multiclass.json")
        print(metrics_dnn_m.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="DNN (Multiclass)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_dnn_m.accuracy, 4),
                "macro_f1": round(metrics_dnn_m.macro_f1, 4),
                "weighted_f1": round(metrics_dnn_m.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_dnn_multiclass.json"),
            notes="PyTorch MLP 5-class baseline on NSL-KDD",
        )

        print("\n--- Training PyTorch DNN (One-vs-All) ---")
        dnn_ova = train_dnn_ova(
            x_train=x_train,
            y_train_ova=y_train_ova,
            class_names=CLASS_NAMES,
            hidden_dims=list(dnn_cfg.get("hidden_dims", [128, 64, 32])),
            dropout=float(dnn_cfg.get("dropout", 0.2)),
            learning_rate=float(dnn_cfg.get("learning_rate", 0.001)),
            weight_decay=float(dnn_cfg.get("weight_decay", 1e-4)),
            batch_size=int(dnn_cfg.get("batch_size", 256)),
            epochs=int(dnn_cfg.get("epochs", 25)),
            early_stopping_patience=int(dnn_cfg.get("early_stopping_patience", 5)),
            seed=seed,
        )
        # Save individual binary models
        dnn_ova_dir = artifacts_dir / "dnn_ova"
        dnn_ova_dir.mkdir(parents=True, exist_ok=True)
        for cls_name, submodel in dnn_ova.models.items():
            submodel.save(dnn_ova_dir / f"dnn_ova_{cls_name}.pt", manifest_path=manifest_path)

        y_pred_dnn_ova = dnn_ova.predict(x_test)
        metrics_dnn_ova = evaluate_predictions(y_test, y_pred_dnn_ova, CLASS_NAMES)
        metrics_dnn_ova.save_json(artifacts_dir / "metrics_dnn_ova.json")
        print(metrics_dnn_ova.to_markdown_table())

        logger.log(
            task="T1.2",
            dataset=dataset_tag,
            model="DNN (One-vs-All)",
            explainer="none",
            seed=seed,
            config_path=str(args.config),
            key_metrics={
                "acc": round(metrics_dnn_ova.accuracy, 4),
                "macro_f1": round(metrics_dnn_ova.macro_f1, 4),
                "weighted_f1": round(metrics_dnn_ova.weighted_f1, 4),
            },
            artifact_path=str(artifacts_dir / "metrics_dnn_ova.json"),
            notes="PyTorch MLP 1-vs-all ensemble (5 binary models) on NSL-KDD",
        )

    print("\n==============================================")
    print("   T1.2 ALL MODELS TRAINED & EVALUATED        ")
    print("==============================================")


if __name__ == "__main__":
    main()
