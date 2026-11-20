#!/usr/bin/env python3
"""Evaluate all trained NSL-KDD models on both test sets:
1. Cleaned test set (21,833 rows with 654 cross-split duplicates removed) - PRIMARY
2. Official unmodified KDDTest+.txt (22,544 rows) - FOR PAPER COMPARISON

Performs empirical comparison to prove or disprove the impact of cross-split duplicate removal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
from ids.models.dnn import DNNClassifier
from ids.models.tree_models import (
    load_rf_model,
    load_xgb_model,
    load_xgb_ova_ensemble,
)


class DNNOVAWrapper:
    """Wrapper presenting scikit-learn predict interface over OVA DNN classifiers."""

    def __init__(self, models: dict[str, DNNClassifier], class_names: list[str]) -> None:
        self.models = models
        self.class_names = class_names

    def predict(self, x: np.ndarray) -> np.ndarray:
        prob_cols = [self.models[c].predict_proba(x)[:, 1] for c in self.class_names]
        probs = np.column_stack(prob_cols)
        return np.asarray(np.argmax(probs, axis=1), dtype=np.int64)


def main() -> None:
    data_dir = Path("data/nsl_kdd")
    artifacts_dir = Path("artifacts/nsl_kdd")
    manifest_path = Path("artifacts/manifest.json")

    print("=== Evaluating Models on Both Test Sets ===")

    # 1. Cleaned test set (21,833 rows)
    cleaned_data = load_and_preprocess_nsl_kdd(
        train_path=data_dir / "KDDTrain+.txt",
        test_path=data_dir / "KDDTest+.txt",
        remove_cross_split_duplicates=True,
    )
    x_test_clean = cleaned_data.X_test
    y_test_clean = cleaned_data.y_test_multi
    print(f"Cleaned test set shape: {x_test_clean.shape} (rows: {len(y_test_clean)})")

    # 2. Official unmodified KDDTest+ (22,544 rows)
    raw_test_df = pd.read_csv(data_dir / "KDDTest+.txt", names=COLUMN_NAMES, header=None)
    raw_test_df["class"] = raw_test_df["label"].map(ATTACK_MAPPING)
    if raw_test_df["class"].isna().any():
        unmapped = raw_test_df[raw_test_df["class"].isna()]["label"].unique()
        raise ValueError(f"Unmapped attack types in raw test: {unmapped}")

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    x_test_unmod_df = raw_test_df[feature_cols]
    y_test_unmod = np.array([CLASS_TO_INT[c] for c in raw_test_df["class"]], dtype=np.int64)

    # Use the preprocessor fitted on train
    x_test_unmod = cleaned_data.preprocessor.transform(x_test_unmod_df)
    print(f"Official unmodified test set shape: {x_test_unmod.shape} (rows: {len(y_test_unmod)})")

    # 3. Load Models
    print("\n--- Loading Trained Models ---")
    rf_multi = load_rf_model(artifacts_dir / "rf_multiclass.joblib", manifest_path=manifest_path)
    rf_ova = load_rf_model(artifacts_dir / "rf_ova_ensemble.joblib", manifest_path=manifest_path)
    xgb_multi = load_xgb_model(artifacts_dir / "xgb_multiclass.json", manifest_path=manifest_path)
    xgb_ova = load_xgb_ova_ensemble(
        artifacts_dir / "xgb_ova", CLASS_NAMES, manifest_path=manifest_path
    )

    # Load DNN Multi
    dnn_multi = DNNClassifier.load(artifacts_dir / "dnn_multiclass.pt", manifest_path=manifest_path)

    # Load DNN OVA
    dnn_ova_models = {}
    for c in CLASS_NAMES:
        p_pt = artifacts_dir / "dnn_ova" / f"dnn_ova_{c}.pt"
        dnn_ova_models[c] = DNNClassifier.load(p_pt, manifest_path=manifest_path)

    dnn_ova = DNNOVAWrapper(dnn_ova_models, CLASS_NAMES)

    models: dict[str, Any] = {
        "RandomForest (Multiclass)": rf_multi,
        "RandomForest (One-vs-All)": rf_ova,
        "XGBoost (Multiclass)": xgb_multi,
        "XGBoost (One-vs-All)": xgb_ova,
        "PyTorch DNN (Multiclass)": dnn_multi,
        "PyTorch DNN (One-vs-All)": dnn_ova,
    }

    results: dict[str, Any] = {}

    header = (
        f"{'Model':<26} | {'Test Set':<16} | {'Accuracy':<8} | "
        f"{'Macro F1':<8} | {'R2L Recall':<10} | {'U2R Recall':<10} | {'Delta Acc':<10}"
    )
    sep = "=" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    for name, model in models.items():
        # Evaluate Clean
        y_pred_clean = model.predict(x_test_clean)
        m_clean = evaluate_predictions(y_test_clean, y_pred_clean, CLASS_NAMES)

        # Evaluate Unmodified
        y_pred_unmod = model.predict(x_test_unmod)
        m_unmod = evaluate_predictions(y_test_unmod, y_pred_unmod, CLASS_NAMES)

        delta_acc = m_unmod.accuracy - m_clean.accuracy

        results[name] = {
            "clean_21833": {
                "accuracy": m_clean.accuracy,
                "macro_f1": m_clean.macro_f1,
                "weighted_f1": m_clean.weighted_f1,
                "r2l_recall": m_clean.per_class_metrics["r2l"]["recall"],
                "r2l_f1": m_clean.per_class_metrics["r2l"]["f1-score"],
                "u2r_recall": m_clean.per_class_metrics["u2r"]["recall"],
                "u2r_f1": m_clean.per_class_metrics["u2r"]["f1-score"],
            },
            "unmodified_22544": {
                "accuracy": m_unmod.accuracy,
                "macro_f1": m_unmod.macro_f1,
                "weighted_f1": m_unmod.weighted_f1,
                "r2l_recall": m_unmod.per_class_metrics["r2l"]["recall"],
                "r2l_f1": m_unmod.per_class_metrics["r2l"]["f1-score"],
                "u2r_recall": m_unmod.per_class_metrics["u2r"]["recall"],
                "u2r_f1": m_unmod.per_class_metrics["u2r"]["f1-score"],
            },
            "accuracy_delta_unmod_minus_clean": delta_acc,
        }

        r2l_c = m_clean.per_class_metrics["r2l"]["recall"]
        u2r_c = m_clean.per_class_metrics["u2r"]["recall"]
        r2l_u = m_unmod.per_class_metrics["r2l"]["recall"]
        u2r_u = m_unmod.per_class_metrics["u2r"]["recall"]

        line_c = (
            f"{name:<26} | {'Clean (21,833)':<16} | {m_clean.accuracy:<8.4f} | "
            f"{m_clean.macro_f1:<8.4f} | {r2l_c:<10.4f} | {u2r_c:<10.4f} | {'baseline':<10}"
        )
        line_u = (
            f"{'':<26} | {'Unmod (22,544)':<16} | {m_unmod.accuracy:<8.4f} | "
            f"{m_unmod.macro_f1:<8.4f} | {r2l_u:<10.4f} | {u2r_u:<10.4f} | {delta_acc:+10.4f}"
        )
        print(line_c)
        print(line_u)
        print("-" * len(header))

    # Save to JSON
    out_path = artifacts_dir / "metrics_comparison_test_sets.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed comparison to: {out_path}")


if __name__ == "__main__":
    main()
