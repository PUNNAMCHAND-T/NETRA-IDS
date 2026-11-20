#!/usr/bin/env python3
"""Multi-seed training runner for CIC-IDS2017 headline comparison (Task T8.0).

Trains XGBoost and Random Forest (multiclass and one-vs-all) across seeds 43-46.
Evaluates on test_v3.parquet without modifying or loading into API.
Saves predictions, models, metrics, and logs runs in docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from ids.models.tree_models import load_rf_model
from ids.utils.reproducibility import ExperimentLogger, compute_file_sha256, set_seed
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.metrics import confusion_matrix  # type: ignore[import-untyped]
from xgboost import XGBClassifier  # type: ignore[import-untyped]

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


def evaluate_cic_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute per-class metrics and macro averages over 11 classes."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(ALL_CLASSES))))
    per_class: dict[str, dict[str, float]] = {}

    for idx, cname in enumerate(ALL_CLASSES):
        tp = int(cm[idx, idx])
        fn = int(np.sum(cm[idx, :]) - tp)
        fp = int(np.sum(cm[:, idx]) - tp)
        support = int(np.sum(cm[idx, :]))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[cname] = {
            "precision": prec,
            "recall": rec,
            "f1-score": f1,
            "support": float(support),
        }

    eval_f1s = [per_class[c]["f1-score"] for c in EVAL_MACRO_CLASSES]
    eval_precs = [per_class[c]["precision"] for c in EVAL_MACRO_CLASSES]
    eval_recs = [per_class[c]["recall"] for c in EVAL_MACRO_CLASSES]

    macro_f1 = float(np.mean(eval_f1s))
    macro_precision = float(np.mean(eval_precs))
    macro_recall = float(np.mean(eval_recs))
    overall_acc = float(np.mean(y_true == y_pred))

    benign_idx = ALL_CLASSES.index("BENIGN")
    benign_total = int(np.sum(y_true == benign_idx))
    benign_fps = int(np.sum((y_true == benign_idx) & (y_pred != benign_idx)))
    benign_fpr = float(benign_fps / benign_total) if benign_total > 0 else 0.0

    hb_idx = ALL_CLASSES.index("Heartbleed")
    hb_total = int(np.sum(y_true == hb_idx))
    hb_detected = int(np.sum((y_true == hb_idx) & (y_pred == hb_idx)))

    infil_idx = ALL_CLASSES.index("Infiltration")
    infil_total = int(np.sum(y_true == infil_idx))
    infil_detected = int(np.sum((y_true == infil_idx) & (y_pred == infil_idx)))

    return {
        "model_name": model_name,
        "overall_accuracy": overall_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "benign_fpr": benign_fpr,
        "benign_fps": benign_fps,
        "benign_support": benign_total,
        "rare_classes": {
            "Heartbleed": {"detected": hb_detected, "total": hb_total},
            "Infiltration": {"detected": infil_detected, "total": infil_total},
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_order": ALL_CLASSES,
        "macro_classes": EVAL_MACRO_CLASSES,
    }


def run_seed_training(seed: int, max_minutes: float = 25.0) -> None:
    t0_job = time.time()
    set_seed(seed)

    data_dir = Path("data/cic_ids2017")
    out_dir = Path("artifacts/cic_ids2017/multi_seed")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")

    print("============================================================")
    print(f"   STARTING MULTI-SEED JOB FOR SEED {seed} (Max {max_minutes}m)")
    print("============================================================")

    # 1. Load splits
    print("Loading train.parquet and test_v3.parquet...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test_v3.parquet")

    with open("artifacts/cic_ids2017/preprocessor.json", encoding="utf-8") as f:
        prep_info = json.load(f)
    feat_cols = prep_info["feature_cols"]

    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    x_train = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df["label"].map(label_to_idx).values.astype(np.int32)

    x_test = test_df[feat_cols].values.astype(np.float32)
    y_test = test_df["label"].map(label_to_idx).values.astype(np.int32)

    print(f"Train set: {x_train.shape} | Test set: {x_test.shape}")

    # Check timeout helper
    def check_timeout():
        elapsed = (time.time() - t0_job) / 60.0
        if elapsed > max_minutes:
            raise TimeoutError(f"Job exceeded {max_minutes} minutes ({elapsed:.1f}m).")

    # Model 1: XGBoost Multiclass
    print(f"\n[1/4] Training XGBoost Multiclass (Seed {seed})...")
    t0 = time.time()
    xgb_multi = XGBClassifier(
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
    xgb_multi.fit(x_train, y_train)
    fit_time = time.time() - t0
    check_timeout()

    m_path = out_dir / f"xgb_multiclass_seed_{seed}.json"
    xgb_multi.save_model(str(m_path))
    register_artifact(m_path, manifest_path)

    y_pred_xgb_m = xgb_multi.predict(x_test)
    np.save(out_dir / f"preds_xgb_multi_seed_{seed}.npy", y_pred_xgb_m)

    metrics_xgb_m = evaluate_cic_model(y_test, y_pred_xgb_m, f"XGBoost Multiclass (Seed {seed})")
    metrics_xgb_m["performance"] = {"fit_time_seconds": fit_time}
    metrics_path = out_dir / f"metrics_xgb_multi_seed_{seed}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_xgb_m, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    logger.log(
        task="T8.0",
        dataset="CIC-IDS2017",
        model=f"XGBoost Multiclass (Seed {seed})",
        explainer="None",
        seed=seed,
        config_path="scripts/train_t8_multiseed.py",
        key_metrics={
            "Accuracy": f"{metrics_xgb_m['overall_accuracy']*100:.2f}%",
            "Macro_F1": round(metrics_xgb_m["macro_f1"], 4),
            "BENIGN_FPR": f"{metrics_xgb_m['benign_fpr']*100:.3f}%",
        },
        artifact_path=str(metrics_path),
        notes=(
            f"Fit: {fit_time:.1f}s, "
            f"HB: {metrics_xgb_m['rare_classes']['Heartbleed']['detected']}/3, "
            f"Infil: {metrics_xgb_m['rare_classes']['Infiltration']['detected']}/6"
        ),
    )
    acc = metrics_xgb_m["overall_accuracy"] * 100
    mf1 = metrics_xgb_m["macro_f1"]
    print(f"  -> Accuracy: {acc:.2f}%, Macro F1: {mf1:.4f}")

    # Model 2: XGBoost One-vs-All
    print(f"\n[2/4] Training XGBoost One-vs-All (Seed {seed})...")
    t0 = time.time()
    xgb_ova_dir = out_dir / f"xgb_ova_seed_{seed}"
    xgb_ova_dir.mkdir(parents=True, exist_ok=True)
    probs_xgb_ova = []

    for idx, cname in enumerate(ALL_CLASSES):
        y_bin = (y_train == idx).astype(np.int32)
        neg_c = int(np.sum(y_bin == 0))
        pos_c = int(np.sum(y_bin == 1))
        scale_pos = (neg_c / pos_c) if pos_c > 0 else 1.0

        b_clf = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            objective="binary:logistic",
            scale_pos_weight=scale_pos,
            random_state=seed,
            n_jobs=4,
            eval_metric="logloss",
        )
        b_clf.fit(x_train, y_bin)
        safe_name = cname.replace(" ", "_").replace("-", "_")
        b_path = xgb_ova_dir / f"xgb_ova_{safe_name}.json"
        b_clf.save_model(str(b_path))
        register_artifact(b_path, manifest_path)
        probs_xgb_ova.append(b_clf.predict_proba(x_test)[:, 1])
        check_timeout()

    fit_time_xgb_ova = time.time() - t0
    y_pred_xgb_ova = np.argmax(np.column_stack(probs_xgb_ova), axis=1)
    np.save(out_dir / f"preds_xgb_ova_seed_{seed}.npy", y_pred_xgb_ova)

    metrics_xgb_ova = evaluate_cic_model(
        y_test, y_pred_xgb_ova, f"XGBoost One-vs-All (Seed {seed})"
    )
    metrics_xgb_ova["performance"] = {"fit_time_seconds": fit_time_xgb_ova}
    metrics_path = out_dir / f"metrics_xgb_ova_seed_{seed}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_xgb_ova, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    logger.log(
        task="T8.0",
        dataset="CIC-IDS2017",
        model=f"XGBoost One-vs-All (Seed {seed})",
        explainer="None",
        seed=seed,
        config_path="scripts/train_t8_multiseed.py",
        key_metrics={
            "Accuracy": f"{metrics_xgb_ova['overall_accuracy']*100:.2f}%",
            "Macro_F1": round(metrics_xgb_ova["macro_f1"], 4),
            "BENIGN_FPR": f"{metrics_xgb_ova['benign_fpr']*100:.3f}%",
        },
        artifact_path=str(metrics_path),
        notes=(
            f"Fit: {fit_time_xgb_ova:.1f}s, "
            f"HB: {metrics_xgb_ova['rare_classes']['Heartbleed']['detected']}/3, "
            f"Infil: {metrics_xgb_ova['rare_classes']['Infiltration']['detected']}/6"
        ),
    )
    acc = metrics_xgb_ova["overall_accuracy"] * 100
    mf1 = metrics_xgb_ova["macro_f1"]
    print(f"  -> Accuracy: {acc:.2f}%, Macro F1: {mf1:.4f}")

    # Model 3: Random Forest Multiclass
    print(f"\n[3/4] Training Random Forest Multiclass (Seed {seed})...")
    t0 = time.time()
    rf_multi = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=2,
    )
    rf_multi.fit(x_train, y_train)
    fit_time_rf_m = time.time() - t0
    check_timeout()

    rf_m_path = out_dir / f"rf_multiclass_seed_{seed}.joblib"
    joblib.dump(rf_multi, rf_m_path, compress=3)
    register_artifact(rf_m_path, manifest_path)

    y_pred_rf_m = rf_multi.predict(x_test)
    np.save(out_dir / f"preds_rf_multi_seed_{seed}.npy", y_pred_rf_m)

    metrics_rf_m = evaluate_cic_model(
        y_test, y_pred_rf_m, f"Random Forest Multiclass (Seed {seed})"
    )
    metrics_rf_m["performance"] = {"fit_time_seconds": fit_time_rf_m}
    metrics_path = out_dir / f"metrics_rf_multi_seed_{seed}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_rf_m, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    logger.log(
        task="T8.0",
        dataset="CIC-IDS2017",
        model=f"Random Forest Multiclass (Seed {seed})",
        explainer="None",
        seed=seed,
        config_path="scripts/train_t8_multiseed.py",
        key_metrics={
            "Accuracy": f"{metrics_rf_m['overall_accuracy']*100:.2f}%",
            "Macro_F1": round(metrics_rf_m["macro_f1"], 4),
            "BENIGN_FPR": f"{metrics_rf_m['benign_fpr']*100:.3f}%",
        },
        artifact_path=str(metrics_path),
        notes=(
            f"Fit: {fit_time_rf_m:.1f}s, "
            f"HB: {metrics_rf_m['rare_classes']['Heartbleed']['detected']}/3, "
            f"Infil: {metrics_rf_m['rare_classes']['Infiltration']['detected']}/6"
        ),
    )
    acc = metrics_rf_m["overall_accuracy"] * 100
    mf1 = metrics_rf_m["macro_f1"]
    print(f"  -> Accuracy: {acc:.2f}%, Macro F1: {mf1:.4f}")

    # Model 4: Random Forest One-vs-All
    print(f"\n[4/4] Training Random Forest One-vs-All (Seed {seed})...")
    t0 = time.time()
    rf_ova_dir = out_dir / f"rf_ova_seed_{seed}"
    rf_ova_dir.mkdir(parents=True, exist_ok=True)
    probs_rf_ova = []

    for idx, cname in enumerate(ALL_CLASSES):
        y_bin = (y_train == idx).astype(np.int32)
        b_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )
        b_rf.fit(x_train, y_bin)
        safe_name = cname.replace(" ", "_").replace("-", "_")
        b_path = rf_ova_dir / f"rf_ova_{safe_name}.joblib"
        joblib.dump(b_rf, b_path, compress=3)
        register_artifact(b_path, manifest_path)
        probs_rf_ova.append(b_rf.predict_proba(x_test)[:, 1])
        check_timeout()

    fit_time_rf_ova = time.time() - t0
    y_pred_rf_ova = np.argmax(np.column_stack(probs_rf_ova), axis=1)
    np.save(out_dir / f"preds_rf_ova_seed_{seed}.npy", y_pred_rf_ova)

    metrics_rf_ova = evaluate_cic_model(
        y_test, y_pred_rf_ova, f"Random Forest One-vs-All (Seed {seed})"
    )
    metrics_rf_ova["performance"] = {"fit_time_seconds": fit_time_rf_ova}
    metrics_path = out_dir / f"metrics_rf_ova_seed_{seed}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_rf_ova, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    logger.log(
        task="T8.0",
        dataset="CIC-IDS2017",
        model=f"Random Forest One-vs-All (Seed {seed})",
        explainer="None",
        seed=seed,
        config_path="scripts/train_t8_multiseed.py",
        key_metrics={
            "Accuracy": f"{metrics_rf_ova['overall_accuracy']*100:.2f}%",
            "Macro_F1": round(metrics_rf_ova["macro_f1"], 4),
            "BENIGN_FPR": f"{metrics_rf_ova['benign_fpr']*100:.3f}%",
        },
        artifact_path=str(metrics_path),
        notes=(
            f"Fit: {fit_time_rf_ova:.1f}s, "
            f"HB: {metrics_rf_ova['rare_classes']['Heartbleed']['detected']}/3, "
            f"Infil: {metrics_rf_ova['rare_classes']['Infiltration']['detected']}/6"
        ),
    )
    acc = metrics_rf_ova["overall_accuracy"] * 100
    mf1 = metrics_rf_ova["macro_f1"]
    print(f"  -> Accuracy: {acc:.2f}%, Macro F1: {mf1:.4f}")

    total_time = time.time() - t0_job
    mins = total_time / 60.0
    print(f"\n[JOB COMPLETE] Seed {seed} finished in {total_time:.1f}s ({mins:.2f} minutes).")


def extract_seed42_preds():
    """Extract and cache test_v3 predictions and metrics for the existing seed 42 models."""
    out_dir = Path("artifacts/cic_ids2017/multi_seed")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    test_df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")
    with open("artifacts/cic_ids2017/preprocessor.json", encoding="utf-8") as f:
        prep_info = json.load(f)
    feat_cols = prep_info["feature_cols"]
    x_test = test_df[feat_cols].values.astype(np.float32)
    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    y_test = test_df["label"].map(label_to_idx).values.astype(np.int32)

    # 1. XGB Multi 42
    pred_xgb_m_file = out_dir / "preds_xgb_multi_seed_42.npy"
    if not pred_xgb_m_file.exists():
        clf = XGBClassifier()
        clf.load_model("artifacts/cic_ids2017/xgb_multiclass.json")
        y_pred = clf.predict(x_test)
        np.save(pred_xgb_m_file, y_pred)
        print("Cached preds_xgb_multi_seed_42.npy")
    else:
        y_pred = np.load(pred_xgb_m_file)
    m_path = out_dir / "metrics_xgb_multi_seed_42.json"
    if not m_path.exists():
        metrics = evaluate_cic_model(y_test, y_pred, "XGBoost Multiclass (Seed 42)")
        with m_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        register_artifact(m_path, manifest_path)

    # 2. XGB OVA 42
    pred_xgb_ova_file = out_dir / "preds_xgb_ova_seed_42.npy"
    if not pred_xgb_ova_file.exists():
        probs = []
        for cname in ALL_CLASSES:
            safe = cname.replace(" ", "_").replace("-", "_")
            clf = XGBClassifier()
            clf.load_model(f"artifacts/cic_ids2017/xgb_ova_models/xgb_ova_{safe}.json")
            probs.append(clf.predict_proba(x_test)[:, 1])
        y_pred = np.argmax(np.column_stack(probs), axis=1)
        np.save(pred_xgb_ova_file, y_pred)
        print("Cached preds_xgb_ova_seed_42.npy")
    else:
        y_pred = np.load(pred_xgb_ova_file)
    m_path = out_dir / "metrics_xgb_ova_seed_42.json"
    if not m_path.exists():
        metrics = evaluate_cic_model(y_test, y_pred, "XGBoost One-vs-All (Seed 42)")
        with m_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        register_artifact(m_path, manifest_path)

    # 3. RF Multi 42
    pred_rf_m_file = out_dir / "preds_rf_multi_seed_42.npy"
    if not pred_rf_m_file.exists():
        clf_rf = load_rf_model("artifacts/cic_ids2017/rf_multiclass.joblib")
        y_pred = clf_rf.predict(x_test)
        np.save(pred_rf_m_file, y_pred)
        print("Cached preds_rf_multi_seed_42.npy")
    else:
        y_pred = np.load(pred_rf_m_file)
    m_path = out_dir / "metrics_rf_multi_seed_42.json"
    if not m_path.exists():
        metrics = evaluate_cic_model(y_test, y_pred, "Random Forest Multiclass (Seed 42)")
        with m_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        register_artifact(m_path, manifest_path)

    # 4. RF OVA 42
    pred_rf_ova_file = out_dir / "preds_rf_ova_seed_42.npy"
    if not pred_rf_ova_file.exists():
        probs = []
        for cname in ALL_CLASSES:
            safe = cname.replace(" ", "_").replace("-", "_")
            clf_rf_b = load_rf_model(f"artifacts/cic_ids2017/rf_ova_models/rf_ova_{safe}.joblib")
            probs.append(clf_rf_b.predict_proba(x_test)[:, 1])
        y_pred = np.argmax(np.column_stack(probs), axis=1)
        np.save(pred_rf_ova_file, y_pred)
        print("Cached preds_rf_ova_seed_42.npy")
    else:
        y_pred = np.load(pred_rf_ova_file)
    m_path = out_dir / "metrics_rf_ova_seed_42.json"
    if not m_path.exists():
        metrics = evaluate_cic_model(y_test, y_pred, "Random Forest One-vs-All (Seed 42)")
        with m_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        register_artifact(m_path, manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-seed trainer for Task T8.0")
    parser.add_argument(
        "--seed", type=int, required=True, help="Random seed to train (e.g. 43, 44, 45, 46)"
    )
    parser.add_argument(
        "--max-minutes", type=float, default=25.0, help="Maximum execution ceiling in minutes"
    )
    parser.add_argument(
        "--cache-seed-42", action="store_true", help="Cache seed 42 predictions first"
    )
    args = parser.parse_args()

    if args.cache_seed_42:
        extract_seed42_preds()

    if args.seed == 42:
        print("Seed 42 is already trained. Seed 42 predictions cached successfully.")
    else:
        run_seed_training(args.seed, args.max_minutes)
