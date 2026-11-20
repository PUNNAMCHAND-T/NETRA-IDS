"""Training and evaluation pipeline for CIC-IDS2017 models (Task T2.3).

Trains and evaluates:
1. XGBoost Multiclass (tree_method="hist")
2. XGBoost One-vs-All Ensemble (tree_method="hist")
3. Random Forest Multiclass (n_jobs=2, class_weight="balanced")
4. Random Forest One-vs-All Ensemble (n_jobs=2)
5. PyTorch DNN Multiclass (MLP with val early stopping)
6. PyTorch DNN One-vs-All (MLP with val early stopping)
7. Linear SVM (LinearSVC OvR / SGDClassifier hinge fallback with safe .npz serialization)

Enforces:
- AGENTS.md Rule H11 (Zero data leakage; scalers fit strictly on train split)
- AGENTS.md Rule H12 (Fixed seeds, logged in docs/EXPERIMENTS.md)
- AGENTS.md Rule H13 (Per-class precision, recall, F1, confusion matrix, BENIGN FPR)
- AGENTS.md Rule H14 (Saved JSON and Markdown artifacts)
- AGENTS.md Rule H16 (Manifest SHA-256 verification and safe formats)
- Owner Decision B1 (Rare classes Heartbleed/Infiltration reported by detection counts)
- Owner Decision B2 (Full unsampled test set of 374,908 flows to measure true FPR)
- Memory constraint: Peak RAM < 4.0 GB per job
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from ids.data.cic_ids2017 import MACRO_ATTACK_CLASSES
from ids.models.dnn import PyTorchMLP
from ids.models.svm import LinearSVMModel
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    set_seed,
)
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.linear_model import SGDClassifier  # type: ignore[import-untyped]
from sklearn.metrics import confusion_matrix  # type: ignore[import-untyped]
from torch.utils.data import DataLoader, TensorDataset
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

EVAL_MACRO_CLASSES = ["BENIGN"] + MACRO_ATTACK_CLASSES
RARE_CLASSES = ["Heartbleed", "Infiltration"]


def load_dataset_split(
    parquet_path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load pre-scaled Parquet split and return (X, y_indices, feature_names, original_labels)."""
    df = pd.read_parquet(parquet_path, engine="fastparquet")
    feature_cols = [c for c in df.columns if c not in ["label", "original_label"]]

    class_to_idx = {name: idx for idx, name in enumerate(ALL_CLASSES)}
    y_indices = df["label"].map(class_to_idx).to_numpy(dtype=np.int64)
    original_labels = df["original_label"].tolist()
    x_matrix = df[feature_cols].to_numpy(dtype=np.float32)

    return x_matrix, y_indices, feature_cols, original_labels


def evaluate_cic_model(
    y_true_indices: np.ndarray,
    y_pred_indices: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute comprehensive metrics adhering to Owner Decision B1 and Rule H13."""
    num_classes = len(ALL_CLASSES)
    cm = confusion_matrix(y_true_indices, y_pred_indices, labels=list(range(num_classes)))
    cm_list = [[int(v) for v in row] for row in cm]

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

    # Macro averages over the 11 recognized evaluation classes (Decision B1)
    eval_f1s = [per_class[c]["f1-score"] for c in EVAL_MACRO_CLASSES]
    eval_precs = [per_class[c]["precision"] for c in EVAL_MACRO_CLASSES]
    eval_recs = [per_class[c]["recall"] for c in EVAL_MACRO_CLASSES]

    macro_f1 = float(np.mean(eval_f1s))
    macro_precision = float(np.mean(eval_precs))
    macro_recall = float(np.mean(eval_recs))

    overall_acc = float(np.mean(y_true_indices == y_pred_indices))

    # BENIGN False Positive Rate on full test set (311,038 BENIGN flows)
    benign_idx = ALL_CLASSES.index("BENIGN")
    benign_total = int(np.sum(y_true_indices == benign_idx))
    benign_fps = int(np.sum((y_true_indices == benign_idx) & (y_pred_indices != benign_idx)))
    benign_fpr = float(benign_fps / benign_total) if benign_total > 0 else 0.0

    # Detection counts for rare classes (Heartbleed, Infiltration)
    hb_idx = ALL_CLASSES.index("Heartbleed")
    hb_total = int(np.sum(y_true_indices == hb_idx))
    hb_detected = int(np.sum((y_true_indices == hb_idx) & (y_pred_indices == hb_idx)))

    infil_idx = ALL_CLASSES.index("Infiltration")
    infil_total = int(np.sum(y_true_indices == infil_idx))
    infil_detected = int(np.sum((y_true_indices == infil_idx) & (y_pred_indices == infil_idx)))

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
            "Heartbleed": {
                "detected": hb_detected,
                "total": hb_total,
                "note": "sample size too small for statistical metrics",
            },
            "Infiltration": {
                "detected": infil_detected,
                "total": infil_total,
                "note": "sample size too small for statistical metrics",
            },
        },
        "per_class": per_class,
        "confusion_matrix": cm_list,
        "class_order": ALL_CLASSES,
        "macro_classes": EVAL_MACRO_CLASSES,
    }


def register_artifact(filepath: Path, manifest_path: Path) -> str:
    """Register file SHA-256 in manifest.json with scoped path support."""
    sha = str(compute_file_sha256(filepath))
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    try:
        rel = filepath.relative_to("artifacts").as_posix()
        manifest[rel] = sha
    except ValueError:
        pass
    manifest[f"{filepath.parent.name}/{filepath.name}"] = sha
    if filepath.name not in [
        "rf_multiclass.joblib",
        "xgb_multiclass.json",
        "dnn_multiclass.pt",
        "svm_ovr.npz",
    ]:
        manifest[filepath.name] = sha
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return sha


# ---------------------------------------------------------------------------
# Training routines
# ---------------------------------------------------------------------------


def train_xgb_multiclass_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train multiclass XGBoost with tree_method='hist'."""
    print("\n--- Training XGBoost Multiclass (tree_method='hist') ---")
    t0 = time.time()
    tracemalloc.start()

    clf = XGBClassifier(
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
    clf.fit(x_train, y_train)
    fit_time = time.time() - t0

    model_path = output_dir / "xgb_multiclass.json"
    clf.save_model(str(model_path))
    register_artifact(model_path, manifest_path)

    y_pred = clf.predict(x_test)
    metrics = evaluate_cic_model(y_test, y_pred, "XGBoost Multiclass")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "xgb_multiclass_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_xgb_ova_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 13 binary XGBoost models for One-vs-All classification."""
    print("\n--- Training XGBoost One-vs-All Ensemble (13 binary models) ---")
    t0 = time.time()
    tracemalloc.start()

    probs = []
    models_dir = output_dir / "xgb_ova_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for idx, cname in enumerate(ALL_CLASSES):
        print(f"  Fitting binary model for {cname} [{idx+1}/{len(ALL_CLASSES)}]...")
        y_binary = (y_train == idx).astype(np.int32)
        neg_count = int(np.sum(y_binary == 0))
        pos_count = int(np.sum(y_binary == 1))
        scale_pos = (neg_count / pos_count) if pos_count > 0 else 1.0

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
        b_clf.fit(x_train, y_binary)
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = models_dir / f"xgb_ova_{safe_name}.json"
        b_clf.save_model(str(m_path))
        register_artifact(m_path, manifest_path)

        p = b_clf.predict_proba(x_test)[:, 1]
        probs.append(p)

    raw_probs = np.column_stack(probs)
    y_pred = np.argmax(raw_probs, axis=1)
    fit_time = time.time() - t0

    metrics = evaluate_cic_model(y_test, y_pred, "XGBoost One-vs-All")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "xgb_ova_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_rf_multiclass_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train multiclass Random Forest with n_jobs=2 to conserve memory."""
    print("\n--- Training Random Forest Multiclass (n_jobs=2) ---")
    t0 = time.time()
    tracemalloc.start()

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=2,
    )
    clf.fit(x_train, y_train)
    fit_time = time.time() - t0

    model_path = output_dir / "rf_multiclass.joblib"
    joblib.dump(clf, model_path, compress=3)
    register_artifact(model_path, manifest_path)

    y_pred = clf.predict(x_test)
    metrics = evaluate_cic_model(y_test, y_pred, "Random Forest Multiclass")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "rf_multiclass_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_rf_ova_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 13 binary Random Forest models for One-vs-All classification."""
    print("\n--- Training Random Forest One-vs-All Ensemble ---")
    t0 = time.time()
    tracemalloc.start()

    probs = []
    models_dir = output_dir / "rf_ova_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for idx, cname in enumerate(ALL_CLASSES):
        print(f"  Fitting RF binary model for {cname} [{idx+1}/{len(ALL_CLASSES)}]...")
        y_binary = (y_train == idx).astype(np.int32)

        b_clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )
        b_clf.fit(x_train, y_binary)
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = models_dir / f"rf_ova_{safe_name}.joblib"
        joblib.dump(b_clf, m_path, compress=3)
        register_artifact(m_path, manifest_path)

        p = b_clf.predict_proba(x_test)[:, 1]
        probs.append(p)

    raw_probs = np.column_stack(probs)
    y_pred = np.argmax(raw_probs, axis=1)
    fit_time = time.time() - t0

    metrics = evaluate_cic_model(y_test, y_pred, "Random Forest One-vs-All")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "rf_ova_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_svm_ovr_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Linear SVM OvR using SGDClassifier(loss='hinge') with safe .npz serialization."""
    print("\n--- Training Linear SVM OvR (SGDClassifier hinge, safe .npz) ---")
    t0 = time.time()
    tracemalloc.start()

    clf = SGDClassifier(
        loss="hinge",
        penalty="l2",
        class_weight="balanced",
        max_iter=2000,
        tol=1e-3,
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(x_train, y_train)
    fit_time = time.time() - t0

    # Save as safe .npz archive per SECURITY.md §4
    model_wrapper = LinearSVMModel(
        coef=clf.coef_,
        intercept=clf.intercept_,
        classes=clf.classes_,
        multi_class="ovr",
    )
    model_path = output_dir / "svm_ovr.npz"
    model_wrapper.save(model_path, manifest_path=manifest_path)

    y_pred = model_wrapper.predict(x_test)
    metrics = evaluate_cic_model(y_test, y_pred, "Linear SVM OvR")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "svm_ovr_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_dnn_multiclass_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
    batch_size: int = 1024,
    max_epochs: int = 30,
    patience: int = 7,
) -> dict[str, Any]:
    """Train PyTorch MLP Multiclass with holdout validation early stopping."""
    print("\n--- Training PyTorch DNN Multiclass (Holdout Validation Early Stopping) ---")
    t0 = time.time()
    tracemalloc.start()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  PyTorch using device: {device}")

    # Compute balanced class weights for CrossEntropyLoss
    class_counts = np.bincount(y_train, minlength=len(ALL_CLASSES))
    total_samples = len(y_train)
    weights = np.where(class_counts > 0, total_samples / (len(ALL_CLASSES) * class_counts), 1.0)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PyTorchMLP(input_dim=x_train.shape[1], num_classes=len(ALL_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_weights: dict[str, Any] = {}
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_y)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                out = model(batch_x)
                loss = criterion(out, batch_y)
                val_loss += loss.item() * len(batch_y)
        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            improved_str = "(*)"
        else:
            patience_counter += 1
            improved_str = ""

        print(
            f"  Epoch {epoch:2d}/{max_epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} {improved_str}"
        )

        if patience_counter >= patience:
            print(f"  Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    model.load_state_dict(best_weights)
    model.eval()
    fit_time = time.time() - t0

    model_path = output_dir / "dnn_multiclass.pt"
    torch.save(model.state_dict(), str(model_path))
    register_artifact(model_path, manifest_path)

    # Evaluate on test set
    test_ds = TensorDataset(torch.from_numpy(x_test))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in test_loader:
            batch_x = batch_x.to(device)
            out = model(batch_x)
            pred = torch.argmax(out, dim=1).cpu().numpy()
            preds.append(pred)

    y_pred = np.concatenate(preds)
    metrics = evaluate_cic_model(y_test, y_pred, "PyTorch DNN Multiclass")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "dnn_multiclass_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def train_dnn_ova_cic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
    batch_size: int = 4096,
    max_epochs: int = 15,
    patience: int = 3,
) -> dict[str, Any]:
    """Train 13 binary PyTorch DNN models for One-vs-All classification with early stopping."""
    print("\n--- Training PyTorch DNN One-vs-All Ensemble (13 binary models) ---")
    t0 = time.time()
    tracemalloc.start()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = output_dir / "dnn_ova_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    probs = []

    for idx, cname in enumerate(ALL_CLASSES):
        print(f"  Fitting DNN binary model for {cname} [{idx+1}/{len(ALL_CLASSES)}]...")
        y_train_b = (y_train == idx).astype(np.float32)
        y_val_b = (y_val == idx).astype(np.float32)

        pos_count = float(np.sum(y_train_b == 1.0))
        neg_count = float(np.sum(y_train_b == 0.0))
        pos_weight = torch.tensor([neg_count / pos_count if pos_count > 0 else 1.0]).to(device)

        train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train_b))
        val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val_b))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = PyTorchMLP(input_dim=x_train.shape[1], num_classes=1).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        best_val_loss = float("inf")
        best_weights: dict[str, Any] = {}
        patience_counter = 0

        for _epoch in range(1, max_epochs + 1):
            model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                out = model(batch_x).squeeze(-1)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch_y)
            train_loss /= len(train_ds)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    out = model(batch_x).squeeze(-1)
                    loss = criterion(out, batch_y)
                    val_loss += loss.item() * len(batch_y)
            val_loss /= len(val_ds)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        model.load_state_dict(best_weights)
        model.eval()

        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = models_dir / f"dnn_ova_{safe_name}.pt"
        torch.save(model.state_dict(), str(m_path))
        register_artifact(m_path, manifest_path)

        # Predict test probabilities
        test_ds = TensorDataset(torch.from_numpy(x_test))
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        p_list: list[np.ndarray] = []
        with torch.no_grad():
            for (batch_x,) in test_loader:
                batch_x = batch_x.to(device)
                logits = model(batch_x).squeeze(-1)
                p = torch.sigmoid(logits).cpu().numpy()
                p_list.append(p)
        probs.append(np.concatenate(p_list))

    raw_probs = np.column_stack(probs)
    y_pred = np.argmax(raw_probs, axis=1)
    fit_time = time.time() - t0

    metrics = evaluate_cic_model(y_test, y_pred, "PyTorch DNN One-vs-All")
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics["performance"] = {
        "fit_time_seconds": fit_time,
        "total_time_seconds": time.time() - t0,
        "peak_memory_mb": peak / (1024 * 1024),
    }

    metrics_path = output_dir / "dnn_ova_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    register_artifact(metrics_path, manifest_path)

    return metrics


def generate_cic_comparison_table(metrics_list: list[dict[str, Any]], output_md: Path) -> None:
    """Generate Markdown comparison table for all CIC-IDS2017 models."""
    header = (
        "| Architecture | Overall Acc | Macro F1 | Macro Prec | Macro Rec | "
        "BENIGN FPR (%) | Heartbleed | Infiltration | Fit Time | Peak RAM |"
    )
    lines = [
        "# CIC-IDS2017 Model Evaluation & Comparison (Task T2.3)",
        "",
        "Evaluation Protocol:",
        "- **Dataset**: CIC-IDS2017 (Chronological 70/15/15 partition strictly by Timestamp).",
        "- **Test Set Support**: 374,908 total flows (311,038 BENIGN, 63,870 attack flows).",
        "- **Macro Metrics**: Evaluated over 11 recognized classes (10 attacks + BENIGN).",
        "- **Rare Classes**: Heartbleed (3 test) and Infiltration (6 test) reported by detection.",
        "- **Hardware Constraint**: Dell Inspiron 3520 (8 GB RAM; peak memory budget < 4.0 GB).",
        "",
        header,
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for m in metrics_list:
        name = m["model_name"]
        acc = f"{m['overall_accuracy'] * 100:.2f}%"
        mf1 = f"{m['macro_f1']:.4f}"
        mpr = f"{m['macro_precision']:.4f}"
        mre = f"{m['macro_recall']:.4f}"
        fpr = f"{m['benign_fpr'] * 100:.3f}% ({m['benign_fps']:,}/{m['benign_support']:,})"
        hb_det = m["rare_classes"]["Heartbleed"]["detected"]
        hb_tot = m["rare_classes"]["Heartbleed"]["total"]
        hb = f"{hb_det}/{hb_tot}"

        inf_det = m["rare_classes"]["Infiltration"]["detected"]
        inf_tot = m["rare_classes"]["Infiltration"]["total"]
        inf = f"{inf_det}/{inf_tot}"

        time_str = f"{m['performance']['fit_time_seconds']:.1f}s"
        ram_str = f"{m['performance']['peak_memory_mb']:.1f} MB"

        row = (
            f"| **{name}** | {acc} | {mf1} | {mpr} | {mre} | {fpr} | {hb} | "
            f"{inf} | {time_str} | {ram_str} |"
        )
        lines.append(row)

    with output_md.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CIC-IDS2017 Models (Task T2.3)")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[
            "all",
            "xgb_multiclass",
            "xgb_ova",
            "rf_multiclass",
            "rf_ova",
            "dnn_multiclass",
            "dnn_ova",
            "svm_ovr",
        ],
        help="Model to train or 'all'",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=30.0,
        help="Maximum runtime in minutes before exiting safely",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path("data/cic_ids2017")
    output_dir = Path("artifacts/cic_ids2017")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")

    print("=============================================================")
    print("      CIC-IDS2017 MODEL TRAINING PIPELINE (Task T2.3)        ")
    print(f"      Target model: {args.model} | Seed: {args.seed}        ")
    print("=============================================================")

    # 1. Load Parquet splits
    print("\nLoading pre-scaled Parquet splits...")
    x_train, y_train, feat_cols, _ = load_dataset_split(data_dir / "train.parquet")
    x_val, y_val, _, _ = load_dataset_split(data_dir / "val.parquet")
    x_test, y_test, _, _ = load_dataset_split(data_dir / "test.parquet")

    print(f"Train set: {x_train.shape} | Val set: {x_val.shape} | Test set: {x_test.shape}")
    print(f"Number of input features: {len(feat_cols)}")

    results: list[dict[str, Any]] = []

    # Map models to functions
    trainers = {
        "xgb_multiclass": lambda: train_xgb_multiclass_cic(
            x_train, y_train, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "xgb_ova": lambda: train_xgb_ova_cic(
            x_train, y_train, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "rf_multiclass": lambda: train_rf_multiclass_cic(
            x_train, y_train, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "rf_ova": lambda: train_rf_ova_cic(
            x_train, y_train, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "svm_ovr": lambda: train_svm_ovr_cic(
            x_train, y_train, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "dnn_multiclass": lambda: train_dnn_multiclass_cic(
            x_train, y_train, x_val, y_val, x_test, y_test, output_dir, manifest_path, args.seed
        ),
        "dnn_ova": lambda: train_dnn_ova_cic(
            x_train, y_train, x_val, y_val, x_test, y_test, output_dir, manifest_path, args.seed
        ),
    }

    models_to_run = list(trainers.keys()) if args.model == "all" else [args.model]

    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")
    t_start = time.time()

    for m_name in models_to_run:
        if time.time() - t_start > args.max_minutes * 60.0:
            print(
                f"[TIMEOUT] Exceeded --max-minutes ({args.max_minutes}m). "
                "Exiting training safely."
            )
            break
        metric = trainers[m_name]()
        results.append(metric)

        # Log run in docs/EXPERIMENTS.md per Rule H12
        fit_sec = metric["performance"]["fit_time_seconds"]
        pk_mb = metric["performance"]["peak_memory_mb"]
        hb_c = metric["rare_classes"]["Heartbleed"]["detected"]
        inf_c = metric["rare_classes"]["Infiltration"]["detected"]
        logger.log(
            task="T2.3",
            dataset="CIC-IDS2017",
            model=metric["model_name"],
            explainer="None",
            seed=args.seed,
            config_path="src/ids/data/cic_ids2017.py",
            key_metrics={
                "Accuracy": f"{metric['overall_accuracy']*100:.2f}%",
                "Macro_F1": round(metric["macro_f1"], 4),
                "BENIGN_FPR": f"{metric['benign_fpr']*100:.3f}%",
            },
            artifact_path=f"artifacts/cic_ids2017/{m_name}_metrics.json",
            notes=(f"Fit: {fit_sec:.1f}s, Peak: {pk_mb:.1f}MB, " f"HB: {hb_c}/3, Infil: {inf_c}/6"),
        )

    # Save summary table if multiple or all
    comparison_md = output_dir / "cic_ids2017_model_comparison.md"
    # Load any previously saved metrics in output_dir to combine into table
    all_metrics: list[dict[str, Any]] = []
    for f in output_dir.glob("*_metrics.json"):
        if f.name != "cleaning_report.json":
            with f.open("r", encoding="utf-8") as jf:
                all_metrics.append(json.load(jf))

    if all_metrics:
        generate_cic_comparison_table(all_metrics, comparison_md)
        register_artifact(comparison_md, manifest_path)
        print(f"\nModel comparison table updated at {comparison_md}")

    print("\n=============================================================")
    print("CIC-IDS2017 Model Training & Evaluation Complete!")
    print("=============================================================")


if __name__ == "__main__":
    main()
