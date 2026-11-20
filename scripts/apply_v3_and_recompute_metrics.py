"""Create val_v3.parquet and test_v3.parquet, and recompute metrics for all 7 saved models (A7.2).

Adheres strictly to:
- AGENTS.md Rule H1, H2, H11, H14, H16.
- Drops the 13 test rows and 10 val rows matching train fold.
- Keeps train.parquet untouched (598,100 rows).
- Saves NEW files data/cic_ids2017/val_v3.parquet and test_v3.parquet without overwriting old files.
- Updates manifest.json with SHA-256 digests.
- Evaluates all 7 saved CIC-IDS2017 models by inference only.
- Logs new experiment runs in docs/EXPERIMENTS.md as 'after removal of near-duplicate test rows'.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from ids.data.cic_ids2017 import ALL_CLASSES, CLASS_TO_INT, MACRO_ATTACK_CLASSES
from ids.models.dnn import DNNClassifier
from ids.models.svm import LinearSVMModel
from ids.utils.reproducibility import ExperimentLogger, compute_file_sha256, set_seed
from sklearn.metrics import confusion_matrix  # type: ignore[import-untyped]
from xgboost import XGBClassifier  # type: ignore[import-untyped]

EVAL_MACRO_CLASSES = ["BENIGN"] + MACRO_ATTACK_CLASSES


def safe_joblib_load(filepath: Path, manifest_path: Path) -> Any:
    """Load joblib file after verifying SHA-256 against manifest (Rule H16 & SECURITY §4)."""
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    actual_sha = compute_file_sha256(filepath)
    scoped_key = f"{filepath.parent.name}/{filepath.name}"
    posix_key = filepath.as_posix().replace("\\", "/")
    expected_sha = (
        manifest.get(scoped_key) or manifest.get(posix_key) or manifest.get(filepath.name)
    )
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Integrity check failed for {filepath}: expected {expected_sha}, got {actual_sha}"
        )
    return joblib.load(filepath)


def update_manifest_file(manifest_path: Path, filepath: Path) -> str:
    """Update manifest with current SHA-256 for filepath."""
    sha = str(compute_file_sha256(filepath))
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

    manifest[filepath.name] = sha
    manifest[f"{filepath.parent.name}/{filepath.name}"] = sha
    try:
        rel = filepath.relative_to("artifacts").as_posix()
        manifest[rel] = sha
    except ValueError:
        pass

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return sha


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict[str, Any]:
    """Compute per-class and macro metrics adhering to Owner Decision B1."""
    num_classes = len(ALL_CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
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
        "Heartbleed": {"detected": hb_detected, "total": hb_total},
        "Infiltration": {"detected": infil_detected, "total": infil_total},
        "per_class": per_class,
        "confusion_matrix": cm_list,
    }


def main() -> None:
    set_seed(42)
    data_dir = Path("data/cic_ids2017")
    art_dir = Path("artifacts/cic_ids2017")
    manifest_path = Path("artifacts/manifest.json")
    experiments_file = Path("docs/EXPERIMENTS.md")
    logger = ExperimentLogger(experiments_file)

    print("=================================================================")
    print("   CREATE TEST_V3 & VAL_V3 AND RECOMPUTE TEST INFERENCE (A7.2)   ")
    print("=================================================================")

    # 1. Load Parquet splits
    train_path = data_dir / "train.parquet"
    val_path = data_dir / "val.parquet"
    test_path = data_dir / "test.parquet"

    print("\n[1/4] Loading existing train, val, and test partitions...")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    feature_cols = [c for c in train_df.columns if c not in ["label", "original_label"]]
    print(f"  Train flows: {len(train_df):,}")
    print(f"  Val flows:   {len(val_df):,}")
    print(f"  Test flows:  {len(test_df):,}")

    # 2. Identify cross-split leaks against train
    print("\n[2/4] Detecting exact feature collision indices against train...")
    train_hashes = pd.util.hash_pandas_object(train_df[feature_cols], index=False)
    val_hashes = pd.util.hash_pandas_object(val_df[feature_cols], index=False)
    test_hashes = pd.util.hash_pandas_object(test_df[feature_cols], index=False)

    val_cand = val_df[val_hashes.isin(set(train_hashes))]
    val_leak_indices = []
    for vi in val_cand.index:
        v_vec = val_df.loc[vi, feature_cols].to_numpy()
        tr_matches = train_df.loc[train_hashes == val_hashes.loc[vi], feature_cols].to_numpy()
        if np.any(np.all(tr_matches == v_vec, axis=1)):
            val_leak_indices.append(vi)

    test_cand = test_df[test_hashes.isin(set(train_hashes))]
    test_leak_indices = []
    for ti in test_cand.index:
        t_vec = test_df.loc[ti, feature_cols].to_numpy()
        tr_matches = train_df.loc[train_hashes == test_hashes.loc[ti], feature_cols].to_numpy()
        if np.any(np.all(tr_matches == t_vec, axis=1)):
            test_leak_indices.append(ti)

    print(f"  Val leaking rows found:  {len(val_leak_indices)} (indices: {val_leak_indices})")
    print(f"  Test leaking rows found: {len(test_leak_indices)} (indices: {test_leak_indices})")

    assert len(val_leak_indices) == 10, f"Expected 10 val leaks, got {len(val_leak_indices)}"
    assert len(test_leak_indices) == 13, f"Expected 13 test leaks, got {len(test_leak_indices)}"

    # 3. Create NEW val_v3 and test_v3 files
    print("\n[3/4] Writing new val_v3.parquet and test_v3.parquet...")
    val_v3_df = val_df.drop(index=val_leak_indices).reset_index(drop=True)
    test_v3_df = test_df.drop(index=test_leak_indices).reset_index(drop=True)

    val_v3_path = data_dir / "val_v3.parquet"
    test_v3_path = data_dir / "test_v3.parquet"

    val_v3_df.to_parquet(val_v3_path, compression="snappy")
    test_v3_df.to_parquet(test_v3_path, compression="snappy")

    val_sha = update_manifest_file(manifest_path, val_v3_path)
    test_sha = update_manifest_file(manifest_path, test_v3_path)

    print(f"  Saved {val_v3_path.name}: {len(val_v3_df):,} flows (SHA-256: {val_sha})")
    print(f"  Saved {test_v3_path.name}: {len(test_v3_df):,} flows (SHA-256: {test_sha})")

    # 4. Recompute test metrics for all 7 saved models (Before vs After)
    print("\n[4/4] Evaluating all 7 saved CIC-IDS2017 models by inference only...")
    x_test_old = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test_old = np.array([CLASS_TO_INT[c] for c in test_df["label"]], dtype=np.int64)

    x_test_v3 = test_v3_df[feature_cols].to_numpy(dtype=np.float32)
    y_test_v3 = np.array([CLASS_TO_INT[c] for c in test_v3_df["label"]], dtype=np.int64)

    models_info = [
        ("RF Multiclass", "rf_multi", art_dir / "rf_multiclass.joblib"),
        ("RF One-vs-All", "rf_ova", art_dir / "rf_ova_models"),
        ("XGBoost Multiclass", "xgb_multi", art_dir / "xgb_multiclass.json"),
        ("XGBoost One-vs-All", "xgb_ova", art_dir / "xgb_ova_models"),
        ("DNN Multiclass", "dnn_multi", art_dir / "dnn_multiclass.pt"),
        ("DNN One-vs-All", "dnn_ova", art_dir / "dnn_ova_models"),
        ("Linear SVM (OvR)", "svm_ovr", art_dir / "svm_ovr.npz"),
    ]

    before_metrics = {}
    after_metrics = {}

    for m_display, m_code, m_path in models_info:
        print(f"\n--- Evaluating {m_display} ---")
        t0 = time.time()

        # Load model and predict
        if m_code == "rf_multi":
            m = safe_joblib_load(m_path, manifest_path)
            pred_old = m.predict(x_test_old)
            pred_v3 = m.predict(x_test_v3)
        elif m_code == "rf_ova":
            m_dict = {}
            for c in ALL_CLASSES:
                sanitized = c.replace(" ", "_").replace("-", "_")
                m_dict[c] = safe_joblib_load(m_path / f"rf_ova_{sanitized}.joblib", manifest_path)
            scores_old = np.column_stack(
                [m_dict[c].predict_proba(x_test_old)[:, 1] for c in ALL_CLASSES]
            )
            pred_old = np.argmax(scores_old, axis=1)
            scores_v3 = np.column_stack(
                [m_dict[c].predict_proba(x_test_v3)[:, 1] for c in ALL_CLASSES]
            )
            pred_v3 = np.argmax(scores_v3, axis=1)
        elif m_code == "xgb_multi":
            m = XGBClassifier()
            m.load_model(str(m_path))
            pred_old = m.predict(x_test_old)
            pred_v3 = m.predict(x_test_v3)
        elif m_code == "xgb_ova":
            m_dict = {}
            for c in ALL_CLASSES:
                sanitized = c.replace(" ", "_").replace("-", "_")
                clf = XGBClassifier()
                clf.load_model(str(m_path / f"xgb_ova_{sanitized}.json"))
                m_dict[c] = clf
            scores_old = np.column_stack(
                [m_dict[c].predict_proba(x_test_old)[:, 1] for c in ALL_CLASSES]
            )
            pred_old = np.argmax(scores_old, axis=1)
            scores_v3 = np.column_stack(
                [m_dict[c].predict_proba(x_test_v3)[:, 1] for c in ALL_CLASSES]
            )
            pred_v3 = np.argmax(scores_v3, axis=1)
        elif m_code == "dnn_multi":
            m = DNNClassifier.load(m_path, manifest_path=manifest_path)
            pred_old = m.predict(x_test_old)
            pred_v3 = m.predict(x_test_v3)
        elif m_code == "dnn_ova":
            m_dict = {}
            for c in ALL_CLASSES:
                sanitized = c.replace(" ", "_").replace("-", "_")
                m_dict[c] = DNNClassifier.load(
                    m_path / f"dnn_ova_{sanitized}.pt", manifest_path=manifest_path
                )
            scores_old = np.column_stack(
                [m_dict[c].predict_proba(x_test_old)[:, 1] for c in ALL_CLASSES]
            )
            pred_old = np.argmax(scores_old, axis=1)
            scores_v3 = np.column_stack(
                [m_dict[c].predict_proba(x_test_v3)[:, 1] for c in ALL_CLASSES]
            )
            pred_v3 = np.argmax(scores_v3, axis=1)
        elif m_code == "svm_ovr":
            m = LinearSVMModel.load(m_path, manifest_path=manifest_path)
            pred_old = m.predict(x_test_old)
            pred_v3 = m.predict(x_test_v3)
        else:
            raise ValueError(f"Unknown model: {m_code}")

        res_old = evaluate_metrics(y_test_old, pred_old, m_display)
        res_v3 = evaluate_metrics(y_test_v3, pred_v3, m_display)

        before_metrics[m_code] = res_old
        after_metrics[m_code] = res_v3

        print(f"  Elapsed: {time.time() - t0:.1f}s")
        acc_str = (
            f"  Acc: Before={res_old['overall_accuracy']:.6f} -> "
            f"After={res_v3['overall_accuracy']:.6f}"
        )
        print(acc_str)
        print(f"  F1:  Before={res_old['macro_f1']:.6f} -> After={res_v3['macro_f1']:.6f}")
        print(f"  FPR: Before={res_old['benign_fpr']:.6f} -> After={res_v3['benign_fpr']:.6f}")

        # Save artifact json
        metrics_save_path = art_dir / f"metrics_{m_code}_v3.json"
        with metrics_save_path.open("w", encoding="utf-8") as f:
            json.dump(res_v3, f, indent=2)
        update_manifest_file(manifest_path, metrics_save_path)

        # Log in EXPERIMENTS.md
        hb_det = f"{res_v3['Heartbleed']['detected']}/{res_v3['Heartbleed']['total']}"
        inf_det = f"{res_v3['Infiltration']['detected']}/{res_v3['Infiltration']['total']}"
        logger.log(
            task="T2.3",
            dataset="CIC-IDS2017 (Chronological 70/15/15 test_v3)",
            model=m_display,
            explainer="none",
            seed=42,
            config_path="configs/cic_ids2017_models.yaml",
            key_metrics={
                "acc": round(res_v3["overall_accuracy"], 4),
                "macro_f1": round(res_v3["macro_f1"], 4),
                "macro_precision": round(res_v3["macro_precision"], 4),
                "macro_recall": round(res_v3["macro_recall"], 4),
                "benign_fpr": round(res_v3["benign_fpr"], 4),
                "benign_fps": res_v3["benign_fps"],
                "heartbleed_detected": hb_det,
                "infiltration_detected": inf_det,
            },
            artifact_path=str(metrics_save_path),
            notes="after removal of near-duplicate test rows",
        )

    # 5. Build Master Comparison Markdown Table
    print("\n=================================================================")
    print("   CIC-IDS2017 BEFORE / AFTER COMPARISON TABLE (A7.2)            ")
    print("=================================================================")
    header = (
        "| Model | Test Set | Accuracy | Macro F1 | BENIGN FPR | "
        "BENIGN FPs | Heartbleed | Infiltration |\n"
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|"
    )
    rows = []
    for m_display, m_code, _ in models_info:
        bo = before_metrics[m_code]
        ao = after_metrics[m_code]
        hb_b = f"{bo['Heartbleed']['detected']}/{bo['Heartbleed']['total']}"
        inf_b = f"{bo['Infiltration']['detected']}/{bo['Infiltration']['total']}"
        hb_a = f"{ao['Heartbleed']['detected']}/{ao['Heartbleed']['total']}"
        inf_a = f"{ao['Infiltration']['detected']}/{ao['Infiltration']['total']}"
        rows.append(
            f"| {m_display} | Before (test) | {bo['overall_accuracy']:.4f} | "
            f"{bo['macro_f1']:.4f} | {bo['benign_fpr']:.4f} | {bo['benign_fps']} | "
            f"{hb_b} | {inf_b} |"
        )
        rows.append(
            f"| {m_display} | After (test_v3) | {ao['overall_accuracy']:.4f} | "
            f"{ao['macro_f1']:.4f} | {ao['benign_fpr']:.4f} | {ao['benign_fps']} | "
            f"{hb_a} | {inf_a} |"
        )

    table_md = "\n".join([header] + rows)
    print("\n" + table_md)

    with open(
        "artifacts/cic_ids2017/cic_ids2017_leakage_removal_comparison.md", "w", encoding="utf-8"
    ) as f:
        f.write("# CIC-IDS2017 Test Metrics: Before vs After Near-Duplicate Test Row Removal\n\n")
        f.write("Removed 13 test rows matching train fold (`test_v3.parquet`: 374,892 flows).\n\n")
        f.write(table_md + "\n")


if __name__ == "__main__":
    main()
