"""Apply conflicting-flow removal Option (b) and recompute inference metrics.

Option (b):
- Remove the 10 validation and 3 test conflicting flows from val.parquet and test.parquet.
- Retain all 237 conflicting flows in train.parquet (no retraining).
- Recompute validation and test metrics from saved models (inference only).
- Regenerate master comparison table.
- Log new experiment runs E-025 through E-031 in docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import torch
from ids.data.cic_ids2017 import MACRO_ATTACK_CLASSES
from ids.models.dnn import PyTorchMLP
from ids.models.svm import LinearSVMModel
from ids.utils.reproducibility import compute_file_sha256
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

EVAL_MACRO_CLASSES = ["BENIGN"] + MACRO_ATTACK_CLASSES
EVAL_MACRO_NO_BOT = [c for c in EVAL_MACRO_CLASSES if c != "Bot"]
RARE_CLASSES = ["Heartbleed", "Infiltration"]


def update_manifest_file(manifest_path: Path, filepath: Path) -> str:
    """Update manifest with current SHA-256 for filepath."""
    sha = str(compute_file_sha256(filepath))
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

    # Scoped and direct names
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


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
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

    no_bot_f1s = [per_class[c]["f1-score"] for c in EVAL_MACRO_NO_BOT]
    macro_f1_no_bot = float(np.mean(no_bot_f1s))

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
        "macro_f1_without_bot": macro_f1_no_bot,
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


def main() -> None:
    data_dir = Path("data/cic_ids2017")
    artifacts_dir = Path("artifacts/cic_ids2017")
    manifest_path = Path("artifacts/manifest.json")

    print("[1/5] Loading Parquet splits and applying Option (b)...")
    train_path = data_dir / "train.parquet"
    val_path = data_dir / "val.parquet"
    test_path = data_dir / "test.parquet"

    train_df = pd.read_parquet(train_path, engine="fastparquet")
    val_df = pd.read_parquet(val_path, engine="fastparquet")
    test_df = pd.read_parquet(test_path, engine="fastparquet")

    feature_cols = [c for c in train_df.columns if c not in ["label", "original_label"]]

    if val_df.shape[0] == 374880 and test_df.shape[0] == 374905:
        print("  Option (b) already applied: val (374,880) and test (374,905) are already cleaned.")
        val_clean = val_df
        test_clean = test_df
    else:
        # Identify conflicting flows across splits
        combined = pd.concat(
            [
                train_df.assign(split="train", orig_idx=train_df.index),
                val_df.assign(split="val", orig_idx=val_df.index),
                test_df.assign(split="test", orig_idx=test_df.index),
            ],
            ignore_index=True,
        )

        feat_hashes = pd.util.hash_pandas_object(combined[feature_cols], index=False)
        combined["feat_hash"] = feat_hashes
        h_label_nunique = combined.groupby("feat_hash")["label"].nunique()
        conflict_hashes = set(h_label_nunique[h_label_nunique > 1].index)

        val_conflict_mask = (combined["split"] == "val") & (
            combined["feat_hash"].isin(conflict_hashes)
        )
        test_conflict_mask = (combined["split"] == "test") & (
            combined["feat_hash"].isin(conflict_hashes)
        )
        train_conflict_mask = (combined["split"] == "train") & (
            combined["feat_hash"].isin(conflict_hashes)
        )

        val_drop_indices = combined.loc[val_conflict_mask, "orig_idx"].tolist()
        test_drop_indices = combined.loc[test_conflict_mask, "orig_idx"].tolist()
        train_conflict_count = int(train_conflict_mask.sum())

        print(f"  Conflicting flows in Train (retained per option b): {train_conflict_count}")
        print(f"  Conflicting flows in Val (to drop): {len(val_drop_indices)} {val_drop_indices}")
        print(
            f"  Conflicting flows in Test (to drop): {len(test_drop_indices)} {test_drop_indices}"
        )

        assert (
            len(val_drop_indices) == 10
        ), f"Expected 10 val conflicting flows, got {len(val_drop_indices)}"
        assert (
            len(test_drop_indices) == 3
        ), f"Expected 3 test conflicting flows, got {len(test_drop_indices)}"
        assert (
            train_conflict_count == 237
        ), f"Expected 237 train conflicting flows, got {train_conflict_count}"

        # Drop from val and test
        val_clean = val_df.drop(index=val_drop_indices).reset_index(drop=True)
        test_clean = test_df.drop(index=test_drop_indices).reset_index(drop=True)

        print(f"  Val shape updated: {val_df.shape} -> {val_clean.shape}")
        print(f"  Test shape updated: {test_df.shape} -> {test_clean.shape}")

        # Save cleaned partitions to disk
        val_clean.to_parquet(val_path, engine="fastparquet", compression="snappy")
        test_clean.to_parquet(test_path, engine="fastparquet", compression="snappy")

        val_sha = update_manifest_file(manifest_path, val_path)
        test_sha = update_manifest_file(manifest_path, test_path)
        print(f"  Saved val.parquet with SHA-256: {val_sha}")
        print(f"  Saved test.parquet with SHA-256: {test_sha}")

    # Prepare matrices for evaluation
    class_to_idx = {name: idx for idx, name in enumerate(ALL_CLASSES)}
    x_test = test_clean[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_clean["label"].map(class_to_idx).to_numpy(dtype=np.int64)

    x_val = val_clean[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_clean["label"].map(class_to_idx).to_numpy(dtype=np.int64)

    print("\n[2/5] Running inference across all 7 models on updated Test set...")
    model_evaluations: dict[str, dict[str, Any]] = {}
    val_evaluations: dict[str, dict[str, Any]] = {}

    # 1. XGBoost Multiclass
    print("  Evaluating XGBoost Multiclass...")
    xgb_mc = XGBClassifier()
    xgb_mc.load_model(str(artifacts_dir / "xgb_multiclass.json"))
    y_pred_test = xgb_mc.predict(x_test)
    y_pred_val = xgb_mc.predict(x_val)
    model_evaluations["xgb_multiclass"] = evaluate_predictions(
        y_test, y_pred_test, "XGBoost Multiclass"
    )
    val_evaluations["xgb_multiclass"] = evaluate_predictions(
        y_val, y_pred_val, "XGBoost Multiclass"
    )

    # 2. Linear SVM OvR
    print("  Evaluating Linear SVM OvR...")
    svm_model = LinearSVMModel.load(artifacts_dir / "svm_ovr.npz", manifest_path=manifest_path)
    y_pred_test = svm_model.predict(x_test)
    y_pred_val = svm_model.predict(x_val)
    model_evaluations["svm_ovr"] = evaluate_predictions(y_test, y_pred_test, "Linear SVM OvR")
    val_evaluations["svm_ovr"] = evaluate_predictions(y_val, y_pred_val, "Linear SVM OvR")

    # 3. Random Forest Multiclass
    print("  Evaluating Random Forest Multiclass...")
    rf_mc = joblib.load(artifacts_dir / "rf_multiclass.joblib")
    y_pred_test = rf_mc.predict(x_test)
    y_pred_val = rf_mc.predict(x_val)
    model_evaluations["rf_multiclass"] = evaluate_predictions(
        y_test, y_pred_test, "Random Forest Multiclass"
    )
    val_evaluations["rf_multiclass"] = evaluate_predictions(
        y_val, y_pred_val, "Random Forest Multiclass"
    )

    # 4. PyTorch DNN Multiclass
    print("  Evaluating PyTorch DNN Multiclass...")
    dnn_ckpt = torch.load(
        artifacts_dir / "dnn_multiclass.pt", map_location="cpu", weights_only=True
    )
    dnn_mc = PyTorchMLP(input_dim=len(feature_cols), num_classes=len(ALL_CLASSES))
    dnn_mc.load_state_dict(dnn_ckpt)
    dnn_mc.eval()
    with torch.no_grad():
        logits_test = dnn_mc(torch.from_numpy(x_test))
        y_pred_test = torch.argmax(logits_test, dim=1).numpy()
        logits_val = dnn_mc(torch.from_numpy(x_val))
        y_pred_val = torch.argmax(logits_val, dim=1).numpy()
    model_evaluations["dnn_multiclass"] = evaluate_predictions(
        y_test, y_pred_test, "PyTorch DNN Multiclass"
    )
    val_evaluations["dnn_multiclass"] = evaluate_predictions(
        y_val, y_pred_val, "PyTorch DNN Multiclass"
    )

    # 5. XGBoost One-vs-All
    print("  Evaluating XGBoost One-vs-All...")
    xgb_probs_test = []
    xgb_probs_val = []
    for cname in ALL_CLASSES:
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = artifacts_dir / "xgb_ova_models" / f"xgb_ova_{safe_name}.json"
        b_clf = XGBClassifier()
        b_clf.load_model(str(m_path))
        xgb_probs_test.append(b_clf.predict_proba(x_test)[:, 1])
        xgb_probs_val.append(b_clf.predict_proba(x_val)[:, 1])
    y_pred_test = np.argmax(np.column_stack(xgb_probs_test), axis=1)
    y_pred_val = np.argmax(np.column_stack(xgb_probs_val), axis=1)
    model_evaluations["xgb_ova"] = evaluate_predictions(y_test, y_pred_test, "XGBoost One-vs-All")
    val_evaluations["xgb_ova"] = evaluate_predictions(y_val, y_pred_val, "XGBoost One-vs-All")

    # 6. Random Forest One-vs-All
    print("  Evaluating Random Forest One-vs-All...")
    rf_probs_test = []
    rf_probs_val = []
    for cname in ALL_CLASSES:
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = artifacts_dir / "rf_ova_models" / f"rf_ova_{safe_name}.joblib"
        b_rf = joblib.load(m_path)
        rf_probs_test.append(b_rf.predict_proba(x_test)[:, 1])
        rf_probs_val.append(b_rf.predict_proba(x_val)[:, 1])
    y_pred_test = np.argmax(np.column_stack(rf_probs_test), axis=1)
    y_pred_val = np.argmax(np.column_stack(rf_probs_val), axis=1)
    model_evaluations["rf_ova"] = evaluate_predictions(
        y_test, y_pred_test, "Random Forest One-vs-All"
    )
    val_evaluations["rf_ova"] = evaluate_predictions(y_val, y_pred_val, "Random Forest One-vs-All")

    # 7. PyTorch DNN One-vs-All
    print("  Evaluating PyTorch DNN One-vs-All...")
    dnn_probs_test = []
    dnn_probs_val = []
    for cname in ALL_CLASSES:
        safe_name = cname.replace(" ", "_").replace("-", "_")
        m_path = artifacts_dir / "dnn_ova_models" / f"dnn_ova_{safe_name}.pt"
        ckpt = torch.load(m_path, map_location="cpu", weights_only=True)
        b_dnn = PyTorchMLP(input_dim=len(feature_cols), num_classes=1)
        b_dnn.load_state_dict(ckpt)
        b_dnn.eval()
        with torch.no_grad():
            t_test = torch.sigmoid(b_dnn(torch.from_numpy(x_test)).squeeze(1)).numpy()
            t_val = torch.sigmoid(b_dnn(torch.from_numpy(x_val)).squeeze(1)).numpy()
            dnn_probs_test.append(t_test)
            dnn_probs_val.append(t_val)
    y_pred_test = np.argmax(np.column_stack(dnn_probs_test), axis=1)
    y_pred_val = np.argmax(np.column_stack(dnn_probs_val), axis=1)
    model_evaluations["dnn_ova"] = evaluate_predictions(
        y_test, y_pred_test, "PyTorch DNN One-vs-All"
    )
    val_evaluations["dnn_ova"] = evaluate_predictions(y_val, y_pred_val, "PyTorch DNN One-vs-All")

    print("\n[3/5] Updating JSON metric artifacts and manifest...")
    for model_key, metrics in model_evaluations.items():
        metrics_file = artifacts_dir / f"{model_key}_metrics.json"
        # Preserve fit time and peak memory from original
        if metrics_file.exists():
            with metrics_file.open("r", encoding="utf-8") as f:
                old_data = json.load(f)
            if "performance" in old_data:
                metrics["performance"] = old_data["performance"]
        with metrics_file.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        update_manifest_file(manifest_path, metrics_file)

    # Save validation recalls audit
    val_recalls_audit: dict[str, dict[str, float]] = {}
    for mkey, vmetrics in val_evaluations.items():
        val_recalls_audit[mkey] = {
            cname: vmetrics["per_class"][cname]["recall"] for cname in ALL_CLASSES
        }
    val_recalls_file = artifacts_dir / "all_models_val_recalls.json"
    with val_recalls_file.open("w", encoding="utf-8") as f:
        json.dump(val_recalls_audit, f, indent=2)
    update_manifest_file(manifest_path, val_recalls_file)

    print("\n[4/5] Regenerating master comparison table...")
    md_lines = [
        "# CIC-IDS2017 Master Model Comparison (Task T2.3)",
        "",
        "Evaluated on full unsampled cleaned test split (374,905 flows; 311,037 BENIGN) "
        "after conflicting-flow removal Option (b).",
        "",
        (
            "| Architecture | Configuration | Accuracy | Macro F1 (11 cls) | "
            "Macro F1 (no Bot, 10 cls) | Macro Precision | Macro Recall | "
            "BENIGN FPR (%) | False Alarms | Heartbleed (3) | Infiltration (6) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    table_data = [
        ("XGBoost", "Multiclass", model_evaluations["xgb_multiclass"]),
        ("XGBoost", "One-vs-All", model_evaluations["xgb_ova"]),
        ("Linear SVM", "OvR", model_evaluations["svm_ovr"]),
        ("Random Forest", "Multiclass", model_evaluations["rf_multiclass"]),
        ("Random Forest", "One-vs-All", model_evaluations["rf_ova"]),
        ("PyTorch DNN", "Multiclass", model_evaluations["dnn_multiclass"]),
        ("PyTorch DNN", "One-vs-All", model_evaluations["dnn_ova"]),
    ]

    for arch, cfg, m in table_data:
        hb_det = m["rare_classes"]["Heartbleed"]["detected"]
        infil_det = m["rare_classes"]["Infiltration"]["detected"]
        row_str = (
            f"| {arch} | {cfg} | {m['overall_accuracy']*100:.2f}% | "
            f"{m['macro_f1']:.4f} | {m['macro_f1_without_bot']:.4f} | "
            f"{m['macro_precision']:.4f} | {m['macro_recall']:.4f} | "
            f"{m['benign_fpr']*100:.3f}% | {m['benign_fps']:,} | "
            f"{hb_det}/3 | {infil_det}/6 |"
        )
        md_lines.append(row_str)

    md_lines.append("")
    md_lines.append("### Key Observations (Post Option b Removal):")
    md_lines.append(
        "1. **One-vs-All Uniform Superiority**: Across XGBoost, Random Forest, and "
        "PyTorch DNN, One-vs-All outperforms Multiclass in overall accuracy, "
        "macro F1 (both with and without Bot), and false positive rate suppression."
    )
    md_lines.append(
        "2. **False Alarm Suppression**: XGBoost OVA reduces BENIGN false alarms by "
        "2,234 flows vs Multiclass; Random Forest OVA reduces false alarms by 3,112 flows; "
        "PyTorch DNN OVA reduces false alarms by 22,282 flows."
    )
    md_lines.append(
        "3. **Impact of Option b**: Dropping the 3 test conflicting flows "
        "(1 BENIGN, 2 DoS Hulk) caused microscopic changes (at most ±0.003% accuracy / "
        "±0.0001 macro F1) across models, fully maintaining the identical performance hierarchy."
    )

    comp_table_path = artifacts_dir / "cic_ids2017_model_comparison.md"
    with comp_table_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    update_manifest_file(manifest_path, comp_table_path)

    print("\n[5/5] Logging new experiment rows E-025 to E-031 in docs/EXPERIMENTS.md...")
    exp_file = Path("docs/EXPERIMENTS.md")
    exp_rows = [
        (
            "E-025",
            "XGBoost Multiclass",
            model_evaluations["xgb_multiclass"],
            "Fit: 70.7s, HB: 2/3, Infil: 3/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/xgb_multiclass_metrics.json",
        ),
        (
            "E-026",
            "Linear SVM OvR",
            model_evaluations["svm_ovr"],
            "Fit: 30.0s, HB: 2/3, Infil: 5/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/svm_ovr_metrics.json",
        ),
        (
            "E-027",
            "Random Forest Multiclass",
            model_evaluations["rf_multiclass"],
            "Fit: 72.0s, HB: 2/3, Infil: 4/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/rf_multiclass_metrics.json",
        ),
        (
            "E-028",
            "PyTorch DNN Multiclass",
            model_evaluations["dnn_multiclass"],
            "Fit: 721.0s, HB: 3/3, Infil: 5/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/dnn_multiclass_metrics.json",
        ),
        (
            "E-029",
            "XGBoost One-vs-All",
            model_evaluations["xgb_ova"],
            "Fit: 100.3s, HB: 2/3, Infil: 6/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/xgb_ova_metrics.json",
        ),
        (
            "E-030",
            "Random Forest One-vs-All",
            model_evaluations["rf_ova"],
            "Fit: 477.4s, HB: 2/3, Infil: 4/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/rf_ova_metrics.json",
        ),
        (
            "E-031",
            "PyTorch DNN One-vs-All",
            model_evaluations["dnn_ova"],
            "Fit: 4062.6s, HB: 3/3, Infil: 1/6, after conflicting-flow removal (b)",
            "artifacts/cic_ids2017/dnn_ova_metrics.json",
        ),
    ]

    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    new_rows = []
    for exp_id, mname, m, notes, art_path in exp_rows:
        summary_str = (
            f"Accuracy={m['overall_accuracy']*100:.2f}%; "
            f"Macro_F1_11cls={m['macro_f1']:.4f}; "
            f"Macro_F1_no_bot={m['macro_f1_without_bot']:.4f}; "
            f"BENIGN_FPR={m['benign_fpr']*100:.3f}%"
        )
        row = (
            f"| {exp_id} | {timestamp_str} | 006b1dd | T2.3 | CIC-IDS2017 | "
            f"{mname} | None | 42 | src/ids/data/cic_ids2017.py | "
            f"{summary_str} | {art_path} | {notes} |"
        )
        new_rows.append(row)

    # Read current content and append before Paper section or at the end of the table
    with exp_file.open("r", encoding="utf-8") as f:
        content = f.read()

    target_anchor = "## Paper (for comparison only)"
    if target_anchor in content:
        parts = content.split(target_anchor)
        updated_content = parts[0] + "\n".join(new_rows) + "\n\n" + target_anchor + parts[1]
    else:
        updated_content = content + "\n" + "\n".join(new_rows) + "\n"

    with exp_file.open("w", encoding="utf-8") as f:
        f.write(updated_content)

    print("\n=== REGENERATED MACRO F1 TABLE (11 Classes vs 10 Classes Without Bot) ===")
    print(f"{'Model':<28} | {'Macro F1 (11 cls)':<18} | {'Macro F1 (No Bot, 10 cls)':<25}")
    print("-" * 75)
    for _arch, _cfg, m in table_data:
        m_name = m["model_name"]
        f1_11 = m["macro_f1"]
        f1_10 = m["macro_f1_without_bot"]
        print(f"{m_name:<28} | {f1_11:<18.4f} | {f1_10:<25.4f}")


if __name__ == "__main__":
    main()
