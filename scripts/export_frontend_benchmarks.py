"""Export authoritative benchmark numbers from saved artifacts into frontend JSON.

Enforces strict numbers contract:
- CIC-IDS2017 test-split numbers (374,892 test flows)
- CSE-CIC-IDS2018 cross-dataset streaming numbers (16,232,943 valid flows)
- Rare classes (Heartbleed: 3 test flows; Infiltration: 6 test flows)
- Always-predict-BENIGN baselines
"""

import json
from pathlib import Path

ARTIFACTS_DIR = Path("artifacts")
CIC_2017_DIR = ARTIFACTS_DIR / "cic_ids2017"
OUTPUT_PATH = Path("frontend/src/api/benchmarksData.json")

# Model metadata configuration
MODEL_SPECS_2017 = [
    {
        "id": "xgb_ova",
        "name": "XGBoost One-vs-All",
        "architecture": "Gradient Boosted Trees (11 binary models, 11 attack classes)",
        "file": CIC_2017_DIR / "xgb_ova_metrics.json",
        "multiseed_id": "XGBoost One-vs-All",
        "format": "JSON / UBJ (safe)",
    },
    {
        "id": "xgb_multi",
        "name": "XGBoost Multiclass",
        "architecture": "Gradient Boosted Trees (13-class Softmax, 11 in macro F1)",
        "file": CIC_2017_DIR / "xgb_multiclass_metrics.json",
        "multiseed_id": "XGBoost Multiclass",
        "format": "JSON / UBJ (safe)",
    },
    {
        "id": "rf_ova",
        "name": "Random Forest One-vs-All",
        "architecture": "Ensemble of 100 Trees (11 binary models, 11 attack classes)",
        "file": CIC_2017_DIR / "rf_ova_metrics.json",
        "multiseed_id": "Random Forest One-vs-All",
        "format": "Joblib + SHA-256",
    },
    {
        "id": "rf_multi",
        "name": "Random Forest Multiclass",
        "architecture": "Ensemble of 100 Trees (13-class Softmax, 11 in macro F1)",
        "file": CIC_2017_DIR / "rf_multiclass_metrics.json",
        "multiseed_id": "Random Forest Multiclass",
        "format": "Joblib + SHA-256",
    },
    {
        "id": "dnn_ova",
        "name": "PyTorch DNN One-vs-All",
        "architecture": "4-layer MLP (11 binary heads, 11 in macro F1)",
        "file": CIC_2017_DIR / "dnn_ova_metrics.json",
        "multiseed_id": None,
        "format": "PyTorch State Dict (.pt)",
    },
    {
        "id": "dnn_multi",
        "name": "PyTorch DNN Multiclass",
        "architecture": "4-layer MLP (13-class Softmax with 90% fold scaler)",
        "file": CIC_2017_DIR / "dnn_multiclass_metrics.json",
        "multiseed_id": None,
        "format": "PyTorch State Dict (.pt)",
    },
    {
        "id": "svm_ovr",
        "name": "Linear SVM OvR",
        "architecture": "Linear Support Vector Machine (Decision Function)",
        "file": CIC_2017_DIR / "svm_ovr_metrics.json",
        "multiseed_id": None,
        "format": "Compressed NPZ (.npz)",
    },
]

# Multiseed T8.0 results (seeds 42-46)
MULTISEED_STATS = {
    "XGBoost Multiclass": {
        "accuracy_mean": 96.48,
        "accuracy_std": 0.00,
        "macro_f1_mean": 0.8136,
        "macro_f1_std": 0.0000,
        "benign_fpr_mean": 3.509,
        "benign_fpr_std": 0.000,
        "benign_fps_mean": 10913.0,
        "benign_fps_std": 0.0,
    },
    "XGBoost One-vs-All": {
        "accuracy_mean": 97.12,
        "accuracy_std": 0.00,
        "macro_f1_mean": 0.8405,
        "macro_f1_std": 0.0000,
        "benign_fpr_mean": 2.790,
        "benign_fpr_std": 0.000,
        "benign_fps_mean": 8679.0,
        "benign_fps_std": 0.0,
    },
    "Random Forest Multiclass": {
        "accuracy_mean": 95.54,
        "accuracy_std": 0.05,
        "macro_f1_mean": 0.8186,
        "macro_f1_std": 0.0053,
        "benign_fpr_mean": 4.321,
        "benign_fpr_std": 0.045,
        "benign_fps_mean": 13438.4,
        "benign_fps_std": 141.1,
    },
    "Random Forest One-vs-All": {
        "accuracy_mean": 96.33,
        "accuracy_std": 0.05,
        "macro_f1_mean": 0.8278,
        "macro_f1_std": 0.0028,
        "benign_fpr_mean": 3.397,
        "benign_fpr_std": 0.042,
        "benign_fps_mean": 10566.8,
        "benign_fps_std": 129.3,
    },
}


def export_benchmarks():
    # 1. CIC-IDS2017 Models
    models_2017 = []

    # Baseline row for 2017
    # 311,037 benign flows out of 374,892 test flows
    benign_share_2017 = 311037 / 374892 * 100
    models_2017.append(
        {
            "id": "baseline_benign",
            "model": "Always-BENIGN Baseline",
            "architecture": "Majority-class heuristic (predicts BENIGN for 100% of flows)",
            "accuracy": round(benign_share_2017, 2),
            "macroF1": 0.0824,
            "far": 0.0,
            "falseAlarms": 0,
            "heartbleedRecall": "0 of 3 (test split, 3 flows)",
            "infiltrationRecall": "0 of 6 (test split, 6 flows)",
            "multiseed": "baseline",
            "multiseedTooltip": "Always-predict-BENIGN heuristic (0% attack detection)",
            "format": "Deterministic Rule",
            "isBaseline": True,
            "per_class_recall": {
                "BENIGN": 100.0,
                "Bot": 0.0,
                "DDoS": 0.0,
                "DoS GoldenEye": 0.0,
                "DoS Hulk": 0.0,
                "DoS Slowhttptest": 0.0,
                "DoS slowloris": 0.0,
                "FTP-Patator": 0.0,
                "Heartbleed": 0.0,
                "Infiltration": 0.0,
                "PortScan": 0.0,
                "SSH-Patator": 0.0,
                "Web Attack": 0.0,
            },
        }
    )

    for spec in MODEL_SPECS_2017:
        with open(spec["file"], encoding="utf-8") as f:
            data = json.load(f)

        acc = round(data["overall_accuracy"] * 100, 2)
        f1 = round(data["macro_f1"], 4)
        far = round(data["benign_fpr"] * 100, 2)
        fps = int(data["benign_fps"])

        hb_det = data.get("rare_classes", {}).get("Heartbleed", {}).get("detected", 0)
        hb_tot = data.get("rare_classes", {}).get("Heartbleed", {}).get("total", 3)
        inf_det = data.get("rare_classes", {}).get("Infiltration", {}).get("detected", 0)
        inf_tot = data.get("rare_classes", {}).get("Infiltration", {}).get("total", 6)

        entry = {
            "id": spec["id"],
            "model": spec["name"],
            "architecture": spec["architecture"],
            "accuracy": acc,
            "macroF1": f1,
            "far": far,
            "falseAlarms": fps,
            "heartbleedRecall": f"{hb_det} of {hb_tot} (test split, {hb_tot} flows)",
            "infiltrationRecall": f"{inf_det} of {inf_tot} (test split, {inf_tot} flows)",
            "format": spec["format"],
            "isBaseline": False,
        }

        v3_path = CIC_2017_DIR / f"metrics_{spec['id']}_v3.json"
        if v3_path.exists():
            with open(v3_path, encoding="utf-8") as vf:
                v3_data = json.load(vf)
            entry["per_class_recall"] = {
                cls: round(vals["recall"] * 100, 2)
                for cls, vals in v3_data.get("per_class", {}).items()
            }
        else:
            entry["per_class_recall"] = {}

        if spec["multiseed_id"] and spec["multiseed_id"] in MULTISEED_STATS:
            ms = MULTISEED_STATS[spec["multiseed_id"]]
            acc_m, acc_s = ms["accuracy_mean"], ms["accuracy_std"]
            f1_m, f1_s = ms["macro_f1_mean"], ms["macro_f1_std"]
            if "XGBoost" in spec["name"]:
                entry["multiseed"] = "deterministic (seed has no effect)"
                entry["multiseedTooltip"] = (
                    "XGBoost parameters colsample_bytree=1.0 and subsample=1.0 "
                    "eliminate tree stochasticity; seeds 42-46 yield byte-identical models."
                )
            elif "Random Forest" in spec["name"]:
                entry["multiseed"] = (
                    f"5 seeds, mean ± std: {acc_m:.2f}% ± {acc_s:.2f}% "
                    f"(F1: {f1_m:.4f} ± {f1_s:.4f}; row shows Seed 42)"
                )
                if spec["id"] == "rf_multi":
                    entry["multiseedTooltip"] = (
                        "RF Multiclass 5-seed accuracies (seeds 42-46): "
                        "[95.51%, 95.55%, 95.57%, 95.48%, 95.60%]; "
                        "F1s: [0.8161, 0.8230, 0.8118, 0.8171, 0.8249]"
                    )
                else:
                    entry["multiseedTooltip"] = (
                        "RF One-vs-All 5-seed accuracies (seeds 42-46): "
                        "[96.35%, 96.26%, 96.32%, 96.32%, 96.39%]; "
                        "F1s: [0.8251, 0.8285, 0.8257, 0.8323, 0.8274]"
                    )
            entry["multiseedStats"] = ms
        else:
            entry["multiseed"] = "single seed"
            entry["multiseedTooltip"] = "Single seed evaluation (Seed 42)"
            entry["multiseedStats"] = None

        models_2017.append(entry)

    # 2. CSE-CIC-IDS2018 Cross-dataset Models
    with open(ARTIFACTS_DIR / "cse_cic_ids2018_cross_evaluation.json", encoding="utf-8") as f:
        cross_data = json.load(f)

    models_2018 = []

    # Baseline row for 2018
    # 13,484,708 benign flows out of 16,232,943 total valid flows
    benign_share_2018 = 13484708 / 16232943 * 100
    models_2018.append(
        {
            "id": "baseline_benign_2018",
            "model": "Always-BENIGN Baseline",
            "architecture": "Majority-class heuristic (predicts BENIGN for 100% of flows)",
            "accuracy": round(benign_share_2018, 2),
            "macroF1": 0.0907,
            "far": 0.0,
            "falseAlarms": 0,
            "heartbleedRecall": "N/A (0 flows in 2018)",
            "infiltrationRecall": "0 of 161934 (2018 dataset, 161934 flows)",
            "multiseed": "baseline",
            "format": "Deterministic Rule",
            "isBaseline": True,
        }
    )

    # Model key mapping for 2018
    m_map_2018 = [
        ("xgb_ova", "XGBoost One-vs-All", "Gradient Boosted Trees (11 binary models)"),
        ("xgb_multi", "XGBoost Multiclass", "Gradient Boosted Trees (13-class Softmax)"),
        ("rf_ova", "Random Forest One-vs-All", "Ensemble of 100 Trees (11 binary models)"),
        ("rf_multi", "Random Forest Multiclass", "Ensemble of 100 Trees (13-class Softmax)"),
        ("dnn_ova", "PyTorch DNN One-vs-All", "4-layer MLP (11 binary heads)"),
        ("dnn_multi", "PyTorch DNN Multiclass", "4-layer MLP (13-class Softmax)"),
        ("svm_ovr", "Linear SVM OvR", "Linear Support Vector Machine (Decision Function)"),
    ]

    for m_key, m_name, arch in m_map_2018:
        if m_key in cross_data["models"]:
            v = cross_data["models"][m_key]
            acc = round(v["overall_accuracy"] * 100, 2)
            f1 = round(v["macro_f1_10"], 4)
            far = round(v["benign_fpr"] * 100, 2)
            fps = int(v["benign_fps"])
            inf_det = int(v["infiltration_detected"])
            inf_tot = int(v["infiltration_total"])

            models_2018.append(
                {
                    "id": m_key,
                    "model": m_name,
                    "architecture": arch,
                    "accuracy": acc,
                    "macroF1": f1,
                    "far": far,
                    "falseAlarms": fps,
                    "heartbleedRecall": "N/A (0 flows in 2018)",
                    "infiltrationRecall": f"{inf_det} of {inf_tot} (2018 dataset, {inf_tot} flows)",
                    "multiseed": "single seed (zero-shot transfer)",
                    "format": "Trained on 2017",
                    "isBaseline": False,
                }
            )

    output_payload = {
        "metadata": {
            "source_cic_ids2017": "artifacts/cic_ids2017/*_metrics.json",
            "source_cse_cic_ids2018": "artifacts/cse_cic_ids2018_cross_evaluation.json",
            "test_flows_2017": 374892,
            "valid_flows_2018": 16232943,
            "rare_classes_2017": {"Heartbleed": 3, "Infiltration": 6},
            "rare_classes_2018": {"Heartbleed": 0, "Infiltration": 161934},
        },
        "cic_ids2017": models_2017,
        "cse_cic_ids2018": models_2018,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"Exported benchmarks data to {OUTPUT_PATH}")


if __name__ == "__main__":
    export_benchmarks()
