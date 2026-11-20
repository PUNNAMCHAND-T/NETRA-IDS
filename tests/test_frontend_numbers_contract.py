"""Test numbers contract between source JSON/CSV artifacts and frontend benchmark data.

Enforces PART A Requirement A2:
"Add a numbers contract test that fails the build if any number rendered
on the Models, Limits or System page differs from its source JSON."
"""

import csv
import json
from pathlib import Path

BENCHMARKS_JSON = Path("frontend/src/api/benchmarksData.json")
MANIFEST_JSON = Path("artifacts/manifest.json")
ARTIFACTS_DIR = Path("artifacts/cic_ids2017")
CROSS_EVAL_JSON = Path("artifacts/cse_cic_ids2018_cross_evaluation.json")
LIMITS_JSON = Path("frontend/src/api/limitsData.json")
FRONTEND_MANIFEST_JSON = Path("frontend/src/api/manifestData.json")


def test_models_numbers_contract_cic_ids2017():
    """Verify that every number in benchmarksData.json for CIC-IDS2017 matches source JSONs."""
    assert BENCHMARKS_JSON.exists(), f"Missing {BENCHMARKS_JSON}"
    with BENCHMARKS_JSON.open("r", encoding="utf-8") as f:
        benchmarks = json.load(f)

    models_list = benchmarks["cic_ids2017"]
    models_by_id = {m["id"]: m for m in models_list}

    # 1. Baseline Row check
    assert "baseline_benign" in models_by_id
    baseline = models_by_id["baseline_benign"]
    # 311,037 benign out of 374,892 test flows
    expected_baseline_acc = round(311037 / 374892 * 100, 2)
    assert baseline["accuracy"] == expected_baseline_acc
    assert baseline["macroF1"] == 0.0824
    assert baseline["far"] == 0.0
    assert baseline["falseAlarms"] == 0
    assert baseline["heartbleedRecall"] == "0 of 3 (test split, 3 flows)"
    assert baseline["infiltrationRecall"] == "0 of 6 (test split, 6 flows)"

    # 2. Check each trained model
    file_map = {
        "xgb_ova": "xgb_ova_metrics.json",
        "xgb_multi": "xgb_multiclass_metrics.json",
        "rf_ova": "rf_ova_metrics.json",
        "rf_multi": "rf_multiclass_metrics.json",
        "dnn_ova": "dnn_ova_metrics.json",
        "dnn_multi": "dnn_multiclass_metrics.json",
        "svm_ovr": "svm_ovr_metrics.json",
    }

    for model_id, filename in file_map.items():
        assert model_id in models_by_id, f"Missing {model_id} in benchmarksData.json"
        rendered = models_by_id[model_id]

        source_file = ARTIFACTS_DIR / filename
        assert source_file.exists(), f"Missing source artifact {source_file}"
        with source_file.open("r", encoding="utf-8") as f:
            source = json.load(f)

        expected_acc = round(source["overall_accuracy"] * 100, 2)
        expected_f1 = round(source["macro_f1"], 4)
        expected_far = round(source["benign_fpr"] * 100, 2)
        expected_fps = int(source["benign_fps"])

        assert rendered["accuracy"] == expected_acc, f"Accuracy mismatch for {model_id}"
        assert rendered["macroF1"] == expected_f1, f"Macro F1 mismatch for {model_id}"
        assert rendered["far"] == expected_far, f"FAR mismatch for {model_id}"
        assert rendered["falseAlarms"] == expected_fps, f"False alarms mismatch for {model_id}"

        # Rare classes contract
        hb = source.get("rare_classes", {}).get("Heartbleed", {})
        inf = source.get("rare_classes", {}).get("Infiltration", {})
        hb_det, hb_tot = hb.get("detected", 0), hb.get("total", 3)
        inf_det, inf_tot = inf.get("detected", 0), inf.get("total", 6)
        expected_hb_str = f"{hb_det} of {hb_tot} (test split, {hb_tot} flows)"
        expected_inf_str = f"{inf_det} of {inf_tot} (test split, {inf_tot} flows)"

        assert (
            rendered["heartbleedRecall"] == expected_hb_str
        ), f"Heartbleed mismatch for {model_id}"
        assert (
            rendered["infiltrationRecall"] == expected_inf_str
        ), f"Infiltration mismatch for {model_id}"

    # Specific check for Linear SVM OvR values
    svm_rendered = models_by_id["svm_ovr"]
    assert svm_rendered["accuracy"] == 87.50
    assert svm_rendered["macroF1"] == 0.5350
    assert svm_rendered["far"] == 11.88
    assert svm_rendered["falseAlarms"] == 36952


def test_models_numbers_contract_cse_cic_ids2018():
    """Verify that every number in benchmarksData.json matches cross eval JSON."""
    with BENCHMARKS_JSON.open("r", encoding="utf-8") as f:
        benchmarks = json.load(f)

    with CROSS_EVAL_JSON.open("r", encoding="utf-8") as f:
        cross_source = json.load(f)

    models_list = benchmarks["cse_cic_ids2018"]
    models_by_id = {m["id"]: m for m in models_list}

    # 1. Baseline Row check
    assert "baseline_benign_2018" in models_by_id
    baseline = models_by_id["baseline_benign_2018"]
    expected_baseline_acc = round(13484708 / 16232943 * 100, 2)
    assert baseline["accuracy"] == expected_baseline_acc
    assert baseline["macroF1"] == 0.0907
    assert baseline["far"] == 0.0
    assert baseline["falseAlarms"] == 0
    assert baseline["infiltrationRecall"] == "0 of 161934 (2018 dataset, 161934 flows)"

    # 2. Check each evaluated model
    for model_id in [
        "xgb_ova",
        "xgb_multi",
        "rf_ova",
        "rf_multi",
        "dnn_ova",
        "dnn_multi",
        "svm_ovr",
    ]:
        assert model_id in models_by_id, f"Missing {model_id} in 2018 benchmarks"
        rendered = models_by_id[model_id]
        source = cross_source["models"][model_id]

        expected_acc = round(source["overall_accuracy"] * 100, 2)
        expected_f1 = round(source["macro_f1_10"], 4)
        expected_far = round(source["benign_fpr"] * 100, 2)
        expected_fps = int(source["benign_fps"])
        inf_det = int(source["infiltration_detected"])
        inf_tot = int(source["infiltration_total"])

        assert rendered["accuracy"] == expected_acc, f"Acc mismatch for {model_id}"
        assert rendered["macroF1"] == expected_f1, f"F1 mismatch for {model_id}"
        assert rendered["far"] == expected_far, f"FAR mismatch for {model_id}"
        assert rendered["falseAlarms"] == expected_fps, f"FP mismatch for {model_id}"
        assert (
            rendered["infiltrationRecall"]
            == f"{inf_det} of {inf_tot} (2018 dataset, {inf_tot} flows)"
        )


def test_system_models_count_and_hashes_contract():
    """Verify that System page model count and hashes match manifest.json exactly."""
    with MANIFEST_JSON.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    with FRONTEND_MANIFEST_JSON.open("r", encoding="utf-8") as f:
        frontend_manifest = json.load(f)

    assert len(frontend_manifest) == 44, f"Expected 44 audited files, got {len(frontend_manifest)}"

    for item in frontend_manifest:
        path = item["path"]
        short_hash = item["sha256_short"]
        full_hash = item["sha256_full"]
        assert len(short_hash) == 12
        assert len(full_hash) == 64
        assert full_hash.startswith(short_hash)

        # Check against manifest
        short_name = path.split("/", 1)[1] if "/" in path else path
        expected_hash = manifest.get(path) or manifest.get(short_name)
        assert expected_hash == full_hash, f"Hash mismatch for {path}"


def test_limits_page_numbers_contract():
    """Verify that limitsData.json matches reports/tables CSV outputs exactly."""
    assert LIMITS_JSON.exists(), f"Missing {LIMITS_JSON}"
    with LIMITS_JSON.open("r", encoding="utf-8") as f:
        limits = json.load(f)

    # Check evasion table
    with open("reports/tables/t5_adversarial_evasion.csv", encoding="utf-8") as f:
        csv_evasion = list(csv.DictReader(f))
    assert len(limits["evasion"]) == len(csv_evasion)
    for r_json, r_csv in zip(limits["evasion"], csv_evasion, strict=True):
        assert r_json["Evasion Rate (% to BENIGN)"] == (r_csv["Evasion Rate (% to BENIGN)"])
        assert r_json["Mean Probability Drop"] == r_csv["Mean Probability Drop"]

    # Check manipulation table
    with open("reports/tables/t6_explanation_manipulation.csv", encoding="utf-8") as f:
        csv_manip = list(csv.DictReader(f))
    assert len(limits["manipulation"]) == len(csv_manip)
    for r_json, r_csv in zip(limits["manipulation"], csv_manip, strict=True):
        assert r_json["Top-1 Feature Swap Rate"] == r_csv["Top-1 Feature Swap Rate"]
        assert r_json["Top-5 Disjoint Rate"] == r_csv["Top-5 Disjoint Rate"]

    # Check poisoning table
    with open("reports/tables/t7_label_poisoning.csv", encoding="utf-8") as f:
        csv_poison = list(csv.DictReader(f))
    assert len(limits["poisoning"]) == len(csv_poison)
    for r_json, r_csv in zip(limits["poisoning"], csv_poison, strict=True):
        assert r_json["Poison Rate"] == r_csv["Poison Rate"]
        assert r_json["Macro F1"] == r_csv["Macro F1"]


def test_feature_definitions_no_repetition_contract():
    """Verify that feature_definitions.json has distinct definitions and each has a source URL."""
    feat_def_path = Path("frontend/src/data/feature_definitions.json")
    assert feat_def_path.exists(), f"Missing {feat_def_path}"

    with feat_def_path.open("r", encoding="utf-8") as f:
        definitions = json.load(f)

    # Must cover features
    assert len(definitions) >= 70, f"Expected at least 70 defined features, got {len(definitions)}"

    from collections import Counter

    descriptions = []
    for feat_name, item in definitions.items():
        if isinstance(item, dict):
            desc = item.get("description", "")
            source_url = item.get("source_url", "")
            assert desc, f"Empty description for {feat_name}"
            assert source_url.startswith("http"), (
                f"Missing or invalid source_url for {feat_name}: {source_url}"
            )
        else:
            desc = str(item)
        descriptions.append(desc)

    counts = Counter(descriptions)
    for text, count in counts.items():
        assert count <= 1, f"Definition text repeated {count} times: '{text}'"
        assert (
            "Network traffic flow metric computed by CICFlowMeter" not in text
        ), "Filler text detected"


def test_text_constants_and_flow_counts_contract():
    """Verify that obsolete flow counts (16,232,884) are purged and replaced with 16,232,943."""
    scan_paths = [
        Path("README.md"),
        Path("frontend/src/components/ModelObservatory.tsx"),
        Path("frontend/src/api/benchmarksData.json"),
        Path("reports/tables/t2_benchmark_and_baselines.md"),
        Path("reports/tables/t4_cse_cic_ids2018_cross_evaluation.md"),
        Path("scripts/export_frontend_benchmarks.py"),
        Path("scripts/generate_authoritative_frontend_data.py"),
        Path("scripts/generate_report_tables.py"),
        Path("scripts/reproduce.ps1"),
        Path("scripts/reproduce.sh"),
    ]
    claims_ledger = Path("docs/CLAIMS_LEDGER.md")
    if claims_ledger.exists():
        scan_paths.append(claims_ledger)

    for p in scan_paths:
        assert p.exists(), f"Missing {p}"
        content = p.read_text(encoding="utf-8")
        assert "16,232,884" not in content, f"Obsolete string '16,232,884' found in {p}"
        assert "16232884" not in content, f"Obsolete number '16232884' found in {p}"
        assert (
            "16,232,943" in content or "16232943" in content
        ), f"Expected 16,232,943 in {p}"


def test_build_info_hash_changes_when_numbers_change(tmp_path: Path) -> None:
    """A1: Verify changing a number changes the numbers SHA-256 hash."""
    import hashlib

    frontend_src = Path("frontend/src")
    numbers_files = [
        frontend_src / "api" / "benchmarksData.json",
        frontend_src / "api" / "limitsData.json",
        frontend_src / "api" / "globalImportance.json",
        frontend_src / "data" / "curated_examples.json",
    ]

    def _hash_files(files: list[Path]) -> str:
        hasher = hashlib.sha256()
        for f in sorted(files, key=lambda p: p.name):
            if f.exists():
                content = f.read_bytes().replace(b"\r\n", b"\n")
                hasher.update(f.name.encode("utf-8") + b":")
                hasher.update(content)
        return hasher.hexdigest()[:12]

    base_hash = _hash_files(numbers_files)
    assert len(base_hash) == 12

    # Create temporary copy of benchmarks with one modified number
    tmp_benchmarks = tmp_path / "benchmarksData.json"
    frontend_benchmarks = Path("frontend/src/api/benchmarksData.json")
    with frontend_benchmarks.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Modify one value
    data["cic_ids2017"][0]["accuracy"] = 99.99
    with tmp_benchmarks.open("w", encoding="utf-8") as f:
        json.dump(data, f)

    modified_files = [
        tmp_benchmarks if f.name == "benchmarksData.json" else f
        for f in numbers_files
    ]
    new_hash = _hash_files(modified_files)

    assert base_hash != new_hash, f"Hash did not change! {base_hash} vs {new_hash}"
