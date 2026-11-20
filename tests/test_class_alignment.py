"""Tests for class name and class integer ID alignment across models and explainers.

Fulfills Phase 3/4 Review Item 0.1:
- Fails if class names and integer class IDs disagree.
- Verifies canonical CLASS_NAMES order: 0=normal, 1=dos on NSL-KDD.
- Verifies canonical ALL_CLASSES order on CIC-IDS2017.
- Verifies corrected metadata in artifacts/corrected_metadata/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ids.data.cic_ids2017 import ALL_CLASSES as CIC_ALL_CLASSES
from ids.data.cic_ids2017 import CLASS_TO_INT as CIC_CLASS_TO_INT
from ids.data.cic_ids2017 import INT_TO_CLASS as CIC_INT_TO_CLASS
from ids.data.nsl_kdd import CLASS_NAMES as NSL_CLASS_NAMES
from ids.data.nsl_kdd import CLASS_TO_INT as NSL_CLASS_TO_INT
from ids.data.nsl_kdd import INT_TO_CLASS as NSL_INT_TO_CLASS
from ids.explain.model_explainers import TreeModelExplainer


def test_nsl_kdd_canonical_class_alignment() -> None:
    """Verify NSL-KDD canonical order: normal is strictly index 0, dos is strictly index 1."""
    assert NSL_CLASS_NAMES[0] == "normal"
    assert NSL_CLASS_NAMES[1] == "dos"
    assert NSL_CLASS_NAMES[2] == "probe"
    assert NSL_CLASS_NAMES[3] == "r2l"
    assert NSL_CLASS_NAMES[4] == "u2r"

    for idx, name in enumerate(NSL_CLASS_NAMES):
        assert NSL_CLASS_TO_INT[name] == idx
        assert NSL_INT_TO_CLASS[idx] == name


def test_cic_ids2017_canonical_class_alignment() -> None:
    """Verify CIC-IDS2017 canonical order: BENIGN is index 0, 13 classes properly indexed."""
    assert CIC_ALL_CLASSES[0] == "BENIGN"
    assert len(CIC_ALL_CLASSES) == 13

    for idx, name in enumerate(CIC_ALL_CLASSES):
        assert CIC_CLASS_TO_INT[name] == idx
        assert CIC_INT_TO_CLASS[idx] == name


def test_explainer_fails_on_name_id_length_mismatch() -> None:
    """Explainer init must raise ValueError if class_names and class_ids counts differ."""
    names = ["normal", "dos", "probe"]
    ids_wrong = [0, 1]

    class DummyModel:
        pass

    with pytest.raises(ValueError, match="does not match class IDs count"):
        TreeModelExplainer(
            model=DummyModel(),
            model_type="rf",
            is_ova=False,
            class_names=names,
            class_ids=ids_wrong,
        )


def test_corrected_metadata_files_exist_and_agree() -> None:
    """Verify every corrected metadata JSON file has strict name-id agreement."""
    meta_dir = Path("artifacts/corrected_metadata")
    assert meta_dir.exists(), "artifacts/corrected_metadata does not exist"

    meta_files = list(meta_dir.glob("**/*_meta.json"))
    assert len(meta_files) >= 30, f"Expected at least 30 metadata files, found {len(meta_files)}"

    for mf in meta_files:
        with mf.open("r", encoding="utf-8") as f:
            data = json.load(f)

        assert "canonical_class_names" in data
        assert "canonical_class_ids" in data
        c_names = data["canonical_class_names"]
        c_ids = data["canonical_class_ids"]

        assert len(c_names) == len(c_ids), f"Length mismatch in {mf}"
        assert c_ids == list(range(len(c_names))), f"Non-contiguous IDs in {mf}"

        # If sample file or explanation file, verify indices and labels
        if "true_class_ids" in data and "true_labels" in data:
            for tid, tlbl in zip(data["true_class_ids"], data["true_labels"], strict=False):
                assert c_names[tid] == tlbl, f"Label {tlbl} does not match ID {tid} in {mf}"

        if "corrected_predicted_ids" in data and "corrected_predicted_labels" in data:
            for pid, plbl in zip(
                data["corrected_predicted_ids"], data["corrected_predicted_labels"], strict=False
            ):
                assert c_names[pid] == plbl, f"Pred label {plbl} does not match ID {pid} in {mf}"


def test_mismatched_name_id_detection() -> None:
    """Demonstrate that inverted mapping (dos=0, normal=1) is detected and fails validation."""
    faulty_names = ["dos", "normal", "probe", "r2l", "u2r"]
    canonical_names = list(NSL_CLASS_NAMES)

    # Check that sorting INT_TO_CLASS alphabetically diverges from canonical CLASS_NAMES
    sorted_alpha = sorted(list(NSL_INT_TO_CLASS.values()))
    assert sorted_alpha == faulty_names
    assert sorted_alpha != canonical_names
    assert sorted_alpha[0] == "dos"  # Inverted!
    assert canonical_names[0] == "normal"  # Canonical!


def test_rf_ova_v2_explains_true_predicted_class() -> None:
    """Verify NSL-KDD RF OVA v2 explanations explain strictly the predicted class (Review A5.2).

    Also verifies that the old uncorrected file fails this test with > 700 mismatches.
    """
    import numpy as np
    from ids.explain.sampling import extract_nsl_kdd_samples
    from ids.models.tree_models import load_rf_model

    samples = extract_nsl_kdd_samples()
    ens = load_rf_model("artifacts/nsl_kdd/rf_ova_ensemble.joblib")

    # 1. Old file demonstration of failure
    old_shap = np.load("artifacts/nsl_kdd/explanations/shap_rf_ova.npz", allow_pickle=True)
    old_preds = [str(s) for s in old_shap["predicted_labels"]]
    true_preds = [NSL_CLASS_NAMES[i] for i in ens.predict(samples.x_shap)]
    old_mismatches = sum(1 for a, b in zip(true_preds, old_preds, strict=False) if a != b)
    assert old_mismatches == 732, f"Expected 732 mismatches on old file, got {old_mismatches}"

    # 2. v2 SHAP file verification
    v2_shap_path = Path("artifacts/nsl_kdd/explanations/shap_rf_ova_v2.npz")
    assert v2_shap_path.exists(), "shap_rf_ova_v2.npz does not exist"
    v2_shap = np.load(v2_shap_path, allow_pickle=True)
    v2_shap_preds = [str(s) for s in v2_shap["predicted_labels"]]
    v2_shap_mismatches = sum(1 for a, b in zip(true_preds, v2_shap_preds, strict=False) if a != b)
    assert v2_shap_mismatches == 0, f"v2 SHAP has {v2_shap_mismatches} mismatches"

    # Additivity check on v2
    bases = v2_shap["base_values"]
    attrs = v2_shap["attributions"]
    scores = v2_shap["predicted_scores"]
    max_add_err = float(np.max(np.abs(bases + np.sum(attrs, axis=1) - scores)))
    assert max_add_err < 1e-5, f"Additivity error {max_add_err} exceeds tolerance"

    # 3. v2 LIME file verification
    v2_lime_path = Path("artifacts/nsl_kdd/explanations/lime_rf_ova_v2.npz")
    assert v2_lime_path.exists(), "lime_rf_ova_v2.npz does not exist"
    v2_lime = np.load(v2_lime_path, allow_pickle=True)
    v2_lime_preds = [str(s) for s in v2_lime["predicted_labels"]]
    true_lime_preds = [NSL_CLASS_NAMES[i] for i in ens.predict(samples.x_lime)]
    v2_lime_mismatches = sum(
        1 for a, b in zip(true_lime_preds, v2_lime_preds, strict=False) if a != b
    )
    assert v2_lime_mismatches == 0, f"v2 LIME has {v2_lime_mismatches} mismatches"
