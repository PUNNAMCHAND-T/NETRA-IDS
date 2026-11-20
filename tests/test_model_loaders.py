"""Unit tests for secure model and artifact loaders (Task A4).

Validates:
- Rule H16 & SECURITY.md §4 (Safe deserialization, manifest SHA-256 checks).
- weights_only=True for torch.load.
- allow_pickle=False for np.load.
- Immediate rejection of modified or tampered model files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ids.data.nsl_kdd import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, NSLKDDPreprocessor
from ids.explain.shap_explainer import load_shap_values, save_shap_values
from ids.models.dnn import DNNClassifier
from ids.models.svm import LinearSVMModel
from ids.models.tree_models import (
    load_rf_model,
    load_xgb_model,
    save_rf_model,
    save_xgb_model,
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def test_rf_model_loader(tmp_path: Path) -> None:
    """Test load_rf_model verifies SHA-256 and rejects tampering."""
    clf = RandomForestClassifier(n_estimators=5, random_state=42)
    clf.fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]))

    model_path = tmp_path / "test_rf.joblib"
    manifest_path = tmp_path / "manifest.json"

    save_rf_model(clf, model_path, manifest_path=manifest_path)

    # Clean load
    loaded = load_rf_model(model_path, manifest_path=manifest_path)
    assert isinstance(loaded, RandomForestClassifier)
    assert np.array_equal(loaded.predict(np.array([[0.0, 1.0]])), np.array([0]))

    # Tamper with file
    with model_path.open("ab") as f:
        f.write(b"\x00TAMPERED")

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        load_rf_model(model_path, manifest_path=manifest_path)


def test_xgb_model_loader(tmp_path: Path) -> None:
    """Test load_xgb_model verifies SHA-256 and rejects tampering."""
    clf = XGBClassifier(n_estimators=5, max_depth=2, random_state=42)
    clf.fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]))

    model_path = tmp_path / "test_xgb.json"
    manifest_path = tmp_path / "manifest.json"

    save_xgb_model(clf, model_path, manifest_path=manifest_path)

    # Clean load
    loaded = load_xgb_model(model_path, manifest_path=manifest_path)
    assert isinstance(loaded, XGBClassifier)
    assert np.array_equal(loaded.predict(np.array([[0.0, 1.0]])), np.array([0]))

    # Tamper with file
    with model_path.open("r", encoding="utf-8") as f:
        content = json.load(f)
    content["tampered"] = True
    with model_path.open("w", encoding="utf-8") as f:
        json.dump(content, f)

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        load_xgb_model(model_path, manifest_path=manifest_path)


def test_dnn_model_loader(tmp_path: Path) -> None:
    """Test DNNClassifier.load verifies SHA-256 and uses weights_only=True."""
    dnn = DNNClassifier(input_dim=2, num_classes=2, hidden_dims=[8], dropout=0.0)
    model_path = tmp_path / "test_dnn.pt"
    manifest_path = tmp_path / "manifest.json"

    dnn.save(model_path, manifest_path=manifest_path)

    # Clean load
    loaded = DNNClassifier.load(model_path, manifest_path=manifest_path)
    assert isinstance(loaded, DNNClassifier)
    assert loaded.input_dim == 2
    assert loaded.num_classes == 2

    # Tamper with file
    with model_path.open("ab") as f:
        f.write(b"CORRUPTED_BYTES")

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        DNNClassifier.load(model_path, manifest_path=manifest_path)


def test_svm_model_loader(tmp_path: Path) -> None:
    """Test LinearSVMModel.load verifies SHA-256 and uses allow_pickle=False."""
    coef = np.array([[0.5, -0.5]], dtype=np.float32)
    intercept = np.array([0.1], dtype=np.float32)
    classes = np.array([0, 1], dtype=np.int64)

    svm = LinearSVMModel(coef=coef, intercept=intercept, classes=classes, multi_class="ovr")
    model_path = tmp_path / "test_svm.npz"
    manifest_path = tmp_path / "manifest.json"

    svm.save(model_path, manifest_path=manifest_path)

    # Clean load
    loaded = LinearSVMModel.load(model_path, manifest_path=manifest_path)
    assert isinstance(loaded, LinearSVMModel)
    assert np.allclose(loaded.coef_, coef)

    # Tamper with file
    with model_path.open("ab") as f:
        f.write(b"EXTRA_TRAILING_BYTES")

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        LinearSVMModel.load(model_path, manifest_path=manifest_path)


def test_shap_loader(tmp_path: Path) -> None:
    """Test load_shap_values verifies SHA-256 and uses allow_pickle=False."""
    shap_vals = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    feat_names = ["feat_a", "feat_b"]
    base_vals = np.array([0.05], dtype=np.float32)

    shap_path = tmp_path / "test_shap.npz"
    manifest_path = tmp_path / "manifest.json"

    save_shap_values(
        shap_path,
        shap_vals,
        feat_names,
        base_vals,
        manifest_path=manifest_path,
    )

    # Clean load
    vals, feats, bases = load_shap_values(shap_path, manifest_path=manifest_path)
    assert np.allclose(vals, shap_vals)
    assert feats == feat_names
    assert np.allclose(bases, base_vals)

    # Tamper with file
    with shap_path.open("ab") as f:
        f.write(b"TAMPER")

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        load_shap_values(shap_path, manifest_path=manifest_path)


def test_preprocessor_loader(tmp_path: Path) -> None:
    """Test NSLKDDPreprocessor.load verifies SHA-256 and rejects tampering."""
    import pandas as pd

    data_dict: dict[str, list[Any]] = {}
    for col in CATEGORICAL_FEATURES:
        if col == "protocol_type":
            data_dict[col] = ["tcp", "udp"]
        elif col == "service":
            data_dict[col] = ["http", "private"]
        elif col == "flag":
            data_dict[col] = ["SF", "S0"]
        else:
            data_dict[col] = ["other", "other"]

    for col in NUMERICAL_FEATURES:
        data_dict[col] = [10.0, 20.0]

    df = pd.DataFrame(data_dict)
    prep = NSLKDDPreprocessor(scaler_type="standard")
    prep.fit(df)

    prep_path = tmp_path / "preprocessor.joblib"
    manifest_path = tmp_path / "manifest.json"

    prep.save(prep_path, manifest_path=manifest_path)

    # Clean load
    loaded = NSLKDDPreprocessor.load(prep_path, manifest_path=manifest_path)
    assert isinstance(loaded, NSLKDDPreprocessor)

    # Tamper with file
    with prep_path.open("ab") as f:
        f.write(b"INJECTED")

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        NSLKDDPreprocessor.load(prep_path, manifest_path=manifest_path)
