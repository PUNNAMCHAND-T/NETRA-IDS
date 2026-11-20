"""Unit tests for Linear SVM, OVA ensemble, safe .npz storage, and integrity checks.

Verifies:
- LinearSVC OvR, Crammer-Singer, and One-vs-All ensemble training.
- Exact prediction and decision_function computation without pickle.
- Safe compressed .npz serialization and SHA-256 manifest check (SECURITY §4).
- Tamper rejection when model files are modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ids.models.svm import (
    LinearSVMModel,
    SVMOneVsAllEnsemble,
    train_svm_crammer_singer,
    train_svm_ova,
    train_svm_ovr,
)


@pytest.fixture
def synthetic_data() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]]:
    """Synthetic dataset with 5 classes."""
    rng = np.random.default_rng(42)
    n_samples = 150
    n_features = 8
    class_names = ["normal", "dos", "probe", "r2l", "u2r"]

    x = rng.standard_normal((n_samples, n_features)).astype(np.float64)
    y_multi = rng.integers(0, len(class_names), size=n_samples).astype(np.int64)
    y_ova = {name: (y_multi == idx).astype(np.int64) for idx, name in enumerate(class_names)}
    return x, y_multi, y_ova, class_names


def test_linear_svm_ovr_training_and_saving(
    synthetic_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify OvR Linear SVM training, predictions, and .npz serialization."""
    x, y_multi, _, class_names = synthetic_data
    manifest_p = tmp_path / "manifest.json"
    model_p = tmp_path / "svm_ovr.npz"

    model = train_svm_ovr(x, y_multi, seed=42)
    preds = model.predict(x)
    assert preds.shape == (len(x),)
    scores = model.decision_function(x)
    assert scores.shape == (len(x), len(class_names))

    # Save to .npz
    sha = model.save(model_p, manifest_path=manifest_p)
    assert len(sha) == 64
    assert model_p.exists()

    # Load and verify identical predictions and scores
    loaded = LinearSVMModel.load(model_p, manifest_path=manifest_p)
    loaded_preds = loaded.predict(x)
    loaded_scores = loaded.decision_function(x)
    np.testing.assert_array_equal(preds, loaded_preds)
    np.testing.assert_allclose(scores, loaded_scores, atol=1e-12)

    # Tamper test
    with manifest_p.open("w", encoding="utf-8") as f:
        json.dump({model_p.name: "0" * 64}, f)
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        LinearSVMModel.load(model_p, manifest_path=manifest_p)


def test_linear_svm_crammer_singer(
    synthetic_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
) -> None:
    """Verify Crammer-Singer multiclass SVM training."""
    x, y_multi, _, _ = synthetic_data
    model, converged, elapsed = train_svm_crammer_singer(x, y_multi, seed=42, timeout_seconds=10.0)
    assert converged is True
    assert model is not None
    preds = model.predict(x)
    assert preds.shape == (len(x),)


def test_linear_svm_ova_ensemble(
    synthetic_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify One-vs-All ensemble training, decision_function, and serialization."""
    x, _, y_ova, class_names = synthetic_data
    manifest_p = tmp_path / "manifest.json"
    ensemble_dir = tmp_path / "svm_ova"

    ensemble = train_svm_ova(x, y_ova, class_names, seed=42)
    preds = ensemble.predict(x)
    assert preds.shape == (len(x),)
    scores = ensemble.decision_function(x)
    assert scores.shape == (len(x), len(class_names))

    # Save ensemble
    hashes = ensemble.save(ensemble_dir, manifest_path=manifest_p)
    assert len(hashes) == len(class_names)

    # Load ensemble
    loaded_ensemble = SVMOneVsAllEnsemble.load(ensemble_dir, class_names, manifest_path=manifest_p)
    loaded_preds = loaded_ensemble.predict(x)
    loaded_scores = loaded_ensemble.decision_function(x)
    np.testing.assert_array_equal(preds, loaded_preds)
    np.testing.assert_allclose(scores, loaded_scores, atol=1e-12)
