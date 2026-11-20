"""Unit tests for model training, one-vs-all ensembles, and metrics evaluation.

Verifies:
- RF, XGBoost, DNN multiclass and one-vs-all training and evaluation.
- ClassificationMetrics computation and schema validation.
- Safe serialization and SHA-256 manifest registration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ids.metrics.evaluation import evaluate_predictions
from ids.models.dnn import DNNClassifier, train_dnn_multiclass, train_dnn_ova
from ids.models.tree_models import (
    OneVsAllEnsemble,
    save_rf_model,
    save_xgb_model,
    train_rf_multiclass,
    train_rf_ova,
    train_xgb_multiclass,
    train_xgb_ova,
)


@pytest.fixture
def sample_data() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]]:
    """Synthetic balanced tabular dataset for testing model routines."""
    rng = np.random.default_rng(42)
    n_samples = 100
    n_features = 10
    class_names = ["normal", "dos", "probe", "r2l", "u2r"]

    x = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y_multi = rng.integers(0, len(class_names), size=n_samples).astype(np.int64)

    y_ova = {
        cls_name: (y_multi == idx).astype(np.int64) for idx, cls_name in enumerate(class_names)
    }
    return x, y_multi, y_ova, class_names


def test_evaluate_predictions_schema(
    sample_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify ClassificationMetrics structure, per-class stats, and JSON output."""
    _, y_true, _, class_names = sample_data
    # Create slightly imperfect predictions
    y_pred = y_true.copy()
    y_pred[:10] = (y_pred[:10] + 1) % len(class_names)

    metrics = evaluate_predictions(y_true, y_pred, class_names)

    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.macro_f1 <= 1.0
    assert len(metrics.confusion_matrix) == len(class_names)
    assert len(metrics.confusion_matrix[0]) == len(class_names)
    assert set(metrics.per_class_metrics.keys()) == set(class_names)

    # Verify JSON serialization
    json_path = tmp_path / "metrics_test.json"
    metrics.save_json(json_path)
    assert json_path.exists()
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["accuracy"] == metrics.accuracy
    assert "dos" in data["per_class_metrics"]


def test_random_forest_training_and_saving(
    sample_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify RF multiclass and one-vs-all training, prediction, and manifest saving."""
    x, y_multi, y_ova, class_names = sample_data

    # Multiclass
    rf_multi = train_rf_multiclass(x, y_multi, n_estimators=10, max_depth=5, random_state=42)
    preds_m = rf_multi.predict(x)
    assert preds_m.shape == (len(x),)
    assert set(np.unique(preds_m)).issubset(set(range(len(class_names))))

    manifest_p = tmp_path / "manifest.json"
    rf_file = tmp_path / "rf_test.joblib"
    sha = save_rf_model(rf_multi, rf_file, manifest_path=manifest_p)
    assert rf_file.exists()
    assert len(sha) == 64

    # One-vs-all
    rf_ova = train_rf_ova(x, y_ova, class_names, n_estimators=10, max_depth=5, random_state=42)
    assert isinstance(rf_ova, OneVsAllEnsemble)
    proba_ova = rf_ova.predict_proba(x)
    assert proba_ova.shape == (len(x), len(class_names))
    np.testing.assert_allclose(proba_ova.sum(axis=1), 1.0, atol=1e-5)
    preds_ova = rf_ova.predict(x)
    assert preds_ova.shape == (len(x),)


def test_xgboost_training_and_saving(
    sample_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify XGBoost multiclass and one-vs-all training and native JSON saving."""
    x, y_multi, y_ova, class_names = sample_data

    # Multiclass
    xgb_multi = train_xgb_multiclass(x, y_multi, n_estimators=10, max_depth=3, random_state=42)
    preds_m = xgb_multi.predict(x)
    assert preds_m.shape == (len(x),)

    manifest_p = tmp_path / "manifest.json"
    xgb_file = tmp_path / "xgb_test.json"
    sha = save_xgb_model(xgb_multi, xgb_file, manifest_path=manifest_p)
    assert xgb_file.exists()
    assert len(sha) == 64

    # One-vs-all
    xgb_ova = train_xgb_ova(x, y_ova, class_names, n_estimators=10, max_depth=3, random_state=42)
    assert isinstance(xgb_ova, OneVsAllEnsemble)
    proba_ova = xgb_ova.predict_proba(x)
    assert proba_ova.shape == (len(x), len(class_names))
    preds_ova = xgb_ova.predict(x)
    assert preds_ova.shape == (len(x),)


def test_dnn_training_and_saving(
    sample_data: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], list[str]],
    tmp_path: Path,
) -> None:
    """Verify PyTorch DNN training, probability output, and state_dict reloading."""
    x, y_multi, y_ova, class_names = sample_data

    # Multiclass
    dnn_multi = train_dnn_multiclass(
        x,
        y_multi,
        x_val=x[:20],
        y_val=y_multi[:20],
        hidden_dims=[32, 16],
        epochs=3,
        batch_size=32,
        seed=42,
    )
    preds = dnn_multi.predict(x)
    assert preds.shape == (len(x),)
    proba = dnn_multi.predict_proba(x)
    assert proba.shape == (len(x), len(class_names))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    # Save and reload
    manifest_p = tmp_path / "manifest.json"
    dnn_file = tmp_path / "dnn_test.pt"
    dnn_multi.save(dnn_file, manifest_path=manifest_p)
    assert dnn_file.exists()

    loaded_dnn = DNNClassifier.load(dnn_file, manifest_path=manifest_p)
    reloaded_preds = loaded_dnn.predict(x)
    np.testing.assert_array_equal(preds, reloaded_preds)

    # One-vs-all with validation
    val_ova = {k: v[:20] for k, v in y_ova.items()}
    dnn_ova = train_dnn_ova(
        x,
        y_ova,
        class_names,
        x_val=x[:20],
        y_val_ova=val_ova,
        hidden_dims=[32, 16],
        epochs=2,
        batch_size=32,
        seed=42,
    )
    assert isinstance(dnn_ova, OneVsAllEnsemble)
    preds_ova = dnn_ova.predict(x)
    assert preds_ova.shape == (len(x),)
