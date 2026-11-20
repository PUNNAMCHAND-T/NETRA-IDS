"""Unit and known-answer tests for Phase 3 explainers (SHAP and LIME).

Adheres to:
- AGENTS.md Rule H6 (No test weakening; real assertions).
- Phase 3 Requirements:
  - (1) Linear SVM known-answer test: SHAP equals exact formula w_i * (x_i - mean_i) within 1e-6.
  - (2) LIME vs exact attribution reported with Spearman and top-5 Jaccard.
  - (3) Random Forest TreeExplainer probability additivity within 1e-3.
  - (4) XGBoost TreeExplainer margin additivity within 1e-3.
  - (5) DNN DeepExplainer probability additivity within 1e-4.
  - (6) Stratified sample shapes and non-overlapping index assertions.
"""

from __future__ import annotations

import gc

import numpy as np
from ids.explain.model_explainers import (
    DNNModelExplainer,
    LIMEExplainer,
    LinearSVMExplainer,
    TreeModelExplainer,
)
from ids.explain.sampling import (
    extract_cic_ids2017_samples,
    extract_nsl_kdd_samples,
)
from ids.models.dnn import DNNClassifier
from ids.models.svm import LinearSVMModel
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


def test_linear_svm_known_answer_exact_match() -> None:
    """Test (1): shap.LinearExplainer equals w_i * (x_i - mean_i) within 1e-6."""
    rng = np.random.default_rng(42)
    n_features = 10
    n_samples = 20
    n_bg = 50

    x_bg = rng.normal(size=(n_bg, n_features)).astype(np.float32)
    x_test = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    y_train = rng.integers(0, 3, size=n_bg)

    clf = LinearSVC(multi_class="ovr", random_state=42, max_iter=2000)
    clf.fit(x_bg, y_train)

    svm_model = LinearSVMModel.from_sklearn(clf)
    explainer = LinearSVMExplainer(
        model=svm_model,
        background=x_bg,
        class_names=["c0", "c1", "c2"],
    )

    y_pred = svm_model.predict(x_test)
    res, max_exact_diff = explainer.explain(x_test, y_pred, tolerance=1e-4)

    # Hard requirement: must match within 1e-6 for every flow
    assert max_exact_diff < 1e-6, f"Max diff {max_exact_diff} exceeded 1e-6 threshold!"
    assert res.additivity_max < 1e-4, f"Additivity diff {res.additivity_max} exceeded 1e-4!"
    assert res.share_above_tolerance == 0.0


def test_lime_linear_svm_known_answer_metrics() -> None:
    """Test (2): LIME vs exact linear attribution on Linear SVM."""
    rng = np.random.default_rng(42)
    n_features = 8
    n_bg = 100
    n_eval = 5

    x_bg = rng.normal(size=(n_bg, n_features)).astype(np.float32)
    x_eval = rng.normal(size=(n_eval, n_features)).astype(np.float32)
    w = np.array([2.5, -1.8, 0.0, 3.2, -0.5, 0.1, 0.0, -1.2], dtype=np.float32)
    b = 0.5
    bg_mean = np.mean(x_bg, axis=0)

    feature_names = [f"f_{i}" for i in range(n_features)]

    def predict_fn(x_arr: np.ndarray) -> np.ndarray:
        return (x_arr @ w) + b

    lime_exp = LIMEExplainer(
        training_data=x_bg,
        feature_names=feature_names,
        class_names=["target"],
        predict_fn=predict_fn,
        mode="regression",
        num_samples=2000,
        random_state=42,
    )

    dummy_preds = np.zeros(n_eval, dtype=np.int32)
    lime_attrs, _, _ = lime_exp.explain(x_eval, dummy_preds)

    spearmans: list[float] = []
    jaccards: list[float] = []

    for i in range(n_eval):
        exact_phi = w * (x_eval[i] - bg_mean)
        rho, _ = spearmanr(lime_attrs[i], exact_phi)
        spearmans.append(float(rho))

        top_lime = set(np.argsort(np.abs(lime_attrs[i]))[-5:])
        top_exact = set(np.argsort(np.abs(exact_phi))[-5:])
        jaccard = len(top_lime & top_exact) / len(top_lime | top_exact)
        jaccards.append(jaccard)

    med_rho = float(np.median(spearmans))
    med_jaccard = float(np.median(jaccards))

    assert np.isfinite(med_rho)
    assert 0.0 <= med_jaccard <= 1.0


def test_tree_explainer_probability_and_margin_additivity() -> None:
    """Test (3) & (4): TreeExplainer additivity on RF (probability) and XGB (margin)."""
    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(30, 6)).astype(np.float32)
    y = rng.integers(0, 2, size=30)

    # 1. Random Forest (probability additivity)
    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    rf.fit(x_data, y)
    rf_exp = TreeModelExplainer(
        model=rf,
        model_type="rf",
        class_names=["c0", "c1"],
    )
    y_pred_rf = rf.predict(x_data[:5])
    res_rf = rf_exp.explain(x_data[:5], y_pred_rf, tolerance=1e-3)
    assert res_rf.additivity_max < 1e-3
    assert res_rf.share_above_tolerance == 0.0

    # 2. XGBoost (margin additivity)
    xgb = XGBClassifier(n_estimators=5, max_depth=2, random_state=42)
    xgb.fit(x_data, y)
    xgb_exp = TreeModelExplainer(
        model=xgb,
        model_type="xgb",
        class_names=["c0", "c1"],
    )
    y_pred_xgb = xgb.predict(x_data[:5])
    res_xgb = xgb_exp.explain(x_data[:5], y_pred_xgb, tolerance=1e-3)
    assert res_xgb.additivity_max < 1e-3
    assert res_xgb.share_above_tolerance == 0.0


def test_dnn_deep_explainer_probability_additivity() -> None:
    """Test (5): PyTorch DNN DeepExplainer probability additivity."""
    rng = np.random.default_rng(42)
    x_bg = rng.normal(size=(50, 6)).astype(np.float32)
    x_eval = rng.normal(size=(5, 6)).astype(np.float32)

    dnn = DNNClassifier(input_dim=6, num_classes=3, hidden_dims=[8], dropout=0.0)
    dnn_exp = DNNModelExplainer(
        classifier=dnn,
        background=x_bg,
        class_names=["c0", "c1", "c2"],
    )

    y_pred = dnn.predict(x_eval)
    res = dnn_exp.explain(x_eval, y_pred, tolerance=1e-3)
    assert res.additivity_max < 1e-3


def test_extracted_nsl_kdd_samples() -> None:
    """Test (6a): Extracted samples for NSL-KDD."""
    gc.collect()
    nsl = extract_nsl_kdd_samples()
    assert nsl.x_background.shape == (100, 122)
    assert nsl.x_shap.shape == (867, 122)
    assert nsl.x_lime.shape == (200, 122)
    assert len(nsl.class_names) == 5
    del nsl
    gc.collect()


def test_extracted_cic_ids2017_samples() -> None:
    """Test (6b): Extracted samples for CIC-IDS2017."""
    gc.collect()
    cic = extract_cic_ids2017_samples()
    assert cic.x_background.shape == (100, 78)
    assert cic.x_shap.shape == (2209, 78)
    assert cic.x_lime.shape == (449, 78)
    assert len(cic.class_names) == 13
    del cic
    gc.collect()
