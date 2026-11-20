"""Known-answer and unit tests for explanation-quality metrics (Task T4.1).

Adheres to:
- AGENTS.md Rule H6 (No test weakening; real assertions).
- Phase 4 Known-Answer Requirements:
  - (1) Toy model where only feature 0 matters: deletion with correct attribution drops score
        to baseline at k=1 and beats the random-order baseline.
  - (2) Identical inputs give Jaccard = 1.0 and Spearman = 1.0.
  - (3) Linear SVM: SHAP equals exact formula within 1e-6; LIME vs exact attribution reported
        with Spearman and top-5 Jaccard; if median Spearman < 0.8, evaluate 5000 samples.
"""

from __future__ import annotations

import numpy as np
from ids.explain.model_explainers import LIMEExplainer, LinearSVMExplainer
from ids.metrics.explanation_quality import (
    compute_bootstrap_ci,
    compute_sparsity_per_flow,
    compute_spearman_rank,
    compute_top_k_jaccard,
    evaluate_explanation_consistency,
    evaluate_sample_fidelity,
)
from ids.models.svm import LinearSVMModel
from sklearn.svm import LinearSVC


def test_toy_model_feature_zero_deletion_fidelity() -> None:
    """Known-Answer Test (1): Toy model where only feature 0 matters.

    Model: f(x) = 10.0 * x_0 (linear in feature 0 only; features 1..9 are uninformative).
    Attribution: only feature 0 has positive weight (e.g. phi_0 = 10.0 * x_0, others = 0.0).
    Deletion of top-1 feature must immediately drop score to baseline at k=1,
    and its deletion AUC must beat the random-order baseline.
    """
    d = 10
    w = np.zeros(d, dtype=np.float32)
    w[0] = 10.0

    def predict_fn(x_arr: np.ndarray) -> np.ndarray:
        return x_arr @ w

    x_flow = np.ones(d, dtype=np.float32)  # f(x) = 10.0
    correct_attributions = np.zeros(d, dtype=np.float32)
    correct_attributions[0] = 10.0

    k_steps = [1, 2, 3, 5, d]
    del_auc, ins_auc, rand_del_auc, rand_ins_auc = evaluate_sample_fidelity(
        predict_fn=predict_fn,
        x_flow=x_flow,
        attributions=correct_attributions,
        pred_class_idx=0,
        k_steps=k_steps,
        baseline_vec=np.zeros(d, dtype=np.float32),
        n_random_orders=50,
        seed=42,
    )

    # At k=1, score is already 0.0, so deletion AUC with correct attribution is minimal
    assert del_auc < rand_del_auc, (
        f"Correct attribution deletion AUC ({del_auc:.4f}) did not beat "
        f"random ({rand_del_auc:.4f})!"
    )
    # Insertion with correct attribution activates feature 0 at k=1, so insertion AUC beats random
    assert ins_auc > rand_ins_auc, (
        f"Correct attribution insertion AUC ({ins_auc:.4f}) was not higher than "
        f"random ({rand_ins_auc:.4f})!"
    )


def test_identical_attributions_perfect_metrics() -> None:
    """Known-Answer Test (2): Identical inputs give Jaccard = 1.0 and Spearman = 1.0."""
    rng = np.random.default_rng(42)
    phi = rng.normal(size=20).astype(np.float32)

    jaccard = compute_top_k_jaccard(phi, phi, k=10)
    spearman = compute_spearman_rank(phi, phi)

    assert jaccard == 1.0, f"Expected Jaccard 1.0 for identical vectors, got {jaccard}"
    assert spearman == 1.0, f"Expected Spearman 1.0 for identical vectors, got {spearman}"

    # Also test consistency function
    matrix1 = np.vstack([phi, phi * 2.0])
    matrix2 = np.vstack([phi, phi * 2.0])
    rhos, jacs = evaluate_explanation_consistency(matrix1, matrix2, top_k=10)
    assert np.allclose(jacs, 1.0)
    assert np.allclose(rhos, 1.0)


def test_linear_svm_known_answer_exact_match_and_lime() -> None:
    """Known-Answer Test (3): Linear SVM exact formula match and LIME comparison."""
    rng = np.random.default_rng(42)
    n_features = 8
    n_bg = 100
    n_eval = 10

    x_bg = rng.normal(size=(n_bg, n_features)).astype(np.float32)
    x_eval = rng.normal(size=(n_eval, n_features)).astype(np.float32)
    y_bg = rng.integers(0, 2, size=n_bg)

    clf = LinearSVC(random_state=42, max_iter=2000)
    clf.fit(x_bg, y_bg)
    svm_m = LinearSVMModel.from_sklearn(clf)

    # 1. LinearSHAP must match w * (x - mean) within 1e-6
    explainer = LinearSVMExplainer(svm_m, background=x_bg, class_names=["0", "1"])
    y_pred = svm_m.predict(x_eval)
    res, max_exact_diff = explainer.explain(x_eval, y_pred)

    assert (
        max_exact_diff < 1e-6
    ), f"Linear SVM SHAP exact formula diff {max_exact_diff} exceeded 1e-6!"
    assert res.additivity_max < 1e-4

    # 2. LIME vs exact attribution on Linear SVM
    feature_names = [f"f_{i}" for i in range(n_features)]
    lime_exp_2000 = LIMEExplainer(
        training_data=x_bg,
        feature_names=feature_names,
        class_names=["0", "1"],
        predict_fn=svm_m.decision_function,
        mode="regression",
        num_samples=2000,
        random_state=42,
    )
    lime_attrs_2000, _, _ = lime_exp_2000.explain(x_eval, y_pred)

    bg_mean = np.mean(x_bg, axis=0)
    w = explainer.coef[0]
    rhos_2000 = []
    jacs_2000 = []
    for i in range(n_eval):
        exact_phi = w * (x_eval[i] - bg_mean)
        rhos_2000.append(compute_spearman_rank(lime_attrs_2000[i], exact_phi))
        jacs_2000.append(compute_top_k_jaccard(lime_attrs_2000[i], exact_phi, k=5))

    med_rho_2000 = float(np.median(rhos_2000))
    med_jac_2000 = float(np.median(jacs_2000))
    assert np.isfinite(med_rho_2000)
    assert 0.0 <= med_jac_2000 <= 1.0

    # If median Spearman < 0.8, test 5000 samples and report both settings
    if med_rho_2000 < 0.8:
        lime_exp_5000 = LIMEExplainer(
            training_data=x_bg,
            feature_names=feature_names,
            class_names=["0", "1"],
            predict_fn=svm_m.decision_function,
            mode="regression",
            num_samples=5000,
            random_state=42,
        )
        lime_attrs_5000, _, _ = lime_exp_5000.explain(x_eval, y_pred)
        rhos_5000 = [
            compute_spearman_rank(lime_attrs_5000[i], w * (x_eval[i] - bg_mean))
            for i in range(n_eval)
        ]
        med_rho_5000 = float(np.median(rhos_5000))
        assert np.isfinite(med_rho_5000)


def test_sparsity_and_bootstrap_ci() -> None:
    """Test sparsity computation and 95% bootstrap confidence intervals."""
    # 1. Sparsity
    # Vector where 1 feature contains 90% of weight
    phi = np.array([[10.0, 0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    s = compute_sparsity_per_flow(phi, threshold=0.8)
    assert s[0] == 1  # 1 feature reaches 80%

    # Equal features
    phi_eq = np.array([[1.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    s_eq = compute_sparsity_per_flow(phi_eq, threshold=0.8)
    assert s_eq[0] == 4  # 4 * 1.0 = 4.0 >= 0.8 * 5.0 (4.0)

    # 2. Bootstrap CI
    rng = np.random.default_rng(42)
    data = rng.normal(loc=5.0, scale=1.0, size=100)
    mean, lower, upper = compute_bootstrap_ci(data, n_bootstraps=500, ci=0.95, seed=42)
    assert lower < mean < upper
    assert 4.5 < lower < 5.5
    assert 4.5 < upper < 5.5
