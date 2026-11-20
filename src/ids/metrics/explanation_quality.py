"""Explanation-quality metrics module (Phase 4: Tasks T4.1 - T4.5).

Adheres to:
- AGENTS.md Rule H1, H2, H11, H13, H14.
- docs/PROJECT_SPEC.md §7:
  - Fidelity (Deletion & Insertion curves, normalized AUC, random-order baseline comparison).
  - Stability (Neighbor perturbations under Gaussian noise, Top-10 Jaccard, Spearman correlation,
    and LIME self-stability across seeds).
  - Consistency (SHAP vs LIME agreement, Multiclass vs One-vs-All agreement, RF vs XGBoost).
  - Sparsity (Features to reach 80% total absolute attribution, median and quartiles).
- Known-answer test requirements (T4.1).
- 95% bootstrap confidence intervals over flows (1,000 resamples, fixed seed).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# 1. Fidelity: Deletion and Insertion Curves
# ---------------------------------------------------------------------------


@dataclass
class FidelityCurveResult:
    """Container for fidelity curve evaluation over a set of flows."""

    k_values: list[int]
    deletion_scores: np.ndarray  # shape: (n_samples, len(k_values))
    insertion_scores: np.ndarray  # shape: (n_samples, len(k_values))
    deletion_auc: np.ndarray  # shape: (n_samples,) normalized AUC [0, 1]
    insertion_auc: np.ndarray  # shape: (n_samples,) normalized AUC [0, 1]
    random_deletion_auc: np.ndarray  # shape: (n_samples,)
    random_insertion_auc: np.ndarray  # shape: (n_samples,)
    relative_deletion_drop: np.ndarray  # shape: (n_samples,) (random_auc - explainer_auc)
    relative_insertion_gain: np.ndarray  # shape: (n_samples,) (explainer_auc - random_auc)


def compute_normalized_auc(k_values: list[int], scores: np.ndarray, total_features: int) -> float:
    """Compute normalized trapezoidal Area Under the Curve (AUC) over [0, 1].

    Parameters
    ----------
    k_values : list[int]
        Number of features replaced/inserted at each step, e.g. [0, 1, 2, 3, 5, 10, ..., d].
    scores : np.ndarray
        Model evaluation scores at each step k.
    total_features : int
        Total feature dimension d.

    Returns
    -------
    float
        Normalized area under the curve in [0, 1].
    """
    x_norm = np.array(k_values, dtype=np.float64) / float(total_features)
    y = np.array(scores, dtype=np.float64)
    # Trapezoidal integration normalized by domain length (1.0)
    area = float(np.trapz(y, x_norm))
    return area


def evaluate_sample_fidelity(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_flow: np.ndarray,
    attributions: np.ndarray,
    pred_class_idx: int,
    k_steps: list[int],
    baseline_vec: np.ndarray | None = None,
    n_random_orders: int = 20,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Compute deletion AUC, insertion AUC, and random baseline AUCs for a single flow.

    Fidelity (deletion): Rank features by |attribution| descending for the predicted class;
    replace top k features by the training baseline (zero in standardized space);
    record score. Normalized area under curve (lower is better).

    Fidelity (insertion): Start from the baseline mean vector; insert top-k features;
    record score. Normalized area under curve (higher is better).

    Parameters
    ----------
    predict_fn : Callable[[np.ndarray], np.ndarray]
        Model prediction function returning 1D array of predicted class scores.
    x_flow : np.ndarray
        Single sample feature vector of shape (d,).
    attributions : np.ndarray
        Feature attributions of shape (d,) for the predicted class.
    pred_class_idx : int
        Target predicted class index.
    k_steps : list[int]
        Feature subset sizes k, e.g. [1, 2, 3, 5, 10, 20, 40, d].
    baseline_vec : np.ndarray | None
        Baseline mean vector (zeros if standardized).
    n_random_orders : int
        Number of random permutations for baseline comparison (default 20).
    seed : int
        Fixed random seed.

    Returns
    -------
    tuple[float, float, float, float]
        (deletion_auc, insertion_auc, random_deletion_auc, random_insertion_auc)
    """
    d = len(x_flow)
    base = np.zeros(d, dtype=np.float32) if baseline_vec is None else baseline_vec

    # 1. Rank features by |attribution| descending
    ranked_indices = np.argsort(np.abs(attributions))[::-1]

    # Full k sequence starting at 0
    k_eval = [0] + [min(k, d) for k in k_steps if k < d] + [d]
    k_eval = sorted(list(set(k_eval)))

    # Compute baseline score at k=0
    # Original score
    orig_score = float(predict_fn(x_flow.reshape(1, -1))[0])
    base_score = float(predict_fn(base.reshape(1, -1))[0])

    # Deletion curve
    del_scores = [orig_score]
    # Batch perturbed instances
    del_samples = []
    for k in k_eval[1:]:
        x_del = x_flow.copy()
        if k < d:
            x_del[ranked_indices[:k]] = base[ranked_indices[:k]]
        else:
            x_del[:] = base
        del_samples.append(x_del)

    del_preds = predict_fn(np.array(del_samples))
    del_scores.extend([float(s) for s in del_preds])
    del_auc = compute_normalized_auc(k_eval, np.array(del_scores), d)

    # Insertion curve
    ins_scores = [base_score]
    ins_samples = []
    for k in k_eval[1:]:
        x_ins = base.copy()
        if k < d:
            x_ins[ranked_indices[:k]] = x_flow[ranked_indices[:k]]
        else:
            x_ins[:] = x_flow
        ins_samples.append(x_ins)

    ins_preds = predict_fn(np.array(ins_samples))
    ins_scores.extend([float(s) for s in ins_preds])
    ins_auc = compute_normalized_auc(k_eval, np.array(ins_scores), d)

    # Random baseline (average of n_random_orders permutations)
    rng = np.random.default_rng(seed)
    rand_del_aucs = []
    rand_ins_aucs = []

    for _ in range(n_random_orders):
        rand_indices = rng.permutation(d)
        r_del_samples = []
        r_ins_samples = []
        for k in k_eval[1:]:
            x_rd = x_flow.copy()
            x_ri = base.copy()
            if k < d:
                x_rd[rand_indices[:k]] = base[rand_indices[:k]]
                x_ri[rand_indices[:k]] = x_flow[rand_indices[:k]]
            else:
                x_rd[:] = base
                x_ri[:] = x_flow
            r_del_samples.append(x_rd)
            r_ins_samples.append(x_ri)

        r_del_preds = predict_fn(np.array(r_del_samples))
        r_ins_preds = predict_fn(np.array(r_ins_samples))

        r_del_s = [orig_score] + [float(s) for s in r_del_preds]
        r_ins_s = [base_score] + [float(s) for s in r_ins_preds]

        rand_del_aucs.append(compute_normalized_auc(k_eval, np.array(r_del_s), d))
        rand_ins_aucs.append(compute_normalized_auc(k_eval, np.array(r_ins_s), d))

    avg_rand_del_auc = float(np.mean(rand_del_aucs))
    avg_rand_ins_auc = float(np.mean(rand_ins_aucs))

    return del_auc, ins_auc, avg_rand_del_auc, avg_rand_ins_auc


# ---------------------------------------------------------------------------
# 2. Stability: Perturbation and Self-Stability
# ---------------------------------------------------------------------------


def compute_top_k_jaccard(attr1: np.ndarray, attr2: np.ndarray, k: int = 10) -> float:
    """Compute Jaccard overlap between top-k absolute features of two attributions."""
    top1 = set(np.argsort(np.abs(attr1))[-k:])
    top2 = set(np.argsort(np.abs(attr2))[-k:])
    union = top1 | top2
    if not union:
        return 1.0
    return float(len(top1 & top2) / len(union))


def compute_spearman_rank(attr1: np.ndarray, attr2: np.ndarray) -> float:
    """Compute Spearman rank correlation between two attributions."""
    if np.allclose(attr1, attr2):
        return 1.0
    rho, _ = spearmanr(attr1, attr2)
    return 0.0 if np.isnan(rho) else float(rho)


def evaluate_perturbation_stability(
    explainer_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_flow: np.ndarray,
    orig_attribution: np.ndarray,
    continuous_mask: np.ndarray,
    n_neighbors: int = 10,
    noise_std: float = 0.05,
    top_k: int = 10,
    seed: int = 42,
) -> tuple[float, float, int]:
    """Compute perturbation stability under Gaussian noise on continuous features.

    Parameters
    ----------
    explainer_fn : Callable[[np.ndarray, np.ndarray], np.ndarray]
        Function taking (x_neighbors, pred_classes) and returning attributions.
    predict_fn : Callable[[np.ndarray], np.ndarray]
        Function taking x_batch and returning predicted class array.
    x_flow : np.ndarray
        Original feature vector of shape (d,).
    orig_attribution : np.ndarray
        Original attribution vector of shape (d,).
    continuous_mask : np.ndarray
        Boolean array of shape (d,) indicating continuous features to perturb.
    n_neighbors : int
        Number of perturbed neighbors to generate (default 10).
    noise_std : float
        Noise standard deviation (default 0.05).
    top_k : int
        Top-k features for Jaccard overlap (default 10).
    seed : int
        Fixed random seed.

    Returns
    -------
    tuple[float, float, int]
        (mean_top_k_jaccard, mean_spearman_rho, valid_neighbors_count)
    """
    rng = np.random.default_rng(seed)
    d = len(x_flow)

    orig_pred = predict_fn(x_flow.reshape(1, -1))[0]

    # Generate candidate neighbors
    candidate_neighbors = []
    for _ in range(n_neighbors * 3):  # over-sample to ensure enough label-preserving neighbors
        noise = np.zeros(d, dtype=np.float32)
        noise[continuous_mask] = rng.normal(0.0, noise_std, size=np.sum(continuous_mask))
        neighbor = x_flow + noise
        candidate_neighbors.append(neighbor)

    candidate_arr = np.array(candidate_neighbors, dtype=np.float32)
    candidate_preds = predict_fn(candidate_arr)

    # Filter neighbors whose predicted class matches original
    valid_mask = candidate_preds == orig_pred
    valid_neighbors = candidate_arr[valid_mask][:n_neighbors]
    valid_count = len(valid_neighbors)

    if valid_count == 0:
        return 0.0, 0.0, 0

    valid_preds = np.full(valid_count, orig_pred)
    neighbor_attrs = explainer_fn(valid_neighbors, valid_preds)

    jaccards = []
    spearmans = []
    for i in range(valid_count):
        jaccards.append(compute_top_k_jaccard(orig_attribution, neighbor_attrs[i], k=top_k))
        spearmans.append(compute_spearman_rank(orig_attribution, neighbor_attrs[i]))

    return float(np.mean(jaccards)), float(np.mean(spearmans)), valid_count


# ---------------------------------------------------------------------------
# 3. Consistency: Explainer Agreement and Model Agreement
# ---------------------------------------------------------------------------


def evaluate_explanation_consistency(
    attr1_matrix: np.ndarray,
    attr2_matrix: np.ndarray,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-flow Spearman correlation and Top-k Jaccard overlap between two attributions.

    Parameters
    ----------
    attr1_matrix : np.ndarray
        Attributions from explainer/model 1, shape (N, d).
    attr2_matrix : np.ndarray
        Attributions from explainer/model 2, shape (N, d).
    top_k : int
        Top-k features for Jaccard overlap (default 10).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (spearmans, jaccards) arrays of shape (N,).
    """
    n_samples = len(attr1_matrix)
    spearmans = np.zeros(n_samples, dtype=np.float32)
    jaccards = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        jaccards[i] = compute_top_k_jaccard(attr1_matrix[i], attr2_matrix[i], k=top_k)
        spearmans[i] = compute_spearman_rank(attr1_matrix[i], attr2_matrix[i])

    return spearmans, jaccards


# ---------------------------------------------------------------------------
# 4. Sparsity: Features to Reach 80% Absolute Attribution
# ---------------------------------------------------------------------------


def compute_sparsity_per_flow(attributions: np.ndarray, threshold: float = 0.8) -> np.ndarray:
    """Compute minimum number of features needed to reach threshold fraction of total |attribution|.

    Parameters
    ----------
    attributions : np.ndarray
        Matrix of attributions of shape (N, d).
    threshold : float
        Cumulative attribution fraction (default 0.8).

    Returns
    -------
    np.ndarray
        Array of feature counts of shape (N,).
    """
    n_samples, d = attributions.shape
    sparsity_counts = np.zeros(n_samples, dtype=np.int32)

    for i in range(n_samples):
        abs_vals = np.abs(attributions[i])
        total_abs = float(np.sum(abs_vals))
        if total_abs == 0.0:
            sparsity_counts[i] = 1
            continue

        sorted_vals = np.sort(abs_vals)[::-1]
        cumsum = np.cumsum(sorted_vals)
        k = int(np.searchsorted(cumsum, threshold * total_abs)) + 1
        sparsity_counts[i] = min(k, d)

    return sparsity_counts


# ---------------------------------------------------------------------------
# 5. Uncertainty: 95% Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------


def compute_bootstrap_ci(
    values: np.ndarray,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and empirical bootstrap confidence intervals over samples.

    Parameters
    ----------
    values : np.ndarray
        1D array of sample metric values.
    n_bootstraps : int
        Number of bootstrap resamples (default 1000).
    ci : float
        Confidence interval level (default 0.95).
    seed : int
        Fixed random seed.

    Returns
    -------
    tuple[float, float, float]
        (mean, ci_lower, ci_upper)
    """
    clean_vals = np.asarray(values, dtype=np.float64)
    clean_vals = clean_vals[np.isfinite(clean_vals)]
    if len(clean_vals) == 0:
        return 0.0, 0.0, 0.0

    mean_val = float(np.mean(clean_vals))
    if len(clean_vals) == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    n = len(clean_vals)
    boot_means = np.zeros(n_bootstraps, dtype=np.float64)

    for b in range(n_bootstraps):
        resample = rng.choice(clean_vals, size=n, replace=True)
        boot_means[b] = np.mean(resample)

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100.0))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))

    return mean_val, lower, upper
