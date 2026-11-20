"""Test Signed vs Absolute attribution ranking on Fidelity metrics (50 flows per model).

Fulfills Phase 3/4 Review Item 0.4:
- Explains why SHAP deletion is worse than random for RF on CIC-IDS2017.
- Explains why RF-OVA on NSL-KDD shows poor insertion under absolute ranking.
- Compares absolute (|phi|) vs signed (phi descending) rankings on 50 flows.
- Small and fast runner with --max-minutes timeout.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import joblib
import numpy as np
from ids.explain.sampling import extract_cic_ids2017_samples, extract_nsl_kdd_samples
from ids.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Signed vs Absolute Ranking on Fidelity")
    parser.add_argument("--n-flows", type=int, default=50)
    parser.add_argument("--n-permutations", type=int, default=20)
    parser.add_argument("--max-minutes", type=float, default=5.0)
    return parser.parse_args()


def compute_deletion_insertion_curve(
    flow: np.ndarray,
    baseline: np.ndarray,
    order: np.ndarray,
    predict_fn: Any,
    k_steps: list[int],
) -> tuple[float, float]:
    """Compute normalized Deletion and Insertion AUCs given a feature order."""
    d = len(flow)
    # Deletion: start with original flow, replace top-k with baseline
    del_scores = []
    # Insertion: start with baseline, insert top-k from original flow
    ins_scores = []

    # k=0
    del_scores.append(float(predict_fn(flow[None, :])[0]))
    ins_scores.append(float(predict_fn(baseline[None, :])[0]))

    for k in k_steps:
        k_capped = min(k, d)
        mask_idx = order[:k_capped]

        del_flow = flow.copy()
        del_flow[mask_idx] = baseline[mask_idx]
        del_scores.append(float(predict_fn(del_flow[None, :])[0]))

        ins_flow = baseline.copy()
        ins_flow[mask_idx] = flow[mask_idx]
        ins_scores.append(float(predict_fn(ins_flow[None, :])[0]))

    # Normalized trapezoidal AUC
    steps_norm = np.array([0] + [min(k, d) for k in k_steps], dtype=np.float32) / d
    del_auc = float(np.trapz(del_scores, steps_norm))
    ins_auc = float(np.trapz(ins_scores, steps_norm))
    return del_auc, ins_auc


def evaluate_model_rankings(
    flows: np.ndarray,
    attributions: np.ndarray,
    predict_fns: list[Any],
    baseline: np.ndarray,
    n_perms: int = 20,
    seed: int = 42,
    timeout_sec: float = 300.0,
    start_time: float | None = None,
) -> dict[str, Any]:
    """Evaluate both absolute and signed rankings against random baseline on given flows."""
    if start_time is None:
        start_time = time.time()
    n_samples, n_features = flows.shape
    k_steps = [1, 2, 3, 5, 10, 20, 30, 40, n_features]

    abs_del_aucs = []
    abs_ins_aucs = []
    sgn_del_aucs = []
    sgn_ins_aucs = []
    rnd_del_aucs = []
    rnd_ins_aucs = []

    rng = np.random.default_rng(seed)

    for i in range(n_samples):
        if time.time() - start_time > timeout_sec:
            print(f"[TIMEOUT] Exceeded max minutes ({timeout_sec/60:.1f}m). Stopping early.")
            break
        flow = flows[i]
        attr = attributions[i]
        p_fn = predict_fns[i]

        # 1. Absolute ranking: |phi_j| descending
        order_abs = np.argsort(np.abs(attr))[::-1]
        d_abs, i_abs = compute_deletion_insertion_curve(flow, baseline, order_abs, p_fn, k_steps)
        abs_del_aucs.append(d_abs)
        abs_ins_aucs.append(i_abs)

        # 2. Signed ranking: phi_j descending (most positive first)
        order_sgn = np.argsort(attr)[::-1]
        d_sgn, i_sgn = compute_deletion_insertion_curve(flow, baseline, order_sgn, p_fn, k_steps)
        sgn_del_aucs.append(d_sgn)
        sgn_ins_aucs.append(i_sgn)

        # 3. Random baseline over n_perms
        r_del_list = []
        r_ins_list = []
        for _ in range(n_perms):
            order_rnd = rng.permutation(n_features)
            d_rnd, i_rnd = compute_deletion_insertion_curve(
                flow, baseline, order_rnd, p_fn, k_steps
            )
            r_del_list.append(d_rnd)
            r_ins_list.append(i_rnd)
        rnd_del_aucs.append(float(np.mean(r_del_list)))
        rnd_ins_aucs.append(float(np.mean(r_ins_list)))

    # Compute paired differences
    # Deletion paired diff: Random - Explainer (higher > 0 is better: dropped faster than random)
    paired_del_abs = np.array(rnd_del_aucs) - np.array(abs_del_aucs)
    paired_del_sgn = np.array(rnd_del_aucs) - np.array(sgn_del_aucs)

    # Insertion paired diff: Explainer - Random (higher > 0 is better: restored faster than random)
    paired_ins_abs = np.array(abs_ins_aucs) - np.array(rnd_ins_aucs)
    paired_ins_sgn = np.array(sgn_ins_aucs) - np.array(rnd_ins_aucs)

    return {
        "abs_del_mean": float(np.mean(abs_del_aucs)),
        "abs_ins_mean": float(np.mean(abs_ins_aucs)),
        "sgn_del_mean": float(np.mean(sgn_del_aucs)),
        "sgn_ins_mean": float(np.mean(sgn_ins_aucs)),
        "rnd_del_mean": float(np.mean(rnd_del_aucs)),
        "rnd_ins_mean": float(np.mean(rnd_ins_aucs)),
        "paired_del_diff_abs": float(np.mean(paired_del_abs)),
        "paired_del_diff_sgn": float(np.mean(paired_del_sgn)),
        "paired_ins_diff_abs": float(np.mean(paired_ins_abs)),
        "paired_ins_diff_sgn": float(np.mean(paired_ins_sgn)),
        "n_samples": n_samples,
    }


def main() -> None:
    args = parse_args()
    set_seed(42)
    t0 = time.time()
    print(
        f"Testing Signed vs Absolute Ranking on {args.n_flows} flows "
        f"(timeout={args.max_minutes}m)..."
    )

    # 1. CIC-IDS2017 RF Multiclass
    print("\n--- 1. CIC-IDS2017: Random Forest Multiclass ---")
    cic_shap_npz = np.load(
        "artifacts/cic_ids2017/explanations/shap_rf_multiclass.npz", allow_pickle=False
    )
    cic_samples = extract_cic_ids2017_samples()
    cic_bg_mean = np.mean(cic_samples.x_background, axis=0)

    # Load RF model
    rf_cic = joblib.load("artifacts/cic_ids2017/rf_multiclass.joblib")
    flows_cic = cic_samples.x_shap[: args.n_flows]
    attrs_cic = cic_shap_npz["attributions"][: args.n_flows]

    # Predict probability of predicted class
    preds_cic = rf_cic.predict(flows_cic)
    predict_fns_cic = []
    for p in preds_cic:
        c_idx = int(p)
        predict_fns_cic.append(lambda x, c=c_idx: rf_cic.predict_proba(x)[:, c])

    res_cic = evaluate_model_rankings(
        flows_cic, attrs_cic, predict_fns_cic, cic_bg_mean, n_perms=args.n_permutations
    )
    print(
        f"  Random Baseline: Del AUC={res_cic['rnd_del_mean']:.4f}, "
        f"Ins AUC={res_cic['rnd_ins_mean']:.4f}"
    )
    print(
        f"  Absolute Ranking (|phi|): Del AUC={res_cic['abs_del_mean']:.4f} "
        f"(Paired Diff: {res_cic['paired_del_diff_abs']:+.4f}) | "
        f"Ins AUC={res_cic['abs_ins_mean']:.4f} "
        f"(Paired Diff: {res_cic['paired_ins_diff_abs']:+.4f})"
    )
    print(
        f"  Signed Ranking   (phi):   Del AUC={res_cic['sgn_del_mean']:.4f} "
        f"(Paired Diff: {res_cic['paired_del_diff_sgn']:+.4f}) | "
        f"Ins AUC={res_cic['sgn_ins_mean']:.4f} "
        f"(Paired Diff: {res_cic['paired_ins_diff_sgn']:+.4f})"
    )

    # 2. NSL-KDD RF One-vs-All
    print("\n--- 2. NSL-KDD: Random Forest One-vs-All ---")
    nsl_shap_npz = np.load("artifacts/nsl_kdd/explanations/shap_rf_ova.npz", allow_pickle=False)
    nsl_samples = extract_nsl_kdd_samples()
    nsl_bg_mean = np.mean(nsl_samples.x_background, axis=0)

    # Load RF OVA ensemble
    rf_ova_nsl = joblib.load("artifacts/nsl_kdd/rf_ova_ensemble.joblib")
    flows_nsl = nsl_samples.x_shap[: args.n_flows]
    attrs_nsl = nsl_shap_npz["attributions"][: args.n_flows]

    # Predict probability of predicted class for OVA
    # In NSL-KDD RF OVA ensemble, predict_proba returns matrix over the classes
    predict_fns_nsl = []
    preds_nsl = rf_ova_nsl.predict(flows_nsl)
    for p in preds_nsl:
        c_idx = int(p)
        predict_fns_nsl.append(lambda x, c=c_idx: rf_ova_nsl.predict_proba(x)[:, c])

    res_nsl = evaluate_model_rankings(
        flows_nsl, attrs_nsl, predict_fns_nsl, nsl_bg_mean, n_perms=args.n_permutations
    )
    print(
        f"  Random Baseline: Del AUC={res_nsl['rnd_del_mean']:.4f}, "
        f"Ins AUC={res_nsl['rnd_ins_mean']:.4f}"
    )
    print(
        f"  Absolute Ranking (|phi|): Del AUC={res_nsl['abs_del_mean']:.4f} "
        f"(Paired Diff: {res_nsl['paired_del_diff_abs']:+.4f}) | "
        f"Ins AUC={res_nsl['abs_ins_mean']:.4f} "
        f"(Paired Diff: {res_nsl['paired_ins_diff_abs']:+.4f})"
    )
    print(
        f"  Signed Ranking   (phi):   Del AUC={res_nsl['sgn_del_mean']:.4f} "
        f"(Paired Diff: {res_nsl['paired_del_diff_sgn']:+.4f}) | "
        f"Ins AUC={res_nsl['sgn_ins_mean']:.4f} "
        f"(Paired Diff: {res_nsl['paired_ins_diff_sgn']:+.4f})"
    )

    print(f"\nCompleted in {time.time()-t0:.2f}s.")


if __name__ == "__main__":
    main()
