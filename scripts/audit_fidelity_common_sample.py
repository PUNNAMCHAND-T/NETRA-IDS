"""Fidelity audit on common sample (Phase 4 review Item c).

Evaluates Deletion AUC, Insertion AUC, 20-permutation random baseline (mean, std),
and Ratio on the identical common sample flows (200 for NSL-KDD, 449 for CIC-IDS2017)
for both SHAP and LIME across all 16 models.

Adheres to:
- AGENTS.md Rule H1, H2, H11, H14.
- docs/PROJECT_SPEC.md §7.
- Strict --max-minutes timeout limit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Add scripts directory to path to import helpers
sys.path.append(str(Path(__file__).resolve().parent))
from generate_report_tables import get_model_predict_fn  # noqa: E402
from ids.metrics.explanation_quality import compute_normalized_auc  # noqa: E402
from ids.models.dnn import DNNClassifier  # noqa: E402
from ids.models.svm import LinearSVMModel  # noqa: E402
from ids.models.tree_models import load_rf_model, load_xgb_model  # noqa: E402
from ids.utils.reproducibility import set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit fidelity on common LIME sample.")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=15.0,
        help="Max runtime allowed before saving partial results and exiting (default: 15.0 min)",
    )
    parser.add_argument(
        "--from-json",
        action="store_true",
        help="Regenerate markdown report from existing artifacts/audit_fidelity_common_sample.json",
    )
    return parser.parse_args()


def evaluate_common_flow_fidelity(
    predict_fn: Any,
    x_flow: np.ndarray,
    attributions: np.ndarray,
    k_steps: list[int],
    n_random_orders: int = 20,
    seed: int = 42,
) -> dict[str, float]:
    """Vectorized computation of deletion, insertion, and random baselines."""
    d = len(x_flow)
    base = np.zeros(d, dtype=np.float32)
    ranked = np.argsort(np.abs(attributions))[::-1]
    k_eval = [0] + [min(k, d) for k in k_steps if k < d] + [d]
    k_eval = sorted(list(set(k_eval)))
    n_k = len(k_eval) - 1

    # Explainer perturbed vectors
    del_s = [
        x_flow.copy() if k >= d else np.where(np.isin(np.arange(d), ranked[:k]), base, x_flow)
        for k in k_eval[1:]
    ]
    ins_s = [
        base.copy() if k == 0 else np.where(np.isin(np.arange(d), ranked[:k]), x_flow, base)
        for k in k_eval[1:]
    ]

    # Random permutations
    rng = np.random.default_rng(seed)
    r_del = []
    r_ins = []
    for _ in range(n_random_orders):
        p = rng.permutation(d)
        for k in k_eval[1:]:
            xd = x_flow.copy()
            xi = base.copy()
            if k < d:
                xd[p[:k]] = base[p[:k]]
                xi[p[:k]] = x_flow[p[:k]]
            else:
                xd[:] = base
                xi[:] = x_flow
            r_del.append(xd)
            r_ins.append(xi)

    all_mat = np.vstack(
        [x_flow.reshape(1, -1), base.reshape(1, -1)] + del_s + ins_s + r_del + r_ins
    )
    preds = predict_fn(all_mat)

    orig_score = float(preds[0])
    base_score = float(preds[1])

    del_preds = preds[2 : 2 + n_k]
    ins_preds = preds[2 + n_k : 2 + 2 * n_k]

    r_offset = 2 + 2 * n_k
    r_del_preds = preds[r_offset : r_offset + n_random_orders * n_k].reshape(n_random_orders, n_k)
    r_ins_preds = preds[r_offset + n_random_orders * n_k :].reshape(n_random_orders, n_k)

    del_auc = compute_normalized_auc(k_eval, np.array([orig_score] + list(del_preds)), d)
    ins_auc = compute_normalized_auc(k_eval, np.array([base_score] + list(ins_preds)), d)

    r_del_aucs = [
        compute_normalized_auc(k_eval, np.array([orig_score] + list(row)), d) for row in r_del_preds
    ]
    r_ins_aucs = [
        compute_normalized_auc(k_eval, np.array([base_score] + list(row)), d) for row in r_ins_preds
    ]

    mean_rd = float(np.mean(r_del_aucs))
    std_rd = float(np.std(r_del_aucs))
    mean_ri = float(np.mean(r_ins_aucs))
    std_ri = float(np.std(r_ins_aucs))

    return {
        "del_auc": del_auc,
        "ins_auc": ins_auc,
        "rand_del_mean": mean_rd,
        "rand_del_std": std_rd,
        "rand_ins_mean": mean_ri,
        "rand_ins_std": std_ri,
        "del_ratio": del_auc / mean_rd if abs(mean_rd) > 1e-8 else 1.0,
        "ins_ratio": ins_auc / mean_ri if abs(mean_ri) > 1e-8 else 1.0,
        "rel_drop": mean_rd - del_auc,
        "rel_gain": ins_auc - mean_ri,
    }


def main() -> None:
    args = parse_args()
    set_seed(42)
    start_time = time.time()
    max_seconds = args.max_minutes * 60.0

    out_json = Path("artifacts/audit_fidelity_common_sample.json")
    out_md = Path("artifacts/audit_fidelity_common_sample.md")

    if args.from_json:
        if not out_json.exists():
            raise FileNotFoundError(f"{out_json} does not exist. Run without --from-json first.")
        print(f"Loading existing results from {out_json}...")
        with open(out_json, encoding="utf-8") as f:
            all_results: list[dict[str, Any]] = json.load(f)
    else:
        print("=================================================================")
        print("   FIDELITY AUDIT ON COMMON SAMPLE (SHAP vs LIME COMMON FLOWS)   ")
        print("=================================================================")
        print(f"Time limit: {args.max_minutes:.1f} minutes ({max_seconds:.0f} seconds)")

        datasets = ["nsl_kdd", "cic_ids2017"]
        k_steps = [1, 2, 3, 5, 10, 20, 40]
        all_results = []

        for ds_name in datasets:
            art_dir = Path("artifacts") / ds_name
            samp_dir = art_dir / "samples"
            exp_dir = art_dir / "explanations"

            # Load samples
            lime_samp = np.load(samp_dir / f"{ds_name}_lime_sample.npz", allow_pickle=False)
            shap_samp = np.load(samp_dir / f"{ds_name}_shap_sample.npz", allow_pickle=False)
            bg_samp = np.load(samp_dir / f"{ds_name}_background.npz", allow_pickle=False)

            x_common = lime_samp["X"]
            bg_x = bg_samp["X"]
            bg_mean = np.mean(bg_x, axis=0)
            n_common = len(x_common)

            # Mapping from common lime sample to shap sample
            shap_indices = shap_samp["indices"]
            lime_indices = lime_samp["indices"]
            shap_mapping = [np.where(shap_indices == idx)[0][0] for idx in lime_indices]

            # Model configs per dataset
            if ds_name == "nsl_kdd":
                model_configs = [
                    ("rf_multiclass", "rf", False, art_dir / "rf_multiclass.joblib"),
                    ("rf_ova", "rf", True, art_dir / "rf_ova_ensemble.joblib"),
                    ("xgb_multiclass", "xgb", False, art_dir / "xgb_multiclass.json"),
                    ("xgb_ova", "xgb", True, art_dir / "xgb_ova"),
                    ("dnn_multiclass", "dnn", False, art_dir / "dnn_multiclass.pt"),
                    ("dnn_ova", "dnn", True, art_dir / "dnn_ova"),
                    ("svm_ovr", "svm", False, art_dir / "svm_ovr.npz"),
                    ("svm_crammer_singer", "svm", False, art_dir / "svm_crammer_singer.npz"),
                    ("svm_ova", "svm", True, art_dir / "svm_ova"),
                ]
                class_names = [str(c) for c in shap_samp["class_names"]]
            else:
                model_configs = [
                    ("rf_multiclass", "rf", False, art_dir / "rf_multiclass.joblib"),
                    ("rf_ova", "rf", True, art_dir / "rf_ova_models"),
                    ("xgb_multiclass", "xgb", False, art_dir / "xgb_multiclass.json"),
                    ("xgb_ova", "xgb", True, art_dir / "xgb_ova_models"),
                    ("dnn_multiclass", "dnn", False, art_dir / "dnn_multiclass.pt"),
                    ("dnn_ova", "dnn", True, art_dir / "dnn_ova_models"),
                    ("svm_ovr", "svm", False, art_dir / "svm_ovr.npz"),
                ]
                class_names = [str(c) for c in shap_samp["class_names"]]

            for m_name, m_type, is_ova, m_path in model_configs:
                elapsed = time.time() - start_time
                if elapsed >= max_seconds:
                    print(f"[TIMEOUT] Exceeded --max-minutes ({args.max_minutes}). Exiting.")
                    break

                print(
                    f"\n>>> [{ds_name.upper()}] Model: {m_name} (common n={n_common}) <<<",
                    flush=True,
                )

                # Load model object
                if m_type == "rf":
                    if not is_ova:
                        model_obj = load_rf_model(m_path)
                    else:
                        if ds_name == "nsl_kdd":
                            model_obj = load_rf_model(m_path).models
                        else:
                            model_obj = {}
                            for c in class_names:
                                san = c.replace(" ", "_").replace("-", "_")
                                model_obj[c] = load_rf_model(m_path / f"rf_ova_{san}.joblib")
                elif m_type == "xgb":
                    if not is_ova:
                        model_obj = load_xgb_model(m_path)
                    else:
                        model_obj = {}
                        for c in class_names:
                            san = c.replace(" ", "_").replace("-", "_")
                            fname = (
                                f"xgb_ova_{san}.json"
                                if ds_name == "cic_ids2017"
                                else f"xgb_ova_{c}.json"
                            )
                            model_obj[c] = load_xgb_model(m_path / fname)
                elif m_type == "dnn":
                    if not is_ova:
                        model_obj = DNNClassifier.load(
                            m_path, manifest_path=Path("artifacts/manifest.json")
                        )
                    else:
                        model_obj = {}
                        for c in class_names:
                            san = c.replace(" ", "_").replace("-", "_")
                            fname = (
                                f"dnn_ova_{san}.pt"
                                if ds_name == "cic_ids2017"
                                else f"dnn_ova_{c}.pt"
                            )
                            model_obj[c] = DNNClassifier.load(
                                m_path / fname, manifest_path=Path("artifacts/manifest.json")
                            )
                elif m_type == "svm":
                    if not is_ova:
                        model_obj = LinearSVMModel.load(
                            m_path, manifest_path=Path("artifacts/manifest.json")
                        )
                    else:
                        model_obj = {}
                        for c in class_names:
                            model_obj[c] = LinearSVMModel.load(
                                m_path / f"svm_ova_{c}.npz",
                                manifest_path=Path("artifacts/manifest.json"),
                            )

                # Load explanations
                shap_exp = np.load(exp_dir / f"shap_{m_name}.npz", allow_pickle=False)
                lime_exp = np.load(exp_dir / f"lime_{m_name}.npz", allow_pickle=False)

                shap_attrs = shap_exp["attributions"][shap_mapping]
                shap_preds = shap_exp["predicted_labels"][shap_mapping]

                lime_attrs = lime_exp["attributions"]
                lime_preds = lime_exp["predicted_labels"]

                # Evaluate SHAP and LIME on common flows
                for explainer_name, attrs, preds in [
                    ("SHAP", shap_attrs, shap_preds),
                    ("LIME_slopes", lime_attrs, lime_preds),
                    ("LIME_contrib", lime_attrs * (x_common - bg_mean), lime_preds),
                ]:
                    del_aucs = []
                    ins_aucs = []
                    rand_d_means = []
                    rand_d_stds = []
                    rand_i_means = []
                    rand_i_stds = []
                    del_ratios = []
                    ins_ratios = []
                    rel_drops = []
                    rel_gains = []

                    t_exp_0 = time.time()
                    for i in range(n_common):
                        pred_c = str(preds[i])
                        pred_fn = get_model_predict_fn(
                            m_name, model_obj, m_type, is_ova, class_names, pred_c
                        )

                        res_flow = evaluate_common_flow_fidelity(
                            predict_fn=pred_fn,
                            x_flow=x_common[i],
                            attributions=attrs[i],
                            k_steps=k_steps,
                            n_random_orders=20,
                            seed=42 + i,
                        )
                        del_aucs.append(res_flow["del_auc"])
                        ins_aucs.append(res_flow["ins_auc"])
                        rand_d_means.append(res_flow["rand_del_mean"])
                        rand_d_stds.append(res_flow["rand_del_std"])
                        rand_i_means.append(res_flow["rand_ins_mean"])
                        rand_i_stds.append(res_flow["rand_ins_std"])
                        del_ratios.append(res_flow["del_ratio"])
                        ins_ratios.append(res_flow["ins_ratio"])
                        rel_drops.append(res_flow["rel_drop"])
                        rel_gains.append(res_flow["rel_gain"])

                    row = {
                        "dataset": ds_name.upper(),
                        "model": m_name,
                        "explainer": explainer_name,
                        "n_flows": n_common,
                        "del_auc_mean": float(np.mean(del_aucs)),
                        "del_auc_std": float(np.std(del_aucs)),
                        "rand_del_mean": float(np.mean(rand_d_means)),
                        "rand_del_std": float(np.mean(rand_d_stds)),
                        "del_ratio": float(np.mean(del_ratios)),
                        "ins_auc_mean": float(np.mean(ins_aucs)),
                        "ins_auc_std": float(np.std(ins_aucs)),
                        "rand_ins_mean": float(np.mean(rand_i_means)),
                        "rand_ins_std": float(np.mean(rand_i_stds)),
                        "ins_ratio": float(np.mean(ins_ratios)),
                        "rel_drop_mean": float(np.mean(rel_drops)),
                        "rel_gain_mean": float(np.mean(rel_gains)),
                        "runtime_sec": round(time.time() - t_exp_0, 2),
                    }
                    all_results.append(row)
                    print(
                        f"  {explainer_name:12s} | Del AUC: {row['del_auc_mean']:.4f} vs "
                        f"Rand Del: {row['rand_del_mean']:.4f} | Ratio: {row['del_ratio']:.4f} | "
                        f"Drop: {row['rel_drop_mean']:.4f} ({row['runtime_sec']:.1f}s)",
                        flush=True,
                    )

        # Save JSON artifact
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved raw results to: {out_json}")

    # Generate Markdown Table
    col_hdr1 = (
        "| Dataset | Model Architecture | Explainer | Deletion AUC (mean +/- std) | "
        "Rand Del Baseline (mean +/- std) | Del Ratio (lower better) | Rel Drop (higher better) | "
        "Insertion AUC (mean +/- std) | Rand Ins Baseline (mean +/- std) | "
        "Ins Ratio (higher better) | Rel Gain (higher better) |"
    )
    col_hdr2 = "|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [
        "# Fidelity Audit on Common Sample (SHAP vs LIME Common Flows)",
        "",
        "**Sample Sizes**: NSL-KDD n=200, CIC-IDS2017 n=449 (identical evaluation flows per pair).",
        "**Formulae**:",
        (
            "- **Relative Deletion Drop**: "
            r"$\text{Drop} = \text{AUC}_{\text{random}} - \text{AUC}_{\text{explainer}}$ "
            "(higher is better; represents accelerated confidence drop)."
        ),
        (
            "- **Relative Insertion Gain**: "
            r"$\text{Gain} = \text{AUC}_{\text{explainer}} - \text{AUC}_{\text{random}}$ "
            "(higher is better; represents accelerated confidence recovery)."
        ),
        (
            "- **Deletion Ratio**: "
            r"$\text{Ratio}_{\text{del}} = "
            r"\text{AUC}_{\text{explainer}} / \text{AUC}_{\text{random}}$ "
            "(lower is better; < 1.0 indicates outperforming random baseline)."
        ),
        (
            "- **Insertion Ratio**: "
            r"$\text{Ratio}_{\text{ins}} = "
            r"\text{AUC}_{\text{explainer}} / \text{AUC}_{\text{random}}$ "
            "(higher is better; > 1.0 indicates outperforming random baseline)."
        ),
        "",
        col_hdr1,
        col_hdr2,
    ]
    for r in all_results:
        lines.append(
            f"| **{r['dataset']}** | `{r['model']}` | **{r['explainer']}** | "
            f"{r['del_auc_mean']:.4f} +/- {r['del_auc_std']:.4f} | "
            f"{r['rand_del_mean']:.4f} +/- {r['rand_del_std']:.4f} | "
            f"**{r['del_ratio']:.4f}** | {r['rel_drop_mean']:.4f} | "
            f"{r['ins_auc_mean']:.4f} +/- {r['ins_auc_std']:.4f} | "
            f"{r['rand_ins_mean']:.4f} +/- {r['rand_ins_std']:.4f} | "
            f"**{r['ins_ratio']:.4f}** | {r['rel_gain_mean']:.4f} |"
        )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved markdown report to: {out_md}")
    print(f"\nExecution finished in {time.time() - start_time:.2f} s")


if __name__ == "__main__":
    main()
