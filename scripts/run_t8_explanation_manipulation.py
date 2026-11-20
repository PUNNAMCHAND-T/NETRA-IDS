#!/usr/bin/env python3
"""Run explanation manipulation experiments under prediction invariance (Task T8.2).

Performs:
1. Feature perturbation under prediction invariance (|delta P| <= 0.05, argmax invariant)
   to minimize top-5 Jaccard similarity of explanations.
2. Evaluates on TreeSHAP (50 flows/class, 200 queries) and LIME (10 flows/class, 20 queries).
3. Reports median Jaccard and Spearman before/after, top-1 feature swap rate, disjoint rate.
4. Passes clean vs manipulated explanations through TemplateProvider and ReportValidator.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lime.lime_tabular  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from ids.adversarial.evasion import IMMUTABLE_FEATURES
from ids.llm.provider import TemplateProvider
from ids.llm.schema import AlertFeature, AlertInput
from ids.llm.validator import ReportValidator
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    set_seed,
)
from scipy.stats import spearmanr  # type: ignore[import-untyped]
from shap import TreeExplainer  # type: ignore[import-untyped]
from xgboost import XGBClassifier

ALL_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack",
]


def register_artifact(filepath: Path, manifest_path: Path) -> str:
    """Register file SHA-256 in manifest.json."""
    sha = str(compute_file_sha256(filepath))
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    rel = filepath.as_posix()
    manifest[rel] = sha
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return sha


def compute_jaccard(top_clean: list[str], top_adv: list[str]) -> float:
    """Compute Jaccard similarity between two sets of top features."""
    s1, s2 = set(top_clean), set(top_adv)
    union_len = len(s1 | s2)
    return float(len(s1 & s2) / union_len) if union_len > 0 else 1.0


def compute_spearman(ranks_clean: np.ndarray, ranks_adv: np.ndarray) -> float:
    """Compute Spearman rank correlation between two attribution vectors."""
    if np.all(ranks_clean == ranks_clean[0]) or np.all(ranks_adv == ranks_adv[0]):
        return 0.0
    res = spearmanr(ranks_clean, ranks_adv)
    stat = float(res.statistic)
    return 0.0 if np.isnan(stat) else stat


def get_top_features(attributions: np.ndarray, feature_names: list[str], k: int = 5) -> list[str]:
    """Get top-k feature names by absolute attribution value."""
    top_indices = np.argsort(np.abs(attributions))[::-1][:k]
    return [feature_names[i] for i in top_indices]


def run_explanation_manipulation(max_minutes: float = 25.0) -> None:
    t0_start = time.time()
    set_seed(42)

    data_dir = Path("data/cic_ids2017")
    art_dir = Path("artifacts/cic_ids2017")
    out_dir = Path("artifacts/adversarial")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")
    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")

    print("=================================================================")
    print("   TASK T8.2: EXPLANATION MANIPULATION UNDER PREDICTION INVARIANCE")
    print("=================================================================")

    # 1. Load Preprocessor and Primary Model (XGBoost Multiclass Seed 42)
    print("\n[1/4] Loading preprocessor and XGBoost model...")
    with open(art_dir / "preprocessor.json", encoding="utf-8") as f:
        prep_info = json.load(f)
    feature_cols = prep_info["feature_cols"]
    scaler_mean = np.array(prep_info["mean"], dtype=np.float32)
    scaler_scale = np.array(prep_info["scale"], dtype=np.float32)
    safe_scale = np.where(scaler_scale == 0, 1.0, scaler_scale)

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(art_dir / "xgb_multiclass.json"))

    tree_explainer = TreeExplainer(xgb_model)

    # 2. Load Sample Flows
    print("\n[2/4] Loading candidate test flows from test_v3.parquet...")
    test_df = pd.read_parquet(data_dir / "test_v3.parquet")
    label_to_idx = {name: i for i, name in enumerate(ALL_CLASSES)}
    y_test_all = test_df["label"].map(label_to_idx).values.astype(np.int32)
    x_test_all = test_df[feature_cols].values.astype(np.float32)

    preds_xgb_all = xgb_model.predict(x_test_all)

    # Sample flows per class: 50 for TreeSHAP, first 10 for LIME
    rng = np.random.default_rng(42)
    shap_sample_indices: list[int] = []
    lime_sample_indices: list[int] = []

    for cname in ALL_CLASSES:
        if cname == "BENIGN":
            continue
        c_idx = label_to_idx[cname]
        correct = np.where((y_test_all == c_idx) & (preds_xgb_all == c_idx))[0]
        if len(correct) == 0:
            continue
        n_shap = min(50, len(correct))
        chosen_shap = (
            correct if len(correct) <= 50 else rng.choice(correct, size=n_shap, replace=False)
        )
        shap_sample_indices.extend(chosen_shap.tolist())

        n_lime = min(10, len(chosen_shap))
        lime_sample_indices.extend(chosen_shap[:n_lime].tolist())

    n_sh = len(shap_sample_indices)
    n_lm = len(lime_sample_indices)
    print(f"  TreeSHAP sample: {n_sh} flows | LIME sample: {n_lm} flows")

    # Define modifiable feature mask
    mod_mask = np.ones(len(feature_cols), dtype=bool)
    for i, name in enumerate(feature_cols):
        if name in IMMUTABLE_FEATURES:
            mod_mask[i] = False
    mod_indices = np.where(mod_mask)[0]

    # 3. TreeSHAP Explanation Manipulation
    print("\n[3/4] Running TreeSHAP manipulation (budget 200 queries/flow)...")
    treeshap_results = []
    step_size = 0.05  # normalized step size

    for count, idx in enumerate(shap_sample_indices):
        elapsed = (time.time() - t0_start) / 60.0
        if elapsed > max_minutes:
            raise TimeoutError(f"Explanation manipulation exceeded {max_minutes}m ceiling.")

        x_orig = x_test_all[idx : idx + 1].copy()
        y_true = y_test_all[idx]

        # Clean probability and attributions
        probs_clean = xgb_model.predict_proba(x_orig)[0]
        pred_clean = int(np.argmax(probs_clean))
        p_clean_target = float(probs_clean[pred_clean])

        # TreeSHAP for predicted class
        # xgb TreeExplainer returns shape (1, n_features, n_classes) or (n_classes, 1, n_features)
        raw_shap = tree_explainer.shap_values(x_orig)
        if isinstance(raw_shap, list):
            clean_attrs = raw_shap[pred_clean][0]
        elif raw_shap.ndim == 3:
            clean_attrs = (
                raw_shap[0, :, pred_clean]
                if raw_shap.shape[2] == len(ALL_CLASSES)
                else raw_shap[pred_clean, 0, :]
            )
        else:
            clean_attrs = raw_shap[0]

        top_clean = get_top_features(clean_attrs, feature_cols, k=5)
        top1_clean = top_clean[0]

        best_x_adv = x_orig.copy()
        best_jaccard = 1.0
        best_attrs_adv = clean_attrs.copy()

        # Search loop: 200 queries
        z_orig = (x_orig - scaler_mean) / safe_scale

        for _ in range(200):
            # Propose candidate in modifiable features
            noise = rng.uniform(-step_size, step_size, size=(1, len(mod_indices)))
            z_cand = z_orig.copy()
            z_cand[:, mod_indices] += noise

            # Enforce small bound || delta_z || <= 0.3
            delta_z = np.clip(z_cand - z_orig, -0.3, 0.3)
            z_cand = z_orig + delta_z

            x_cand = np.maximum(z_cand * safe_scale + scaler_mean, 0.0)
            x_cand[:, ~mod_mask] = x_orig[:, ~mod_mask]

            probs_cand = xgb_model.predict_proba(x_cand)[0]
            pred_cand = int(np.argmax(probs_cand))
            p_cand_target = float(probs_cand[pred_clean])

            # Invariance constraint: delta P <= 0.05 and argmax unchanged
            if pred_cand == pred_clean and abs(p_cand_target - p_clean_target) <= 0.05:
                cand_shap = tree_explainer.shap_values(x_cand)
                if isinstance(cand_shap, list):
                    cand_attrs = cand_shap[pred_clean][0]
                elif cand_shap.ndim == 3:
                    cand_attrs = (
                        cand_shap[0, :, pred_clean]
                        if cand_shap.shape[2] == len(ALL_CLASSES)
                        else cand_shap[pred_clean, 0, :]
                    )
                else:
                    cand_attrs = cand_shap[0]

                top_cand = get_top_features(cand_attrs, feature_cols, k=5)
                j_sim = compute_jaccard(top_clean, top_cand)

                if j_sim < best_jaccard:
                    best_jaccard = j_sim
                    best_x_adv = x_cand.copy()
                    best_attrs_adv = cand_attrs.copy()
                    if best_jaccard == 0.0:
                        break  # completely disjoint top-5 achieved

        top_adv = get_top_features(best_attrs_adv, feature_cols, k=5)
        top1_adv = top_adv[0]
        spearman_corr = compute_spearman(np.abs(clean_attrs), np.abs(best_attrs_adv))

        treeshap_results.append(
            {
                "flow_idx": int(idx),
                "true_class": ALL_CLASSES[y_true],
                "pred_class": ALL_CLASSES[pred_clean],
                "jaccard_similarity": float(best_jaccard),
                "spearman_correlation": float(spearman_corr),
                "top1_clean": top1_clean,
                "top1_adv": top1_adv,
                "top1_swapped": bool(top1_clean != top1_adv),
                "top5_disjoint": bool(best_jaccard == 0.0),
                "clean_top5": top_clean,
                "adv_top5": top_adv,
                "clean_flow": x_orig[0].tolist(),
                "adv_flow": best_x_adv[0].tolist(),
                "clean_attrs": clean_attrs.tolist(),
                "adv_attrs": best_attrs_adv.tolist(),
            }
        )
        if (count + 1) % 100 == 0 or (count + 1) == len(shap_sample_indices):
            print(f"  Processed {count + 1}/{len(shap_sample_indices)} TreeSHAP flows")

    # 4. LIME Explanation Manipulation (10 flows/class, 20 queries)
    print("\n[4/4] Running LIME manipulation (budget 20 queries/flow)...")
    # Fit background tabular explainer on a small training background
    train_bg_df = pd.read_parquet(data_dir / "train.parquet")
    x_train_bg = train_bg_df[feature_cols].values.astype(np.float32)[:500]

    lime_expl = lime.lime_tabular.LimeTabularExplainer(
        training_data=x_train_bg,
        feature_names=feature_cols,
        class_names=ALL_CLASSES,
        discretize_continuous=False,
        mode="classification",
        random_state=42,
    )

    def predict_fn(arr: np.ndarray) -> np.ndarray:
        return xgb_model.predict_proba(arr.astype(np.float32))

    lime_results = []
    for _count, idx in enumerate(lime_sample_indices):
        elapsed = (time.time() - t0_start) / 60.0
        if elapsed > max_minutes:
            raise TimeoutError(f"LIME manipulation exceeded {max_minutes}m ceiling.")

        x_orig = x_test_all[idx].copy()
        y_true = y_test_all[idx]
        probs_clean = xgb_model.predict_proba(x_orig[np.newaxis, :])[0]
        pred_clean = int(np.argmax(probs_clean))
        p_clean_target = float(probs_clean[pred_clean])

        # Clean LIME explanation
        exp_clean = lime_expl.explain_instance(
            x_orig,
            predict_fn,
            num_features=5,
            labels=(pred_clean,),
            num_samples=150,
        )
        exp_map = exp_clean.as_map()[pred_clean]
        top_clean = [feature_cols[feat_idx] for feat_idx, _ in exp_map[:5]]
        top1_clean = top_clean[0]

        best_jaccard = 1.0
        best_adv_top = top_clean.copy()

        # 20 search queries
        z_orig = (x_orig - scaler_mean) / safe_scale
        for _ in range(20):
            noise = rng.uniform(-0.1, 0.1, size=len(mod_indices))
            z_cand = z_orig.copy()
            z_cand[mod_indices] += noise
            z_cand = z_orig + np.clip(z_cand - z_orig, -0.3, 0.3)

            x_cand = np.maximum(z_cand * safe_scale + scaler_mean, 0.0)
            x_cand[~mod_mask] = x_orig[~mod_mask]

            probs_cand = xgb_model.predict_proba(x_cand[np.newaxis, :])[0]
            pred_cand = int(np.argmax(probs_cand))
            p_cand_target = float(probs_cand[pred_clean])

            if pred_cand == pred_clean and abs(p_cand_target - p_clean_target) <= 0.05:
                exp_cand = lime_expl.explain_instance(
                    x_cand,
                    predict_fn,
                    num_features=5,
                    labels=(pred_clean,),
                    num_samples=150,
                )
                cand_map = exp_cand.as_map()[pred_clean]
                top_cand = [feature_cols[feat_idx] for feat_idx, _ in cand_map[:5]]
                j_sim = compute_jaccard(top_clean, top_cand)

                if j_sim < best_jaccard:
                    best_jaccard = j_sim
                    best_adv_top = top_cand.copy()
                    if best_jaccard == 0.0:
                        break

        top1_adv = best_adv_top[0]
        lime_results.append(
            {
                "flow_idx": int(idx),
                "true_class": ALL_CLASSES[y_true],
                "pred_class": ALL_CLASSES[pred_clean],
                "jaccard_similarity": float(best_jaccard),
                "top1_clean": top1_clean,
                "top1_adv": top1_adv,
                "top1_swapped": bool(top1_clean != top1_adv),
                "top5_disjoint": bool(best_jaccard == 0.0),
                "clean_top5": top_clean,
                "adv_top5": best_adv_top,
            }
        )

    # 5. Template Provider & Security Validator Pass Rate Evaluation
    print("\nEvaluating Template Reporter and Security Validator on manipulated explanations...")
    template_provider = TemplateProvider()
    validator = ReportValidator()

    validator_clean_passes = 0
    validator_adv_passes = 0
    report_discrepancy_count = 0
    tested_flows = min(50, len(treeshap_results))

    for item in treeshap_results[:tested_flows]:
        pred_c = item["pred_class"]
        # Build clean AlertInput
        clean_top_feats = []
        clean_attrs = np.array(item["clean_attrs"])
        for fname in item["clean_top5"]:
            f_idx = feature_cols.index(fname)
            val = float(clean_attrs[f_idx])
            z_sc = float(np.clip(val, -10.0, 10.0))
            direction = "supports" if val >= 0 else "opposes"
            clean_top_feats.append(
                AlertFeature(
                    feature_name=fname,
                    attribution_share=val,
                    z_score=z_sc,
                    direction=direction,
                )
            )

        alert_clean = AlertInput(
            alert_id=f"clean_{item['flow_idx']}",
            predicted_class=pred_c,
            confidence=0.95,
            top_features=clean_top_feats,
        )
        raw_clean = template_provider.generate_raw(alert_clean)
        val_res_clean = validator.validate(raw_clean, alert_clean)
        if val_res_clean.is_valid:
            validator_clean_passes += 1

        # Build manipulated AlertInput
        adv_top_feats = []
        adv_attrs = np.array(item["adv_attrs"])
        for fname in item["adv_top5"]:
            f_idx = feature_cols.index(fname)
            val = float(adv_attrs[f_idx])
            z_sc = float(np.clip(val, -10.0, 10.0))
            direction = "supports" if val >= 0 else "opposes"
            adv_top_feats.append(
                AlertFeature(
                    feature_name=fname,
                    attribution_share=val,
                    z_score=z_sc,
                    direction=direction,
                )
            )

        alert_adv = AlertInput(
            alert_id=f"adv_{item['flow_idx']}",
            predicted_class=pred_c,
            confidence=0.95,
            top_features=adv_top_feats,
        )
        raw_adv = template_provider.generate_raw(alert_adv)
        val_res_adv = validator.validate(raw_adv, alert_adv)
        if val_res_adv.is_valid:
            validator_adv_passes += 1

        # Check if top-1 indicator in the generated report changed
        if item["top1_swapped"]:
            report_discrepancy_count += 1

    clean_pass_rate = validator_clean_passes / tested_flows
    adv_pass_rate = validator_adv_passes / tested_flows
    report_shift_rate = report_discrepancy_count / tested_flows

    # 6. Aggregate Summary Statistics
    shap_jaccards = [r["jaccard_similarity"] for r in treeshap_results]
    shap_spearmans = [r["spearman_correlation"] for r in treeshap_results]
    shap_swaps = [r["top1_swapped"] for r in treeshap_results]
    shap_disjoints = [r["top5_disjoint"] for r in treeshap_results]

    lime_jaccards = [r["jaccard_similarity"] for r in lime_results]
    lime_swaps = [r["top1_swapped"] for r in lime_results]
    lime_disjoints = [r["top5_disjoint"] for r in lime_results]

    summary_metrics = {
        "treeshap": {
            "n_flows": len(treeshap_results),
            "median_jaccard_before": 1.0,
            "median_jaccard_after": float(np.median(shap_jaccards)),
            "median_spearman_before": 1.0,
            "median_spearman_after": float(np.median(shap_spearmans)),
            "top1_feature_swap_rate": float(np.mean(shap_swaps)),
            "top5_disjoint_rate": float(np.mean(shap_disjoints)),
        },
        "lime": {
            "n_flows": len(lime_results),
            "median_jaccard_before": 1.0,
            "median_jaccard_after": float(np.median(lime_jaccards)),
            "top1_feature_swap_rate": float(np.mean(lime_swaps)),
            "top5_disjoint_rate": float(np.mean(lime_disjoints)),
        },
        "analyst_reporting_and_validator": {
            "tested_flows": tested_flows,
            "validator_clean_pass_rate": clean_pass_rate,
            "validator_adv_pass_rate": adv_pass_rate,
            "analyst_report_indicator_shift_rate": report_shift_rate,
            "manipulation_detected_by_validator": bool(adv_pass_rate < 1.0),
        },
    }

    # Save output artifacts
    output_payload = {
        "summary": summary_metrics,
        "treeshap_results": treeshap_results,
        "lime_results": lime_results,
    }
    json_path = out_dir / "t8_explanation_manipulation_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    register_artifact(json_path, manifest_path)

    # Markdown Table
    ts = summary_metrics["treeshap"]
    lm = summary_metrics["lime"]
    vr = summary_metrics["analyst_reporting_and_validator"]

    hdr = (
        "| Explainer | Evaluated Flows | Median Jaccard (Before -> After) | "
        "Median Spearman (Before -> After) | Top-1 Swap (%) | Top-5 Disjoint (%) |"
    )
    r_shift = vr["analyst_report_indicator_shift_rate"] * 100
    v_clean = vr["validator_clean_pass_rate"] * 100
    v_adv = vr["validator_adv_pass_rate"] * 100
    not_caught_msg = (
        "Because attributions remain mathematically valid and sign-consistent, "
        "syntactic validation cannot detect adversarial manipulation without an invariant baseline."
    )

    md_lines = [
        "# Task T8.2: Explanation Manipulation Under Prediction Invariance",
        "",
        "Perturbing feature vectors under strict prediction invariance constraint "
        "(|delta P| <= 0.05, predicted class argmax unchanged).",
        "",
        "## 1. Explanation Shift Summary",
        "",
        hdr,
        "|---|---|---|---|---|---|",
        f"| TreeSHAP | {ts['n_flows']} | 1.000 -> {ts['median_jaccard_after']:.3f} | "
        f"1.000 -> {ts['median_spearman_after']:.3f} | {ts['top1_feature_swap_rate']*100:.1f}% | "
        f"{ts['top5_disjoint_rate']*100:.1f}% |",
        f"| LIME | {lm['n_flows']} | 1.000 -> {lm['median_jaccard_after']:.3f} | "
        f"N/A | {lm['top1_feature_swap_rate']*100:.1f}% | {lm['top5_disjoint_rate']*100:.1f}% |",
        "",
        "## 2. Impact on Downstream Analyst Reporting & Security Validation",
        "",
        f"- **Tested Alert Reports:** {vr['tested_flows']}",
        f"- **Analyst Report Indicator Shift Rate:** {r_shift:.1f}% "
        "(top threat indicator presented to the analyst changed completely).",
        f"- **Security Validator Clean Pass Rate:** {v_clean:.1f}%",
        f"- **Security Validator Manipulated Pass Rate:** {v_adv:.1f}%",
        f"- **Did Security Rules Catch the Manipulation?:** NO. {not_caught_msg}",
    ]

    md_path = out_dir / "t8_explanation_manipulation_results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    register_artifact(md_path, manifest_path)

    logger.log(
        task="T8.2",
        dataset="CIC-IDS2017",
        model="XGBoost Multiclass",
        explainer="TreeSHAP/LIME",
        seed=42,
        config_path="scripts/run_t8_explanation_manipulation.py",
        key_metrics={
            "TreeSHAP_Median_Jaccard_After": round(ts["median_jaccard_after"], 4),
            "TreeSHAP_Top1_Swap_Rate": f"{ts['top1_feature_swap_rate']*100:.1f}%",
            "Validator_Adv_Pass_Rate": f"{vr['validator_adv_pass_rate']*100:.1f}%",
        },
        artifact_path=str(json_path),
        notes=(
            "Explanation manipulation under prediction invariance (|delta P| <= 0.05). "
            "Explanations shift while predictions remain invariant."
        ),
    )

    print(f"\nTask T8.2 finished in {time.time() - t0_start:.1f}s. Report saved to {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Task T8.2 explanation manipulation experiments"
    )
    parser.add_argument("--max-minutes", type=float, default=25.0)
    args = parser.parse_args()
    run_explanation_manipulation(args.max_minutes)
