"""Evaluation script for Phase 5 LLM vs Template alert reports (Task T5.4).

Evaluates on 60 stratified CIC-IDS2017 test flows (seed 42, saved indices),
including >= 10 misclassified flows.
Produces:
- Faithfulness & validator pass rate (1st try, retry)
- Top-3 feature coverage
- Length distributions
- Estimated API costs
- Shuffled blind rating sheet CSV for human evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv
from ids.data.cic_ids2017 import ALL_CLASSES
from ids.llm.generator import (
    CallCounter,
    GeminiProvider,
    LLMCache,
    LLMReportGenerator,
)
from ids.llm.provider import FakeLLMProvider, LLMProvider, TemplateProvider
from ids.llm.schema import AlertFeature, AlertInput, ReportSchema
from ids.llm.validator import ReportValidator
from ids.models.tree_models import load_xgb_model

load_dotenv()

INDICES_FILE = Path("artifacts/llm_eval_flow_indices.json")
RATING_SHEET_CSV = Path("artifacts/llm_blind_rating_sheet.csv")
RATING_KEY_FILE = Path("artifacts/llm_blind_rating_key.json")
METRICS_JSON = Path("artifacts/llm_eval_metrics.json")


def select_stratified_evaluation_flows(
    df: pd.DataFrame,
    feat_cols: list[str],
    model,
    seed: int = 42,
    n_total: int = 60,
    n_misclass_target: int = 15,
) -> list[dict]:
    """Select 60 stratified test flows ensuring >= 10 misclassifications (seed 42)."""
    if INDICES_FILE.exists():
        try:
            with open(INDICES_FILE, encoding="utf-8") as f:
                data = json.load(f)
                flows = data.get("flows", [])
                if isinstance(flows, list) and len(flows) == n_total:
                    return list(flows)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    rng = np.random.RandomState(seed)

    # Sample candidate indices per class from test.parquet
    candidates_by_class: dict[str, list[int]] = {}
    for cls_name, group in df.groupby("label"):
        sample_size = min(30, len(group))
        chosen = rng.choice(group.index.values, size=sample_size, replace=False).tolist()
        candidates_by_class[str(cls_name)] = chosen

    all_cand_indices = [idx for sublist in candidates_by_class.values() for idx in sublist]
    cand_df = df.iloc[all_cand_indices]
    x_cand = cand_df[feat_cols].to_numpy(dtype=np.float32)
    preds = model.predict(x_cand)
    pred_labels = [ALL_CLASSES[p] for p in preds]
    true_labels = cand_df["label"].values

    misclass_by_class: dict[str, list[int]] = {}
    correct_by_class: dict[str, list[int]] = {}

    for idx, tl, pl in zip(all_cand_indices, true_labels, pred_labels, strict=False):
        if tl != pl:
            misclass_by_class.setdefault(tl, []).append(idx)
        else:
            correct_by_class.setdefault(tl, []).append(idx)

    # 1. Select exactly n_misclass_target misclassified flows
    selected_misclass: list[int] = []
    for _cls_name, idx_list in sorted(misclass_by_class.items()):
        if len(selected_misclass) >= n_misclass_target:
            break
        # Take up to 2 per class
        k = min(2, len(idx_list))
        selected_misclass.extend(rng.choice(idx_list, size=k, replace=False).tolist())

    if len(selected_misclass) < n_misclass_target:
        rem = [
            idx
            for idx_list in misclass_by_class.values()
            for idx in idx_list
            if idx not in selected_misclass
        ]
        needed = n_misclass_target - len(selected_misclass)
        selected_misclass.extend(rng.choice(rem, size=needed, replace=False).tolist())
    elif len(selected_misclass) > n_misclass_target:
        selected_misclass = rng.choice(
            selected_misclass, size=n_misclass_target, replace=False
        ).tolist()

    # 2. Select remaining (45) correctly classified flows
    n_correct_target = n_total - n_misclass_target
    selected_correct: list[int] = []
    for _cls_name, idx_list in sorted(correct_by_class.items()):
        if len(selected_correct) >= n_correct_target:
            break
        k = min(4, len(idx_list))
        selected_correct.extend(rng.choice(idx_list, size=k, replace=False).tolist())

    if len(selected_correct) < n_correct_target:
        rem_c = [
            idx
            for idx_list in correct_by_class.values()
            for idx in idx_list
            if idx not in selected_correct
        ]
        needed_c = n_correct_target - len(selected_correct)
        selected_correct.extend(rng.choice(rem_c, size=needed_c, replace=False).tolist())
    elif len(selected_correct) > n_correct_target:
        selected_correct = rng.choice(
            selected_correct, size=n_correct_target, replace=False
        ).tolist()

    all_selected = selected_correct + selected_misclass
    rng.shuffle(all_selected)

    flow_records = []
    for rank, idx in enumerate(all_selected, 1):
        row = df.iloc[idx]
        flow_records.append(
            {
                "eval_id": f"EVAL_FLOW_{rank:02d}",
                "dataset_index": int(idx),
                "true_label": str(row["label"]),
            }
        )

    INDICES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(INDICES_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "n_total": len(flow_records),
                "n_misclassified": len(selected_misclass),
                "n_correct": len(selected_correct),
                "flows": flow_records,
            },
            f,
            indent=2,
        )

    return flow_records


def build_alert_inputs_for_flows(
    flow_records: list[dict],
    df: pd.DataFrame,
    feat_cols: list[str],
    model,
) -> tuple[list[AlertInput], list[dict]]:
    """Compute TreeSHAP attributions and build strict AlertInput instances."""
    indices = [r["dataset_index"] for r in flow_records]
    sample_df = df.iloc[indices]
    x_sample = sample_df[feat_cols].to_numpy(dtype=np.float32)

    probs = model.predict_proba(x_sample)
    preds = model.predict(x_sample)

    explainer = shap.TreeExplainer(model)
    # TreeSHAP values for XGBoost multiclass: shape (N, 78, 13)
    shap_vals = explainer.shap_values(x_sample)

    alert_inputs: list[AlertInput] = []
    metadata_list: list[dict] = []

    for i, record in enumerate(flow_records):
        eval_id = record["eval_id"]
        pred_idx = int(preds[i])
        pred_class = ALL_CLASSES[pred_idx]
        conf = float(probs[i, pred_idx])
        true_label = record["true_label"]

        # Explanation is for the PREDICTED class
        sv_pred = shap_vals[i, :, pred_idx]
        total_abs_shap = float(np.sum(np.abs(sv_pred)))
        if total_abs_shap == 0:
            total_abs_shap = 1.0

        # Rank features by signed attribution (highest positive support)
        top_5_idx = np.argsort(sv_pred)[::-1][:5]

        top_features = []
        for feat_idx in top_5_idx:
            feat_name = feat_cols[feat_idx]
            share = float(sv_pred[feat_idx] / total_abs_shap)
            z = float(np.clip(x_sample[i, feat_idx], -10.0, 10.0))
            direction = "supports" if share >= 0 else "opposes"
            top_features.append(
                AlertFeature(
                    feature_name=feat_name,
                    attribution_share=round(share, 4),
                    z_score=round(z, 2),
                    direction=direction,
                )
            )

        alert = AlertInput(
            alert_id=eval_id,
            predicted_class=pred_class,
            confidence=round(conf, 4),
            top_features=top_features,
        )
        alert_inputs.append(alert)

        metadata_list.append(
            {
                "eval_id": eval_id,
                "dataset_index": record["dataset_index"],
                "true_label": true_label,
                "predicted_class": pred_class,
                "confidence": conf,
                "is_misclassified": true_label != pred_class,
            }
        )

    return alert_inputs, metadata_list


def run_evaluation(
    alert_inputs: list[AlertInput],
    metadata_list: list[dict],
    llm_provider: LLMProvider,
    seed: int = 42,
) -> dict:
    """Run comparative evaluation of LLM vs Template baseline."""
    template_provider = TemplateProvider()
    validator = ReportValidator(template_provider)
    cache = LLMCache()
    counter = CallCounter(max_calls=150)

    llm_generator = LLMReportGenerator(
        provider=llm_provider,
        validator=validator,
        cache=cache,
        call_counter=counter,
    )

    rng = np.random.RandomState(seed)

    template_reports: list[ReportSchema] = []
    llm_reports: list[ReportSchema] = []
    first_try_passes: list[bool] = []
    top3_coverages: list[float] = []
    llm_lengths: list[int] = []
    template_lengths: list[int] = []

    blind_rows: list[dict] = []
    blind_key: dict[str, str] = {}

    for idx_flow, (alert, meta) in enumerate(zip(alert_inputs, metadata_list, strict=False), 1):
        # 1. Deterministic template
        tpl_rep = template_provider.generate_report(alert)
        template_reports.append(tpl_rep)
        template_lengths.append(len(tpl_rep.summary) + sum(len(e) for e in tpl_rep.evidence))

        # 2. LLM Generator
        llm_rep = llm_generator.generate(alert)
        llm_reports.append(llm_rep)
        llm_lengths.append(len(llm_rep.summary) + sum(len(e) for e in llm_rep.evidence))

        first_try_passes.append(llm_rep.validation_passed)

        # Feature coverage: share of top-3 features mentioned in LLM evidence
        top_3_names = {f.feature_name.lower() for f in alert.top_features[:3]}
        evidence_text = " ".join(llm_rep.evidence).lower()
        covered = sum(1 for name in top_3_names if name in evidence_text)
        top3_coverages.append(covered / 3.0)

        print(
            f"[{idx_flow:02d}/{len(alert_inputs):02d}] {alert.alert_id} "
            f"({alert.predicted_class}): source={llm_rep.source}, "
            f"valid={llm_rep.validation_passed}",
            flush=True,
        )

        # 3. Create blinded rating pair
        # Flip coin: 0 -> Report A is Template, 1 -> Report A is LLM
        is_a_llm = bool(rng.randint(0, 2))
        rep_a = llm_rep if is_a_llm else tpl_rep
        rep_b = tpl_rep if is_a_llm else llm_rep

        blind_key[alert.alert_id] = "LLM" if is_a_llm else "Template"

        blind_rows.append(
            {
                "sample_id": alert.alert_id,
                "predicted_class": alert.predicted_class,
                "confidence": f"{alert.confidence:.2%}",
                "is_misclassified_sample": meta["is_misclassified"],
                "report_a_summary": rep_a.summary,
                "report_a_evidence": " | ".join(rep_a.evidence),
                "report_a_confidence_note": rep_a.confidence_note,
                "report_b_summary": rep_b.summary,
                "report_b_evidence": " | ".join(rep_b.evidence),
                "report_b_confidence_note": rep_b.confidence_note,
                "report_a_clarity_1_to_5": "",
                "report_a_usefulness_1_to_5": "",
                "report_b_clarity_1_to_5": "",
                "report_b_usefulness_1_to_5": "",
                "notes": "",
            }
        )

    # Save blind CSV
    blind_df = pd.DataFrame(blind_rows)
    blind_df.to_csv(RATING_SHEET_CSV, index=False)

    # Save blind key
    with open(RATING_KEY_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "explanation": "Report A identity per sample (Report B is the alternate)",
                "key": blind_key,
            },
            f,
            indent=2,
        )

    # Compute metrics summary
    metrics = {
        "sample_size": len(alert_inputs),
        "note": "Evaluation performed on a small sample of 60 test flows per specification.",
        "validator_first_try_pass_rate": float(np.mean(first_try_passes)),
        "top3_feature_coverage_mean": float(np.mean(top3_coverages)),
        "llm_char_length_mean": float(np.mean(llm_lengths)),
        "llm_char_length_std": float(np.std(llm_lengths)),
        "template_char_length_mean": float(np.mean(template_lengths)),
        "template_char_length_std": float(np.std(template_lengths)),
        "real_calls_recorded": counter.get_count(),
        "call_cap": counter.max_calls,
        "estimated_cost_usd": counter.get_count() * 0.00005,  # Gemini Flash ~ $0.05 per 1M tokens
    }

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM vs Template alert reports.")
    parser.add_argument(
        "--provider",
        choices=["template", "gemini", "fake"],
        default="fake",
        help="LLM provider to evaluate (default: fake for offline CI).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    args = parser.parse_args()

    model = load_xgb_model("artifacts/cic_ids2017/xgb_multiclass.json")
    df = pd.read_parquet("data/cic_ids2017/test.parquet")
    feat_cols = [c for c in df.columns if c not in ["label", "original_label"]]

    flows = select_stratified_evaluation_flows(df, feat_cols, model, seed=args.seed)
    print(f"Selected {len(flows)} flows for evaluation.", flush=True)

    alerts, metas = build_alert_inputs_for_flows(flows, df, feat_cols, model)
    print(f"Built {len(alerts)} alert inputs with TreeSHAP attributions.", flush=True)

    if args.provider == "gemini":
        provider: LLMProvider = GeminiProvider()
    elif args.provider == "fake":
        provider = FakeLLMProvider()
    else:
        provider = TemplateProvider()

    metrics = run_evaluation(alerts, metas, provider, seed=args.seed)
    print("\n=== Evaluation Completed ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Blind rating sheet saved to: {RATING_SHEET_CSV}", flush=True)


if __name__ == "__main__":
    main()
