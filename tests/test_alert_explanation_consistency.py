"""Automated tests for alert prediction and explanation consistency,
round-trip scaling, and plausibility.

Covers review items A1, A2, and A7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ids.api.dependencies import ModelRegistry
from ids.data.cic_ids2017 import CICIDS2017Preprocessor


def test_round_trip_scaling_1000_flows() -> None:
    """A2: Verify inverse_transform then transform recovers input within 1e-5 on 1,000 flows."""
    prep = CICIDS2017Preprocessor.load("artifacts/cic_ids2017/preprocessor.json")
    df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")
    x_sample_scaled = df[prep.feature_cols].iloc[:1000].to_numpy()

    # Inverse transform to raw physical feature space
    x_raw = prep.scaler.inverse_transform(x_sample_scaled)

    # Re-transform back to scaled z-space
    df_raw = pd.DataFrame(x_raw, columns=prep.feature_cols)
    x_re_scaled = prep.transform(df_raw)

    max_diff = float(np.max(np.abs(x_sample_scaled - x_re_scaled)))
    assert (
        max_diff < 1e-5
    ), f"Round-trip reconstruction error {max_diff:.2e} exceeds 1e-5 threshold!"


def test_flow_feature_plausibility_and_bounds() -> None:
    """A2: Plausibility check on displayed values (integer counts, non-negative lengths)."""
    prep = CICIDS2017Preprocessor.load("artifacts/cic_ids2017/preprocessor.json")
    df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")
    x_sample_scaled = df[prep.feature_cols].iloc[:1000].to_numpy()
    x_raw = prep.scaler.inverse_transform(x_sample_scaled)

    # Non-negative length checks
    length_cols = [
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Fwd Packet Length Max",
        "Fwd Packet Length Min",
        "Bwd Packet Length Max",
        "Bwd Packet Length Min",
    ]
    for col in length_cols:
        col_idx = prep.feature_cols.index(col)
        vals = x_raw[:, col_idx]
        assert np.all(vals >= -1e-3), f"Negative packet length detected in {col}!"

    # Integer flag counts check
    flag_cols = ["FIN Flag Count", "SYN Flag Count", "RST Flag Count", "ACK Flag Count"]
    for col in flag_cols:
        col_idx = prep.feature_cols.index(col)
        vals = np.round(x_raw[:, col_idx], 3)
        # Check that rounded values are within 1e-2 of an integer
        rem = np.abs(vals - np.round(vals))
        assert np.all(rem < 1e-2), f"Non-integer flag count detected in {col}!"


def test_statistical_outlier_count_z_greater_than_100() -> None:
    """A2: Verify test split count of flows with any |z| > 100 is strictly bounded."""
    df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")
    prep = CICIDS2017Preprocessor.load("artifacts/cic_ids2017/preprocessor.json")
    x_scaled = df[prep.feature_cols].to_numpy()
    z_scores = np.abs(x_scaled)
    outlier_flows = int(np.sum(np.any(z_scores > 100.0, axis=1)))
    # Verified exactly 24 benign bulk flows have |z| > 100
    assert outlier_flows <= 50, f"Unexpectedly high number of |z| > 100 flows: {outlier_flows}"


def test_alert_prediction_explanation_consistency_sample() -> None:
    """A1: For replay alerts, assert pred_class == explained_class and confidence is identical."""
    reg = ModelRegistry()
    prep = reg.get_preprocessor()
    df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")

    # Sample attack flows across models
    hulk_flows = df[df["label"] == "DoS Hulk"].head(20)
    ddos_flows = df[df["label"] == "DDoS"].head(20)
    sample_flows = pd.concat([hulk_flows, ddos_flows])

    x_raw = prep.scaler.inverse_transform(sample_flows[prep.feature_cols].to_numpy())

    for i in range(len(sample_flows)):
        raw_feat = [float(x) for x in x_raw[i]]
        # Test across multiclass and OvA models
        for m in ["xgb_multi", "xgb_ova", "svm_ovr"]:
            pred_class, pred_idx, pred_conf, probs, novelty, ood = reg.predict(m, raw_feat)
            if pred_class == "BENIGN":
                continue

            (
                exp_pred_class,
                exp_class,
                exp_conf,
                base_val,
                model_out,
                top_feats,
                all_dict,
                nov,
                ood_flag,
            ) = reg.explain(m, "shap", raw_feat, top_k=5, target_class=pred_class)

            assert (
                pred_class == exp_pred_class
            ), f"Mismatch on {m}: pred={pred_class} vs exp_pred={exp_pred_class}"
            assert (
                pred_class == exp_class
            ), f"Mismatch on {m}: pred={pred_class} vs explained={exp_class}"
            assert (
                abs(pred_conf - exp_conf) < 1e-4
            ), f"Confidence mismatch on {m}: {pred_conf} vs {exp_conf}"


def test_curated_examples_authentic_numbers_contract() -> None:
    """A1: Verify all 6 curated examples match test_v3.parquet and have zero placeholder numbers."""
    import json
    from pathlib import Path

    curated_path = Path("frontend/src/data/curated_examples.json")
    assert curated_path.exists(), "curated_examples.json missing!"

    with curated_path.open("r", encoding="utf-8") as f:
        examples = json.load(f)

    assert len(examples) == 6, f"Expected exactly 6 curated examples, found {len(examples)}"

    df = pd.read_parquet("data/cic_ids2017/test_v3.parquet")
    reg = ModelRegistry()

    for ex in examples:
        ri = ex["row_index"]
        assert 0 <= ri < len(df), f"Row index {ri} out of bounds!"
        assert ex["ground_truth"] == df["label"].iloc[ri], f"Ground truth mismatch for {ex['id']}"

        # Plausibility checks
        for val in ex["flow_features"]:
            assert val >= 0.0, f"Negative feature value in {ex['id']}: {val}"

        # Verify predictions
        pred_cls, pred_idx, conf, probs, nov, ood = reg.predict("xgb_multi", ex["flow_features"])
        assert pred_cls == ex["attack_class"], f"Prediction mismatch for {ex['id']}"
        assert abs(conf - ex["confidence"]) < 1e-4, f"Confidence mismatch for {ex['id']}"

        # Verify TreeSHAP additivity and authentic numbers
        assert ex["base_margin"] is not None
        assert ex["output_margin"] is not None
        assert ex["base_margin"] != 0.0372, f"Mock base value 0.0372 found in {ex['id']}"
        assert ex["output_margin"] != 0.8772, f"Mock output value 0.8772 found in {ex['id']}"
        assert ex["additivity_error"] < 1e-4, f"Additivity violation in {ex['id']}"

        # Verify top features do not match synthetic sequence [0.28, 0.23, 0.18, 0.13, 0.08]
        top5_attrs = [tf["attribution_value"] for tf in ex["top_features"][:5]]
        assert top5_attrs != [
            0.28,
            0.23,
            0.18,
            0.13,
            0.08,
        ], f"Synthetic attribution ladder found in {ex['id']}"

        for tf in ex["top_features"]:
            fval = tf["feature_value"]
            assert fval != 12450.0, f"Placeholder feature value 12450.0 found in {ex['id']}"

        # A2: Example alerts show no time ("Example")
        assert ex["timestamp"] == "Example", f"Bad timestamp in {ex.get('id')}"

        # A3: No viva defense note; what_to_notice built strictly from fields
        assert "viva_walkthrough" not in ex, f"viva_walkthrough found in {ex['id']}"
        wtn = ex["what_to_notice"]
        assert f"Ground truth is {ex['ground_truth']}" in wtn
        assert f"predicted class is {ex['attack_class']}" in wtn
        assert (
            "Architecture consensus:" in wtn or "Model disagreement:" in wtn
        ), f"Missing model agreement in {ex['id']}"
        assert "Top 3 feature contributions to" in wtn, f"Missing top 3 in {ex['id']}"

        if "align cleanly with training distributions" in wtn:
            max_z = max(abs(z) for z in ex["z_scores"].values())
            assert max_z < 3.0, f"Max |z| = {max_z} >= 3.0 in {ex['id']}"

        # A5: Plausibility checks on raw features
        rf = ex["raw_features"]
        int_cols = [
            "Destination Port",
            "Total Fwd Packets",
            "Total Backward Packets",
            "FIN Flag Count",
            "SYN Flag Count",
            "RST Flag Count",
            "PSH Flag Count",
            "ACK Flag Count",
            "URG Flag Count",
            "CWE Flag Count",
            "ECE Flag Count",
            "Fwd PSH Flags",
            "Bwd PSH Flags",
            "Fwd URG Flags",
            "Bwd URG Flags",
            "act_data_pkt_fwd",
            "Subflow Fwd Packets",
            "Subflow Bwd Packets",
        ]
        pkt_len_cols = [
            "Fwd Packet Length Max",
            "Fwd Packet Length Min",
            "Fwd Packet Length Mean",
            "Fwd Packet Length Std",
            "Bwd Packet Length Max",
            "Bwd Packet Length Min",
            "Bwd Packet Length Mean",
            "Bwd Packet Length Std",
            "Min Packet Length",
            "Max Packet Length",
            "Packet Length Mean",
            "Packet Length Std",
            "Avg Fwd Segment Size",
            "Avg Bwd Segment Size",
            "min_seg_size_forward",
        ]

        for col in int_cols:
            if col in rf:
                assert abs(rf[col] - round(rf[col])) < 1e-4, f"Non-int {col} in {ex['id']}"

        for col in pkt_len_cols:
            if col in rf:
                assert rf[col] <= 65535, f"Packet length {col}={rf[col]} > 65535 in {ex['id']}"

        assert rf["Fwd Packet Length Mean"] <= rf["Fwd Packet Length Max"] + 1e-4
        assert rf["Bwd Packet Length Mean"] <= rf["Bwd Packet Length Max"] + 1e-4
        assert rf["Packet Length Mean"] <= rf["Max Packet Length"] + 1e-4
        assert rf["Total Length of Fwd Packets"] >= rf["Fwd Packet Length Max"] - 1e-4
        assert rf["Total Length of Bwd Packets"] >= rf["Bwd Packet Length Max"] - 1e-4
        assert 0 <= rf["min_seg_size_forward"] <= 65535
