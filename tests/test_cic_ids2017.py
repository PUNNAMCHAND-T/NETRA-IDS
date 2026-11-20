"""Unit tests for CIC-IDS2017 data loader, preprocessor, and splitting (Tasks T2.1 & T2.2).

Verifies:
- Label standardization and Web Attack consolidation (Rule B1).
- Leakage-safe chronological splitting (70/15/15) strictly by Timestamp.
- Train-only BENIGN subsampling (Rule B2).
- Zero data leakage: scaler and imputation parameters fit strictly on train split (Rule H11).
- Safe JSON serialization and SHA-256 manifest verification (Rule H16).
- Identifier column exclusion (Rule H11).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ids.data.cic_ids2017 import (
    IDENTIFIER_COLUMNS,
    MACRO_ATTACK_CLASSES,
    CICIDS2017Preprocessor,
    perform_chronological_split,
    standardize_label,
    subsample_train_benign,
)


def test_standardize_label() -> None:
    """Verify label standardization, en-dash handling, and Web Attack consolidation."""
    assert standardize_label("BENIGN") == "BENIGN"
    assert standardize_label(" DoS Hulk ") == "DoS Hulk"
    assert standardize_label("Web Attack \x96 Brute Force") == "Web Attack"
    assert standardize_label("Web Attack – XSS") == "Web Attack"
    assert standardize_label("Web Attack - Sql Injection") == "Web Attack"
    assert standardize_label("Heartbleed") == "Heartbleed"
    assert standardize_label("Infiltration") == "Infiltration"

    # Verify macro classes
    assert "Web Attack" in MACRO_ATTACK_CLASSES
    assert "Heartbleed" not in MACRO_ATTACK_CLASSES
    assert "Infiltration" not in MACRO_ATTACK_CLASSES
    assert len(MACRO_ATTACK_CLASSES) == 10


def test_identifier_columns_specified() -> None:
    """Verify that all network flow identifiers and duplicate columns are tracked."""
    expected_dropped = {
        "Flow ID",
        "Source IP",
        "Source Port",
        "Destination IP",
        "Timestamp",
        "External IP",
        "Fwd Header Length.1",
    }
    for col in expected_dropped:
        assert col in IDENTIFIER_COLUMNS, f"Identifier {col} missing from IDENTIFIER_COLUMNS"


def test_chronological_split_no_leakage() -> None:
    """Verify per-class chronological split ensures no future timestamps leak into train."""
    timestamps = pd.date_range("2017-07-03 08:00:00", periods=100, freq="min")
    rng = np.random.RandomState(42)
    # Permute order to test sorting
    perm = rng.permutation(100)

    df = pd.DataFrame(
        {
            "Timestamp": timestamps[perm],
            "feature_1": rng.randn(100).astype(np.float32),
            "label": ["BENIGN"] * 50 + ["DoS Hulk"] * 50,
        }
    )

    train_df, val_df, test_df = perform_chronological_split(
        df, timestamp_col="Timestamp", label_col="label", train_pct=0.70, val_pct=0.15
    )

    # 50 per class -> 35 train (70%), 7 val (15%), 8 test (15%) -> Total: 70, 14, 16
    assert len(train_df) == 70
    assert len(val_df) == 14
    assert len(test_df) == 16

    # Verify chronological order strictly maintained within each class
    for cls_name in ["BENIGN", "DoS Hulk"]:
        tr_times = train_df[train_df["label"] == cls_name]["Timestamp"]
        va_times = val_df[val_df["label"] == cls_name]["Timestamp"]
        te_times = test_df[test_df["label"] == cls_name]["Timestamp"]

        assert (
            tr_times.max() <= va_times.min()
        ), f"Train max timestamp {tr_times.max()} exceeds val min {va_times.min()}"
        assert (
            va_times.max() <= te_times.min()
        ), f"Val max timestamp {va_times.max()} exceeds test min {te_times.min()}"


def test_subsample_train_benign() -> None:
    """Verify that majority BENIGN flows are capped strictly in the train split."""
    train_df = pd.DataFrame(
        {
            "feature_1": range(100),
            "label": ["BENIGN"] * 80 + ["PortScan"] * 20,
        }
    )

    sub_df = subsample_train_benign(train_df, max_benign=30, seed=42)
    counts = sub_df["label"].value_counts().to_dict()

    assert counts["BENIGN"] == 30
    assert counts["PortScan"] == 20
    assert len(sub_df) == 50


def test_preprocessor_fit_transform_no_leakage() -> None:
    """Verify scaler and imputation medians are computed strictly on training data."""
    train_df = pd.DataFrame(
        {
            "feat_a": [1.0, 2.0, 3.0, np.nan, 5.0],
            "feat_b": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    test_df = pd.DataFrame(
        {
            "feat_a": [np.nan, 100.0],
            "feat_b": [200.0, 300.0],
        }
    )

    prep = CICIDS2017Preprocessor()
    prep.fit(train_df, feature_cols=["feat_a", "feat_b"])

    # Training median for feat_a is 2.5 (from 1, 2, 3, 5)
    assert prep.feature_medians["feat_a"] == pytest.approx(2.5)
    assert prep.feature_medians["feat_b"] == pytest.approx(30.0)

    # Transform test set using train parameters
    test_scaled = prep.transform(test_df)
    assert test_scaled.shape == (2, 2)
    assert test_scaled.dtype == np.float32

    # Unscaled first row feat_a in test should have been imputed with train median 2.5
    train_mean_a = prep.scaler.mean_[0]
    train_scale_a = prep.scaler.scale_[0]
    expected_imputed_scaled = (2.5 - train_mean_a) / train_scale_a
    assert test_scaled[0, 0] == pytest.approx(expected_imputed_scaled, rel=1e-5)


def test_preprocessor_save_load_manifest(tmp_path: Path) -> None:
    """Verify preprocessor saves safely as JSON and checks SHA-256 against manifest."""
    train_df = pd.DataFrame(
        {
            "feat_1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "feat_2": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    prep = CICIDS2017Preprocessor()
    prep.fit(train_df, feature_cols=["feat_1", "feat_2"])

    prep_file = tmp_path / "preprocessor.json"
    manifest_file = tmp_path / "manifest.json"

    sha = prep.save(prep_file, manifest_path=manifest_file)
    assert prep_file.exists()
    assert manifest_file.exists()

    with manifest_file.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest[prep_file.name] == sha

    # Test loading with manifest verification
    loaded_prep = CICIDS2017Preprocessor.load(prep_file, manifest_path=manifest_file)
    assert loaded_prep.feature_cols == ["feat_1", "feat_2"]
    np.testing.assert_allclose(loaded_prep.scaler.mean_, prep.scaler.mean_)
    np.testing.assert_allclose(loaded_prep.scaler.scale_, prep.scaler.scale_)

    # Test tampering rejection
    with prep_file.open("a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        CICIDS2017Preprocessor.load(prep_file, manifest_path=manifest_file)


def test_cross_split_deduplication_catches_nan_imputation_leakage() -> None:
    """Verify that post-imputation dedup catches rows identical after median imputation.

    Demonstrates that pre-imputation tuple matching misses the collision due to NaN != NaN,
    while post-imputation deduplication catches and removes it.
    """
    feature_cols = ["f1", "f2"]
    # Train set has median f1 = 10.0, f2 = 20.0
    train_df = pd.DataFrame(
        {
            "f1": [10.0, 10.0, 10.0],
            "f2": [20.0, 20.0, 20.0],
            "label": ["BENIGN", "BENIGN", "BENIGN"],
        }
    )
    # Test row has NaN in f1, but after median imputation with train median (10.0),
    # it becomes exactly identical to the train rows: (10.0, 20.0)!
    test_df = pd.DataFrame(
        {
            "f1": [np.nan],
            "f2": [20.0],
            "label": ["BENIGN"],
        }
    )

    # OLD logic: tuple lookup before imputation fails because nan != nan
    train_tuple_set_old = set(map(tuple, train_df[feature_cols].values))
    test_tuple_old = tuple(test_df[feature_cols].iloc[0].values)
    assert (test_tuple_old in train_tuple_set_old) is False

    # NEW logic: deduplication on post-imputation vectors with training medians
    prep = CICIDS2017Preprocessor()
    prep.fit(train_df, feature_cols)
    test_imputed = test_df[feature_cols].fillna(prep.feature_medians)
    train_imputed = train_df[feature_cols].fillna(prep.feature_medians)

    train_tuple_set_new = set(map(tuple, train_imputed.values))
    test_tuple_new = tuple(test_imputed.iloc[0].values)
    assert (test_tuple_new in train_tuple_set_new) is True
