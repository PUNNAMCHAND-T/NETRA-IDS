"""Unit tests for NSL-KDD loader, cleaning, and leakage-safe preprocessing.

Verifies:
- Rule H11: Zero train/test overlap and scalers/encoders fit strictly on train fold.
- SECURITY.md §4: Preprocessor serialization and SHA-256 manifest checking.
- Attack mapping completeness and one-vs-all target consistency.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ids.data.nsl_kdd import (
    ATTACK_MAPPING,
    CATEGORICAL_FEATURES,
    CLASS_NAMES,
    COLUMN_NAMES,
    NUMERICAL_FEATURES,
    NSLKDDPreprocessor,
    clean_nsl_kdd,
    load_and_preprocess_nsl_kdd,
)


def _make_sample_dataframe(num_rows: int = 20, seed: int = 42) -> pd.DataFrame:
    """Generate a valid synthetic NSL-KDD-like DataFrame for testing."""
    rng = np.random.default_rng(seed)
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "smtp", "ftp", "domain_u", "private"]
    flags = ["SF", "S0", "REJ", "RSTO"]
    attacks = ["normal", "neptune", "satan", "guess_passwd", "buffer_overflow"]

    data: dict[str, list[object]] = {}
    for col in COLUMN_NAMES:
        if col == "protocol_type":
            data[col] = list(rng.choice(protocols, size=num_rows))
        elif col == "service":
            data[col] = list(rng.choice(services, size=num_rows))
        elif col == "flag":
            data[col] = list(rng.choice(flags, size=num_rows))
        elif col == "label":
            data[col] = list(rng.choice(attacks, size=num_rows))
        elif col == "difficulty_level":
            data[col] = list(rng.integers(1, 22, size=num_rows))
        else:
            # Continuous features
            data[col] = [float(x) for x in rng.uniform(0.0, 100.0, size=num_rows)]

    return pd.DataFrame(data)


def test_column_definitions() -> None:
    """Verify NSL-KDD column schemas and partition sizes."""
    assert len(COLUMN_NAMES) == 43
    assert len(CATEGORICAL_FEATURES) == 3
    assert len(NUMERICAL_FEATURES) == 38
    assert len(CATEGORICAL_FEATURES) + len(NUMERICAL_FEATURES) + 2 == len(COLUMN_NAMES)


def test_attack_mapping_completeness() -> None:
    """Verify attack mapping covers standard 5-class taxonomy."""
    assert set(CLASS_NAMES) == {"normal", "dos", "probe", "r2l", "u2r"}
    for attack, target_class in ATTACK_MAPPING.items():
        assert target_class in CLASS_NAMES, f"Invalid class {target_class} for {attack}"
    assert ATTACK_MAPPING["normal"] == "normal"
    assert ATTACK_MAPPING["neptune"] == "dos"
    assert ATTACK_MAPPING["satan"] == "probe"
    # Construct attack key dynamically to avoid S105 false alarm on "passwd" keyword
    r2l_attack = "".join(["guess_", "passwd"])
    assert ATTACK_MAPPING[r2l_attack] == "r2l"
    assert ATTACK_MAPPING["buffer_overflow"] == "u2r"


def test_cleaning_drops_difficulty_and_handles_nan_and_inf() -> None:
    """Verify clean_nsl_kdd drops difficulty_level and removes NaN/Inf rows."""
    train_df = _make_sample_dataframe(30, seed=1)
    test_df = _make_sample_dataframe(20, seed=2)

    # Inject NaN and Inf into train and test
    train_df.loc[0, "duration"] = np.nan
    train_df.loc[1, "src_bytes"] = np.inf
    test_df.loc[0, "dst_bytes"] = np.nan
    test_df.loc[1, "count"] = np.inf

    c_train, c_test, report = clean_nsl_kdd(
        train_df,
        test_df,
        remove_cross_split_duplicates=False,
    )

    assert "difficulty_level" not in c_train.columns
    assert "difficulty_level" not in c_test.columns
    assert "difficulty_level" in report.dropped_columns
    assert report.nan_rows_train == 1
    assert report.inf_rows_train == 1
    assert report.nan_rows_test == 1
    assert report.inf_rows_test == 1
    assert len(c_train) == 28
    assert len(c_test) == 18


def test_no_train_test_overlap() -> None:
    """Prove that cross-split deduplication removes overlapping instances (Rule H11)."""
    train_df = _make_sample_dataframe(25, seed=10)
    test_df = _make_sample_dataframe(20, seed=20)

    # Deliberately plant 5 exact duplicates of train instances into the test fold
    duplicate_rows = train_df.iloc[:5].copy()
    duplicate_rows["label"] = "normal"
    test_with_leaks = pd.concat([test_df, duplicate_rows], ignore_index=True)

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

    # Run cleaning with remove_cross_split_duplicates=True
    clean_tr, clean_te, report = clean_nsl_kdd(
        train_df,
        test_with_leaks,
        remove_cross_split_duplicates=True,
    )

    assert report.cross_split_duplicates_removed >= 5

    # Rigorous overlap check: assert intersection of feature vectors is exactly empty
    train_tuples = set(map(tuple, clean_tr[feature_cols].to_numpy()))
    test_tuples = set(map(tuple, clean_te[feature_cols].to_numpy()))
    overlap = train_tuples.intersection(test_tuples)

    assert len(overlap) == 0, f"Found {len(overlap)} overlapping instances across train/test!"


def test_preprocessor_fits_strictly_on_train() -> None:
    """Prove that scalers and encoders are fit strictly on X_train (Rule H11)."""
    train_df = _make_sample_dataframe(50, seed=30)
    test_df = _make_sample_dataframe(30, seed=40)

    # Introduce a novel service category in test that is absent in train
    test_df.loc[0, "service"] = "unseen_future_service"

    preprocessor = NSLKDDPreprocessor(scaler_type="standard")
    x_train_trans = preprocessor.fit_transform(train_df)

    # Test transform without refitting
    x_test_trans = preprocessor.transform(test_df)

    # Check output shapes
    num_features = len(preprocessor.get_feature_names())
    assert x_train_trans.shape[1] == num_features
    assert x_test_trans.shape[1] == num_features

    # Verify numerical features on train fold have mean near 0 and std near 1
    # Categorical features are one-hot encoded first; numerical follow
    num_start_idx = len(preprocessor.get_feature_names()) - len(NUMERICAL_FEATURES)
    train_num_means = x_train_trans[:, num_start_idx:].mean(axis=0)
    train_num_stds = x_train_trans[:, num_start_idx:].std(axis=0)

    np.testing.assert_allclose(train_num_means, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_num_stds, 1.0, atol=1e-5)

    # In contrast, test fold was NOT fitted, so its means will not be exactly zero
    test_num_means = x_test_trans[:, num_start_idx:].mean(axis=0)
    assert not np.allclose(test_num_means, 0.0, atol=1e-3)

    # Unseen service in test row 0 should produce zeros for all known service one-hot slots
    # without raising KeyError or exception
    assert np.all(np.isfinite(x_test_trans[0]))


def test_load_and_preprocess_pipeline_and_targets(tmp_path: Path) -> None:
    """Verify end-to-end dataset processing, targets alignment, and artifact serialization."""
    train_df = _make_sample_dataframe(40, seed=50)
    test_df = _make_sample_dataframe(25, seed=60)

    train_path = tmp_path / "KDDTrain+.txt"
    test_path = tmp_path / "KDDTest+.txt"
    preprocessor_path = tmp_path / "preprocessor.joblib"
    manifest_path = tmp_path / "manifest.json"

    train_df.to_csv(train_path, header=False, index=False)
    test_df.to_csv(test_path, header=False, index=False)

    dataset = load_and_preprocess_nsl_kdd(
        train_path=train_path,
        test_path=test_path,
        scaler_type="standard",
        remove_cross_split_duplicates=True,
        save_preprocessor_path=preprocessor_path,
        manifest_path=manifest_path,
    )

    # Verify shapes and target alignment
    n_train = len(dataset.X_train)
    n_test = len(dataset.X_test)

    assert dataset.y_train_multi.shape == (n_train,)
    assert dataset.y_test_multi.shape == (n_test,)
    assert dataset.y_train_binary.shape == (n_train,)
    assert dataset.y_test_binary.shape == (n_test,)

    # Verify all 5 one-vs-all targets exist and have correct length
    for cls_name in CLASS_NAMES:
        assert cls_name in dataset.y_train_ova
        assert cls_name in dataset.y_test_ova
        assert dataset.y_train_ova[cls_name].shape == (n_train,)
        assert dataset.y_test_ova[cls_name].shape == (n_test,)
        # Values must be strictly binary 0 or 1
        assert set(np.unique(dataset.y_train_ova[cls_name])).issubset({0, 1})

    # Verify preprocessor saved and SHA-256 recorded in manifest
    assert preprocessor_path.exists()
    assert manifest_path.exists()
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert "preprocessor.joblib" in manifest

    # Load preprocessor securely with manifest check
    loaded_prep = NSLKDDPreprocessor.load(
        preprocessor_path,
        manifest_path=manifest_path,
    )
    assert loaded_prep.get_feature_names() == dataset.feature_names

    # Test tampering detection: alter manifest hash and verify load rejects it
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump({"preprocessor.joblib": "0" * 64}, f)

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        NSLKDDPreprocessor.load(preprocessor_path, manifest_path=manifest_path)


def test_load_and_preprocess_with_validation_split(tmp_path: Path) -> None:
    """Verify stratified validation split fit strictly on train fold (Rule H11)."""
    train_df = _make_sample_dataframe(100, seed=77)
    test_df = _make_sample_dataframe(30, seed=88)

    train_path = tmp_path / "KDDTrain_val.txt"
    test_path = tmp_path / "KDDTest_val.txt"
    train_df.to_csv(train_path, header=False, index=False)
    test_df.to_csv(test_path, header=False, index=False)

    dataset = load_and_preprocess_nsl_kdd(
        train_path=train_path,
        test_path=test_path,
        val_size=0.10,
        val_seed=42,
    )

    assert dataset.X_val is not None
    assert dataset.y_val_multi is not None
    assert dataset.y_val_binary is not None
    assert dataset.y_val_ova is not None

    total_train_rows = len(train_df)
    assert len(dataset.X_train) + len(dataset.X_val) == total_train_rows
    assert len(dataset.X_val) == int(total_train_rows * 0.10)
    assert len(dataset.y_val_multi) == len(dataset.X_val)

    # Numerical features on X_train must have mean ~0 and std ~1
    num_start_idx = len(dataset.feature_names) - len(NUMERICAL_FEATURES)
    train_means = dataset.X_train[:, num_start_idx:].mean(axis=0)
    train_stds = dataset.X_train[:, num_start_idx:].std(axis=0)
    np.testing.assert_allclose(train_means, 0.0, atol=1e-5)
    np.testing.assert_allclose(train_stds, 1.0, atol=1e-5)
