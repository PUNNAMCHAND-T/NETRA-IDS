"""Unit tests for CSE-CIC-IDS2018 data alignment and preprocessing (Task T2.4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ids.data.cic_ids2017 import ALL_CLASSES, CLASS_TO_INT, CICIDS2017Preprocessor
from ids.data.cse_cic_ids2018 import (
    EXCLUDED_CLASSES_2018,
    LABEL_MAPPING_2018_TO_CANONICAL,
    MAPPING_2018_TO_2017,
    RARE_CLASSES_2018,
    SHARED_10_CLASSES,
    standardize_2018_chunk,
)


def test_feature_mapping_bijection() -> None:
    """Verify that MAPPING_2018_TO_2017 is an exact 78-to-78 bijection with 2017 features."""
    manifest_path = Path("artifacts/manifest.json")
    prep_path = Path("artifacts/cic_ids2017/preprocessor.json")
    prep = CICIDS2017Preprocessor.load(prep_path, manifest_path=manifest_path)

    # 1. Exact 78 keys in 2018 mapping
    assert len(MAPPING_2018_TO_2017) == 78
    assert len(set(MAPPING_2018_TO_2017.keys())) == 78

    # 2. Values match 2017 feature columns exactly
    mapped_values = set(MAPPING_2018_TO_2017.values())
    expected_values = set(prep.feature_cols)
    assert mapped_values == expected_values


def test_label_mapping_and_class_partition() -> None:
    """Verify class groupings partition ALL_CLASSES into 10 shared, 1 rare, and 2 excluded."""
    # 1. Total 13 classes
    assert len(ALL_CLASSES) == 13

    # 2. Mutually exclusive partition
    assert set(SHARED_10_CLASSES) | set(RARE_CLASSES_2018) | set(EXCLUDED_CLASSES_2018) == set(
        ALL_CLASSES
    )
    assert len(SHARED_10_CLASSES) == 10
    assert len(RARE_CLASSES_2018) == 1
    assert len(EXCLUDED_CLASSES_2018) == 2
    assert len(set(SHARED_10_CLASSES) & set(RARE_CLASSES_2018)) == 0
    assert len(set(SHARED_10_CLASSES) & set(EXCLUDED_CLASSES_2018)) == 0

    # 3. All 15 raw 2018 labels map to known classes
    expected_raw = {
        "Benign",
        "FTP-BruteForce",
        "SSH-Bruteforce",
        "DoS attacks-Hulk",
        "DoS attacks-GoldenEye",
        "DoS attacks-Slowloris",
        "DoS attacks-SlowHTTPTest",
        "DDoS attacks-LOIC-HTTP",
        "DDOS attack-LOIC-UDP",
        "DDOS attack-HOIC",
        "Bot",
        "Brute Force -Web",
        "Brute Force -XSS",
        "SQL Injection",
        "Infilteration",
    }
    assert set(LABEL_MAPPING_2018_TO_CANONICAL.keys()) == expected_raw
    for _raw, canonical in LABEL_MAPPING_2018_TO_CANONICAL.items():
        assert canonical in ALL_CLASSES


def test_standardize_2018_chunk_behavior() -> None:
    """Verify chunk cleaning, column alignment, inf/NaN handling, and header row dropping."""
    manifest_path = Path("artifacts/manifest.json")
    prep_path = Path("artifacts/cic_ids2017/preprocessor.json")
    prep = CICIDS2017Preprocessor.load(prep_path, manifest_path=manifest_path)

    # Construct mock raw dataframe with 2018 column names
    mock_data: dict[str, list[object]] = {}
    for col_2018 in MAPPING_2018_TO_2017:
        mock_data[col_2018] = [1.0, 2.0, np.nan, np.inf, 5.0]

    # Row 4 is a malformed duplicate header row
    mock_data["Label"] = ["Benign", "FTP-BruteForce", "Label", "DDOS attack-HOIC", "Infilteration"]

    df_chunk = pd.DataFrame(mock_data)

    x_scaled, y_true, y_labels = standardize_2018_chunk(df_chunk, prep)

    # 1. Header row dropped: 5 rows -> 4 rows
    assert len(y_true) == 4
    assert len(y_labels) == 4
    assert x_scaled.shape == (4, 78)
    assert x_scaled.dtype == np.float32

    # 2. No NaN or Inf remaining in scaled output
    assert np.all(np.isfinite(x_scaled))

    # 3. Target integers and labels
    assert y_labels == ["BENIGN", "FTP-Patator", "DDoS", "Infiltration"]
    expected_ints = [
        CLASS_TO_INT["BENIGN"],
        CLASS_TO_INT["FTP-Patator"],
        CLASS_TO_INT["DDoS"],
        CLASS_TO_INT["Infiltration"],
    ]
    assert np.array_equal(y_true, expected_ints)


def test_unknown_label_raises_error() -> None:
    """Verify that an unrecognized raw label raises ValueError loudly."""
    manifest_path = Path("artifacts/manifest.json")
    prep_path = Path("artifacts/cic_ids2017/preprocessor.json")
    prep = CICIDS2017Preprocessor.load(prep_path, manifest_path=manifest_path)

    mock_data: dict[str, list[object]] = {col: [1.0] for col in MAPPING_2018_TO_2017}
    mock_data["Label"] = ["Unknown_Attack_Variant"]
    df = pd.DataFrame(mock_data)

    with pytest.raises(ValueError, match="Unknown CSE-CIC-IDS2018 label"):
        standardize_2018_chunk(df, prep)
