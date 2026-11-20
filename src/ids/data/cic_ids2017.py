"""Data processing and chronological partitioning module for CIC-IDS2017 (Tasks T2.1 & T2.2).

Adheres to:
- AGENTS.md Rule H11 (Zero data leakage: chronological split strictly before subsampling;
  scalers/imputers fit strictly on training fold; identifier columns dropped).
- Owner Decisions (Part B):
  - Merge Web Attacks (Brute Force, XSS, SQL Injection) -> "Web Attack".
  - Retain Heartbleed (11 flows) and Infiltration (36 flows) in training, but isolate
    from macro averages.
  - Original 15 labels preserved in separate column 'original_label'.
  - Train BENIGN capped at 300,000 flows; validation and test retain 100% of flows.
  - Memory budget: float32 Parquet, peak RAM < 4.0 GB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ids.utils.reproducibility import compute_file_sha256
from sklearn.preprocessing import StandardScaler

# Standardized 13-class mapping after Web Attack consolidation
# Note: Heartbleed and Infiltration are tracked separately for detection reporting.
CLASS_MAPPING_13 = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS Hulk",
    "PortScan": "PortScan",
    "DDoS": "DDoS",
    "DoS GoldenEye": "DoS GoldenEye",
    "FTP-Patator": "FTP-Patator",
    "SSH-Patator": "SSH-Patator",
    "DoS slowloris": "DoS slowloris",
    "DoS Slowhttptest": "DoS Slowhttptest",
    "Bot": "Bot",
    "Web Attack – Brute Force": "Web Attack",
    "Web Attack – XSS": "Web Attack",
    "Web Attack – Sql Injection": "Web Attack",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}

# The 10 major attack classes evaluated in macro statistics (excluding Heartbleed & Infiltration)
MACRO_ATTACK_CLASSES = [
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "DoS GoldenEye",
    "FTP-Patator",
    "SSH-Patator",
    "DoS slowloris",
    "DoS Slowhttptest",
    "Bot",
    "Web Attack",
]

# Canonical 13 evaluation classes in chronological/lexicographical order
ALL_CLASSES: list[str] = [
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
CLASS_TO_INT: dict[str, int] = {cls: idx for idx, cls in enumerate(ALL_CLASSES)}
INT_TO_CLASS: dict[int, str] = {idx: cls for idx, cls in enumerate(ALL_CLASSES)}


# Identifier columns that must be dropped prior to model ingestion (Rule H11)
# Note: Source Port is an ephemeral client port identifier and
# Fwd Header Length.1 is a duplicate column
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Timestamp",
    "External IP",
    "Fwd Header Length.1",
]


@dataclass
class CICCleaningReport:
    """Detailed summary of data cleaning and validation metrics."""

    total_raw_rows: int
    blank_rows_dropped: int
    cleaned_rows: int
    duplicate_rows_removed: int
    conflicting_flows_count: int
    class_distribution_raw: dict[str, int]
    class_distribution_cleaned: dict[str, int]


def standardize_label(raw_label: str) -> str:
    """Clean label string, normalizing whitespace and encoding oddities."""
    clean = str(raw_label).strip()
    # Replace en-dash or unicode dashes with standard hyphen
    clean = clean.replace("\x96", "-").replace("–", "-")
    # Consolidate multiple spaces
    clean = " ".join(clean.split())
    return CLASS_MAPPING_13.get(clean, clean)


class CICIDS2017Preprocessor:
    """Leakage-free preprocessor and scaler for CIC-IDS2017 tabular flows."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.feature_medians: dict[str, float] = {}
        self.feature_cols: list[str] = []
        self._is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame, feature_cols: list[str]) -> CICIDS2017Preprocessor:
        """Fit scaler and calculate medians strictly on training split."""
        self.feature_cols = feature_cols
        # Calculate training medians for NaN imputation
        self.feature_medians = {
            col: float(train_df[col].median(skipna=True)) for col in feature_cols
        }
        # Impute missing values using training medians
        x_imputed = train_df[feature_cols].fillna(self.feature_medians)

        self.scaler.fit(x_imputed.values)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Impute and scale features using parameters fit on training split."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform!")
        x_imputed = df[self.feature_cols].fillna(self.feature_medians)
        scaled = self.scaler.transform(x_imputed.values)
        return np.asarray(scaled, dtype=np.float32)

    def save(self, filepath: Path | str, manifest_path: Path | str | None = None) -> str:
        """Save preprocessor state as safe JSON / numpy arrays without pickle."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_cols": self.feature_cols,
            "feature_medians": self.feature_medians,
            "mean": self.scaler.mean_.tolist() if self.scaler.mean_ is not None else [],
            "scale": self.scaler.scale_.tolist() if self.scaler.scale_ is not None else [],
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        sha256 = str(compute_file_sha256(p))

        if manifest_path is not None:
            m_path = Path(manifest_path)
            manifest: dict[str, str] = {}
            if m_path.exists():
                try:
                    with m_path.open("r", encoding="utf-8") as f:
                        manifest = json.load(f)
                except Exception:
                    manifest = {}
            manifest[p.name] = sha256
            with m_path.open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        return sha256

    @classmethod
    def load(
        cls,
        filepath: Path | str,
        expected_sha256: str | None = None,
        manifest_path: Path | str | None = None,
    ) -> CICIDS2017Preprocessor:
        """Load preprocessor state from verified JSON file."""
        p = Path(filepath)
        if not p.exists():
            raise FileNotFoundError(f"Preprocessor file not found: {p}")
        actual_sha = compute_file_sha256(p)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {p.name}!")

        m_path = (
            Path(manifest_path) if manifest_path is not None else Path("artifacts/manifest.json")
        )
        if m_path.exists():
            with m_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            sub_key = f"{p.parent.name}/{p.name}"
            rec_sha = manifest.get(sub_key) or manifest.get(p.name)
            if rec_sha and actual_sha != rec_sha:
                raise ValueError(f"Manifest SHA-256 mismatch for {p.name}!")

        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)

        inst = cls()
        inst.feature_cols = data["feature_cols"]
        inst.feature_medians = data["feature_medians"]
        inst.scaler.mean_ = np.array(data["mean"], dtype=np.float64)
        inst.scaler.scale_ = np.array(data["scale"], dtype=np.float64)
        inst.scaler.var_ = inst.scaler.scale_**2
        inst._is_fitted = True
        return inst


def perform_chronological_split(
    df: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    label_col: str = "label",
    train_pct: float = 0.70,
    val_pct: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform per-class chronological split strictly by timestamp before any subsampling.

    Partitions:
    - Train: first 70% of chronological flows
    - Val: next 15% of chronological flows
    - Test: final 15% of chronological flows
    """
    train_dfs: list[pd.DataFrame] = []
    val_dfs: list[pd.DataFrame] = []
    test_dfs: list[pd.DataFrame] = []

    # Ensure datetime format for sorting
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

    for _, class_df in df.groupby(label_col):
        # Sort chronologically
        sorted_cls = class_df.sort_values(by=timestamp_col)
        n = len(sorted_cls)
        n_train = int(n * train_pct)
        n_val = int(n * val_pct)

        train_dfs.append(sorted_cls.iloc[:n_train])
        val_dfs.append(sorted_cls.iloc[n_train : n_train + n_val])
        test_dfs.append(sorted_cls.iloc[n_train + n_val :])

    train_split = pd.concat(train_dfs, ignore_index=True)
    val_split = pd.concat(val_dfs, ignore_index=True)
    test_split = pd.concat(test_dfs, ignore_index=True)

    return train_split, val_split, test_split


def subsample_train_benign(
    train_df: pd.DataFrame,
    max_benign: int = 300_000,
    seed: int = 42,
    label_col: str = "label",
) -> pd.DataFrame:
    """Subsample majority BENIGN flows strictly in training split (Rule B2).

    Validation and test splits are never subsampled and retain 100% of flows.
    """
    benign_mask = train_df[label_col] == "BENIGN"
    benign_df = train_df[benign_mask]
    attack_df = train_df[~benign_mask]

    if len(benign_df) > max_benign:
        benign_sub = benign_df.sample(n=max_benign, random_state=seed)
        return pd.concat([benign_sub, attack_df], ignore_index=True)
    return train_df
