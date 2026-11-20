"""NSL-KDD data loader with documented cleaning and leakage-safe preprocessing.

Adheres strictly to:
- AGENTS.md Rule H11 (No data leakage: scalers/encoders fit on TRAIN only,
  cross-split duplicates removed, identifier/extraneous columns dropped).
- SECURITY.md §4 (Data and artifact SHA-256 verification).
- PROJECT_SPEC.md §4 (NSL-KDD benchmark baseline).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from ids.utils.reproducibility import compute_file_sha256
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]
from sklearn.preprocessing import (  # type: ignore[import-untyped]
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

COLUMN_NAMES: list[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty_level",
]

CATEGORICAL_FEATURES: list[str] = ["protocol_type", "service", "flag"]

NUMERICAL_FEATURES: list[str] = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

ATTACK_MAPPING: dict[str, str] = {
    "normal": "normal",
    # Denial of Service (DoS)
    "back": "dos",
    "land": "dos",
    "neptune": "dos",
    "pod": "dos",
    "smurf": "dos",
    "teardrop": "dos",
    "apache2": "dos",
    "udpstorm": "dos",
    "processtable": "dos",
    "mailbomb": "dos",
    # Probe
    "ipsweep": "probe",
    "nmap": "probe",
    "portsweep": "probe",
    "satan": "probe",
    "mscan": "probe",
    "saint": "probe",
    # Remote to Local (R2L)
    "ftp_write": "r2l",
    "guess_passwd": "r2l",
    "imap": "r2l",
    "multihop": "r2l",
    "phf": "r2l",
    "spy": "r2l",
    "warezclient": "r2l",
    "warezmaster": "r2l",
    "sendmail": "r2l",
    "named": "r2l",
    "snmpgetattack": "r2l",
    "snmpguess": "r2l",
    "xlock": "r2l",
    "xsnoop": "r2l",
    "httptunnel": "r2l",
    "worm": "r2l",
    # User to Root (U2R)
    "buffer_overflow": "u2r",
    "loadmodule": "u2r",
    "perl": "u2r",
    "rootkit": "u2r",
    "ps": "u2r",
    "sqlattack": "u2r",
    "xterm": "u2r",
}

CLASS_NAMES: list[str] = ["normal", "dos", "probe", "r2l", "u2r"]
CLASS_TO_INT: dict[str, int] = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
INT_TO_CLASS: dict[int, str] = {idx: cls for idx, cls in enumerate(CLASS_NAMES)}


@dataclass
class CleaningReport:
    """Documented data cleaning metrics and audit trail."""

    raw_train_rows: int
    raw_test_rows: int
    nan_rows_train: int
    nan_rows_test: int
    inf_rows_train: int
    inf_rows_test: int
    internal_duplicates_train: int
    internal_duplicates_test: int
    cross_split_duplicates_removed: int
    final_train_rows: int
    final_test_rows: int
    dropped_columns: list[str]
    train_class_distribution: dict[str, int]
    test_class_distribution: dict[str, int]
    train_file_sha256: str
    test_file_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProcessedDataset:
    """Container for preprocessed, leakage-free dataset arrays and targets."""

    X_train: np.ndarray
    y_train_multi: np.ndarray
    y_train_binary: np.ndarray
    y_train_ova: dict[str, np.ndarray]
    X_test: np.ndarray
    y_test_multi: np.ndarray
    y_test_binary: np.ndarray
    y_test_ova: dict[str, np.ndarray]
    feature_names: list[str]
    preprocessor: NSLKDDPreprocessor
    cleaning_report: CleaningReport
    X_val: np.ndarray | None = None
    y_val_multi: np.ndarray | None = None
    y_val_binary: np.ndarray | None = None
    y_val_ova: dict[str, np.ndarray] | None = None


class NSLKDDPreprocessor:
    """Leakage-safe preprocessor for NSL-KDD tabular data.

    Enforces Rule H11: Transformer state (vocabularies, means, variances)
    is computed exclusively on the training fold during `fit`.
    """

    def __init__(self, scaler_type: str = "standard") -> None:
        if scaler_type not in ("standard", "minmax"):
            msg = f"Unsupported scaler_type: {scaler_type}. Choose 'standard' or 'minmax'."
            raise ValueError(msg)
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        self.transformer: ColumnTransformer | None = None
        self.feature_names_: list[str] = []
        self._is_fitted: bool = False

    def fit(self, x_train: pd.DataFrame) -> NSLKDDPreprocessor:
        """Fit preprocessor exclusively on training feature DataFrame."""
        missing_cat = [c for c in CATEGORICAL_FEATURES if c not in x_train.columns]
        missing_num = [c for c in NUMERICAL_FEATURES if c not in x_train.columns]
        if missing_cat or missing_num:
            raise ValueError(f"Missing required features. Cat: {missing_cat}, Num: {missing_num}")

        self.transformer = ColumnTransformer(
            transformers=[
                ("cat", self.encoder, CATEGORICAL_FEATURES),
                ("num", self.scaler, NUMERICAL_FEATURES),
            ],
            remainder="drop",
        )
        self.transformer.fit(x_train)
        self._is_fitted = True

        # Extract explicit post-encoding feature names
        cat_features_out = self.transformer.named_transformers_["cat"].get_feature_names_out(
            CATEGORICAL_FEATURES
        )
        self.feature_names_ = list(cat_features_out) + NUMERICAL_FEATURES
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        """Transform features using previously fitted statistics."""
        if not self._is_fitted or self.transformer is None:
            raise RuntimeError("NSLKDDPreprocessor must be fitted on train data before transform.")
        result = self.transformer.transform(x)
        return np.asarray(result, dtype=np.float32)

    def fit_transform(self, x_train: pd.DataFrame) -> np.ndarray:
        """Fit exclusively on x_train and transform it in a single pass."""
        missing_cat = [c for c in CATEGORICAL_FEATURES if c not in x_train.columns]
        missing_num = [c for c in NUMERICAL_FEATURES if c not in x_train.columns]
        if missing_cat or missing_num:
            raise ValueError(f"Missing required features. Cat: {missing_cat}, Num: {missing_num}")

        self.transformer = ColumnTransformer(
            transformers=[
                ("cat", self.encoder, CATEGORICAL_FEATURES),
                ("num", self.scaler, NUMERICAL_FEATURES),
            ],
            remainder="drop",
        )
        result = self.transformer.fit_transform(x_train)
        self._is_fitted = True

        cat_features_out = self.transformer.named_transformers_["cat"].get_feature_names_out(
            CATEGORICAL_FEATURES
        )
        self.feature_names_ = list(cat_features_out) + NUMERICAL_FEATURES
        return np.asarray(result, dtype=np.float32)

    def get_feature_names(self) -> list[str]:
        """Return full list of transformed feature names for SHAP and LIME allowlists."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted before retrieving feature names.")
        return list(self.feature_names_)

    def save(self, filepath: Path | str, manifest_path: Path | str | None = None) -> str:
        """Serialize preprocessor and log SHA-256 digest in security manifest."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        sha256: str = str(compute_file_sha256(filepath))

        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            manifest: dict[str, str] = {}
            if manifest_p.exists():
                try:
                    with manifest_p.open("r", encoding="utf-8") as f:
                        manifest = json.load(f)
                except Exception:
                    manifest = {}
            manifest[filepath.name] = sha256
            with manifest_p.open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        return sha256

    @classmethod
    def load(
        cls,
        filepath: Path | str,
        expected_sha256: str | None = None,
        manifest_path: Path | str | None = None,
    ) -> NSLKDDPreprocessor:
        """Load preprocessor safely with SHA-256 verification (SECURITY.md §4)."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Preprocessor file not found: {filepath}")

        actual_sha256 = compute_file_sha256(filepath)

        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            msg = (
                f"SHA-256 mismatch for {filepath.name}! "
                f"Expected: {expected_sha256}, Actual: {actual_sha256}"
            )
            raise ValueError(msg)

        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            if manifest_p.exists():
                with manifest_p.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
                sub_key = f"{filepath.parent.name}/{filepath.name}"
                recorded_sha = manifest.get(sub_key) or manifest.get(filepath.name)
                if recorded_sha and actual_sha256 != recorded_sha:
                    raise ValueError(
                        f"Manifest SHA-256 mismatch for {filepath.name}! "
                        f"Recorded: {recorded_sha}, Actual: {actual_sha256}"
                    )

        loaded = joblib.load(filepath)
        if not isinstance(loaded, cls):
            raise TypeError(f"Loaded object is not an instance of {cls.__name__}")
        return loaded


def clean_nsl_kdd(
    raw_train_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    remove_cross_split_duplicates: bool = True,
    train_file_sha256: str = "unknown",
    test_file_sha256: str = "unknown",
) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Perform documented cleaning and leakage-safe deduplication on NSL-KDD.

    Rules applied:
    - Handle inf and NaN values with strict documentation.
    - Remove within-split duplicate feature instances.
    - If `remove_cross_split_duplicates` is True, drop records from the test fold
      whose feature vector is identical to any training instance (Rule H11).
    - Drop identifier/difficulty column `difficulty_level`.
    - Map sub-attacks to 5 standard classes: normal, dos, probe, r2l, u2r.
    """
    raw_train_rows = len(raw_train_df)
    raw_test_rows = len(raw_test_df)

    train_df = raw_train_df.copy()
    test_df = raw_test_df.copy()

    # Drop difficulty_level from features if present
    dropped_columns: list[str] = []
    if "difficulty_level" in train_df.columns:
        train_df = train_df.drop(columns=["difficulty_level"])
        dropped_columns.append("difficulty_level")
    if "difficulty_level" in test_df.columns:
        test_df = test_df.drop(columns=["difficulty_level"])

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

    # Detect and count NaN values
    nan_train = int(train_df[feature_cols].isna().any(axis=1).sum())
    nan_test = int(test_df[feature_cols].isna().any(axis=1).sum())
    if nan_train > 0:
        train_df = train_df.dropna(subset=feature_cols)
    if nan_test > 0:
        test_df = test_df.dropna(subset=feature_cols)

    # Detect and handle infinite values in numerical columns
    inf_mask_train = np.isinf(train_df[NUMERICAL_FEATURES].to_numpy())
    inf_mask_test = np.isinf(test_df[NUMERICAL_FEATURES].to_numpy())
    inf_train = int(inf_mask_train.any(axis=1).sum())
    inf_test = int(inf_mask_test.any(axis=1).sum())
    if inf_train > 0:
        train_df = train_df[~inf_mask_train.any(axis=1)]
    if inf_test > 0:
        test_df = test_df[~inf_mask_test.any(axis=1)]

    # Deduplicate within-split on feature columns
    internal_dup_train = int(train_df.duplicated(subset=feature_cols).sum())
    internal_dup_test = int(test_df.duplicated(subset=feature_cols).sum())
    if internal_dup_train > 0:
        train_df = train_df.drop_duplicates(subset=feature_cols, keep="first")
    if internal_dup_test > 0:
        test_df = test_df.drop_duplicates(subset=feature_cols, keep="first")

    # Cross-split duplicate elimination (Rule H11)
    cross_split_duplicates_removed = 0
    if remove_cross_split_duplicates:
        # Build set of unique training feature tuples for fast membership checking
        train_tuples = set(map(tuple, train_df[feature_cols].to_numpy()))
        test_mask = [tuple(row) in train_tuples for row in test_df[feature_cols].to_numpy()]
        cross_split_duplicates_removed = int(sum(test_mask))
        if cross_split_duplicates_removed > 0:
            test_df = test_df[~np.array(test_mask)].copy()

    # Label validation and 5-class mapping
    unmapped_train = set(train_df["label"].unique()) - set(ATTACK_MAPPING.keys())
    unmapped_test = set(test_df["label"].unique()) - set(ATTACK_MAPPING.keys())
    if unmapped_train:
        raise ValueError(f"Unmapped attack categories in train dataset: {unmapped_train}")
    if unmapped_test:
        raise ValueError(f"Unmapped attack categories in test dataset: {unmapped_test}")

    train_df["class"] = train_df["label"].map(ATTACK_MAPPING)
    test_df["class"] = test_df["label"].map(ATTACK_MAPPING)

    train_counts = {str(k): int(v) for k, v in train_df["class"].value_counts().items()}
    test_counts = {str(k): int(v) for k, v in test_df["class"].value_counts().items()}

    report = CleaningReport(
        raw_train_rows=raw_train_rows,
        raw_test_rows=raw_test_rows,
        nan_rows_train=nan_train,
        nan_rows_test=nan_test,
        inf_rows_train=inf_train,
        inf_rows_test=inf_test,
        internal_duplicates_train=internal_dup_train,
        internal_duplicates_test=internal_dup_test,
        cross_split_duplicates_removed=cross_split_duplicates_removed,
        final_train_rows=len(train_df),
        final_test_rows=len(test_df),
        dropped_columns=dropped_columns,
        train_class_distribution=train_counts,
        test_class_distribution=test_counts,
        train_file_sha256=train_file_sha256,
        test_file_sha256=test_file_sha256,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), report


def load_and_preprocess_nsl_kdd(
    train_path: Path | str,
    test_path: Path | str,
    scaler_type: str = "standard",
    remove_cross_split_duplicates: bool = True,
    val_size: float = 0.0,
    val_seed: int = 42,
    save_preprocessor_path: Path | str | None = None,
    manifest_path: Path | str | None = None,
) -> ProcessedDataset:
    """Load, clean, and preprocess NSL-KDD with strict leakage guarantees.

    If val_size > 0.0:
        Splits clean_train_df into (1 - val_size) train and val_size validation
        stratified by class with fixed seed. The scaler/preprocessor is fit
        STRICTLY on the training subset only (Rule H11).

    Returns:
        ProcessedDataset containing scaled matrices, multi-class labels,
        binary labels, one-vs-all binary targets, validation arrays, and report.
    """
    train_p = Path(train_path)
    test_p = Path(test_path)

    if not train_p.exists():
        raise FileNotFoundError(f"NSL-KDD train file not found at {train_p}")
    if not test_p.exists():
        raise FileNotFoundError(f"NSL-KDD test file not found at {test_p}")

    train_sha256 = compute_file_sha256(train_p)
    test_sha256 = compute_file_sha256(test_p)

    raw_train_df = pd.read_csv(train_p, names=COLUMN_NAMES, header=None)
    raw_test_df = pd.read_csv(test_p, names=COLUMN_NAMES, header=None)

    clean_train_df, clean_test_df, report = clean_nsl_kdd(
        raw_train_df=raw_train_df,
        raw_test_df=raw_test_df,
        remove_cross_split_duplicates=remove_cross_split_duplicates,
        train_file_sha256=train_sha256,
        test_file_sha256=test_sha256,
    )

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

    x_val_mat: np.ndarray | None = None
    y_val_multi: np.ndarray | None = None
    y_val_binary: np.ndarray | None = None
    y_val_ova: dict[str, np.ndarray] | None = None

    if val_size > 0.0:
        from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]

        train_sub_df, val_df = train_test_split(
            clean_train_df,
            test_size=val_size,
            stratify=clean_train_df["class"],
            random_state=val_seed,
        )
        train_sub_df = train_sub_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)

        x_train_df = train_sub_df[feature_cols]
        x_val_df = val_df[feature_cols]
        target_train_df = train_sub_df

        # Target arrays for val
        y_val_multi = np.array([CLASS_TO_INT[c] for c in val_df["class"]], dtype=np.int64)
        y_val_binary = np.array(
            [0 if c == "normal" else 1 for c in val_df["class"]],
            dtype=np.int64,
        )
        y_val_ova = {
            cls_name: np.array(
                [1 if c == cls_name else 0 for c in val_df["class"]],
                dtype=np.int64,
            )
            for cls_name in CLASS_NAMES
        }
    else:
        x_train_df = clean_train_df[feature_cols]
        x_val_df = None
        target_train_df = clean_train_df

    x_test_df = clean_test_df[feature_cols]

    # Preprocessor fit ONLY on x_train_df (Rule H11: scalers fit on train only)
    preprocessor = NSLKDDPreprocessor(scaler_type=scaler_type)
    x_train_mat = preprocessor.fit_transform(x_train_df).astype(np.float32)
    x_test_mat = preprocessor.transform(x_test_df).astype(np.float32)
    if x_val_df is not None:
        x_val_mat = preprocessor.transform(x_val_df).astype(np.float32)
    feature_names = preprocessor.get_feature_names()

    # Multi-class target arrays (0..4)
    y_train_multi = np.array([CLASS_TO_INT[c] for c in target_train_df["class"]], dtype=np.int64)
    y_test_multi = np.array([CLASS_TO_INT[c] for c in clean_test_df["class"]], dtype=np.int64)

    # Binary classification target arrays (0=normal, 1=attack)
    y_train_binary = np.array(
        [0 if c == "normal" else 1 for c in target_train_df["class"]],
        dtype=np.int64,
    )
    y_test_binary = np.array(
        [0 if c == "normal" else 1 for c in clean_test_df["class"]],
        dtype=np.int64,
    )

    # One-vs-all targets: dict mapping each class name to binary 0/1 array
    y_train_ova: dict[str, np.ndarray] = {
        cls_name: np.array(
            [1 if c == cls_name else 0 for c in target_train_df["class"]],
            dtype=np.int64,
        )
        for cls_name in CLASS_NAMES
    }
    y_test_ova: dict[str, np.ndarray] = {
        cls_name: np.array(
            [1 if c == cls_name else 0 for c in clean_test_df["class"]],
            dtype=np.int64,
        )
        for cls_name in CLASS_NAMES
    }

    if save_preprocessor_path is not None:
        preprocessor.save(save_preprocessor_path, manifest_path=manifest_path)

    return ProcessedDataset(
        X_train=x_train_mat,
        y_train_multi=y_train_multi,
        y_train_binary=y_train_binary,
        y_train_ova=y_train_ova,
        X_test=x_test_mat,
        y_test_multi=y_test_multi,
        y_test_binary=y_test_binary,
        y_test_ova=y_test_ova,
        feature_names=feature_names,
        preprocessor=preprocessor,
        cleaning_report=report,
        X_val=x_val_mat,
        y_val_multi=y_val_multi,
        y_val_binary=y_val_binary,
        y_val_ova=y_val_ova,
    )
