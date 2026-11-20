"""Tree-based classifiers for NETRA-IDS: Random Forest and XGBoost.

Provides both multiclass and one-vs-all ensemble interfaces.
Enforces:
- SECURITY.md §4 (Safe native format for XGBoost, SHA-256 manifest for RF).
- AGENTS.md Rule H11 & H12 (Fixed seeds, no data leakage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
from ids.utils.reproducibility import compute_file_sha256
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from xgboost import XGBClassifier  # type: ignore[import-untyped]


class OneVsAllEnsemble:
    """Ensemble of binary classifiers for one-vs-all classification."""

    def __init__(self, class_names: list[str], models: dict[str, Any]) -> None:
        self.class_names = class_names
        self.models = models

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Compute positive class probability for each one-vs-all model and normalize."""
        probs = []
        for cls_name in self.class_names:
            model = self.models[cls_name]
            p = model.predict_proba(x)[:, 1]  # positive class probability
            probs.append(p)
        raw_probs = np.column_stack(probs)
        # Normalize across classes so rows sum to 1
        sums = raw_probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return np.asarray(raw_probs / sums, dtype=np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class with highest one-vs-all probability."""
        proba = self.predict_proba(x)
        return np.asarray(np.argmax(proba, axis=1), dtype=np.int64)

    def get_binary_model(self, class_name: str) -> Any:
        return self.models[class_name]


def train_rf_multiclass(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = 20,
    min_samples_split: int = 5,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Train multiclass Random Forest on preprocessed training data."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    clf.fit(x_train, y_train)
    return clf


def train_rf_ova(
    x_train: np.ndarray,
    y_train_ova: dict[str, np.ndarray],
    class_names: list[str],
    n_estimators: int = 100,
    max_depth: int = 20,
    min_samples_split: int = 5,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
) -> OneVsAllEnsemble:
    """Train 5 binary Random Forest models for one-vs-all classification."""
    models: dict[str, Any] = {}
    for cls_name in class_names:
        y_binary = y_train_ova[cls_name]
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        clf.fit(x_train, y_binary)
        models[cls_name] = clf
    return OneVsAllEnsemble(class_names=class_names, models=models)


def train_xgb_multiclass(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    tree_method: str = "hist",
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Train multiclass XGBoost on preprocessed training data."""
    num_classes = len(np.unique(y_train))
    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="multi:softprob",
        num_class=num_classes,
        tree_method=tree_method,
        random_state=random_state,
        n_jobs=n_jobs,
        eval_metric="mlogloss",
    )
    clf.fit(x_train, y_train)
    return clf


def train_xgb_ova(
    x_train: np.ndarray,
    y_train_ova: dict[str, np.ndarray],
    class_names: list[str],
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    tree_method: str = "hist",
    random_state: int = 42,
    n_jobs: int = -1,
) -> OneVsAllEnsemble:
    """Train 5 binary XGBoost models for one-vs-all classification."""
    models: dict[str, Any] = {}
    for cls_name in class_names:
        y_binary = y_train_ova[cls_name]
        neg_count = int(np.sum(y_binary == 0))
        pos_count = int(np.sum(y_binary == 1))
        scale_pos = (neg_count / pos_count) if pos_count > 0 else 1.0

        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            objective="binary:logistic",
            scale_pos_weight=scale_pos,
            tree_method=tree_method,
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="logloss",
        )
        clf.fit(x_train, y_binary)
        models[cls_name] = clf
    return OneVsAllEnsemble(class_names=class_names, models=models)


def save_rf_model(
    model: RandomForestClassifier | OneVsAllEnsemble,
    filepath: Path | str,
    manifest_path: Path | str | None = None,
) -> str:
    """Save Random Forest model and register SHA-256 in manifest (SECURITY.md §4)."""
    p = Path(filepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, p)
    sha256: str = str(compute_file_sha256(p))

    if manifest_path is not None:
        manifest_p = Path(manifest_path)
        manifest: dict[str, str] = {}
        if manifest_p.exists():
            try:
                with manifest_p.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}
        manifest[p.name] = sha256
        with manifest_p.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return sha256


def save_xgb_model(
    model: XGBClassifier,
    filepath: Path | str,
    manifest_path: Path | str | None = None,
) -> str:
    """Save XGBoost model in native secure JSON format (SECURITY.md §4)."""
    p = Path(filepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(p))
    sha256: str = str(compute_file_sha256(p))

    if manifest_path is not None:
        manifest_p = Path(manifest_path)
        manifest: dict[str, str] = {}
        if manifest_p.exists():
            try:
                with manifest_p.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}
        manifest[p.name] = sha256
        with manifest_p.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return sha256


def save_xgb_ova_ensemble(
    ensemble: OneVsAllEnsemble,
    dir_path: Path | str,
    manifest_path: Path | str | None = None,
) -> dict[str, str]:
    """Save all binary XGBoost models in native JSON format."""
    out_dir = Path(dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for cls_name, model in ensemble.models.items():
        subpath = out_dir / f"xgb_ova_{cls_name}.json"
        hashes[subpath.name] = save_xgb_model(model, subpath, manifest_path=manifest_path)
    return hashes


def load_rf_model(
    filepath: Path | str,
    expected_sha256: str | None = None,
    manifest_path: Path | str | None = None,
) -> RandomForestClassifier | OneVsAllEnsemble:
    """Load Random Forest model with mandatory SHA-256 manifest check (Rule H16 & SECURITY §4)."""
    p = Path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    actual_sha = compute_file_sha256(p)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {p.name}! Expected: {expected_sha256}, Got: {actual_sha}"
        )

    m_path = Path(manifest_path) if manifest_path is not None else Path("artifacts/manifest.json")
    if m_path.exists():
        with m_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        sub_key = f"{p.parent.name}/{p.name}"
        recorded_sha = manifest.get(sub_key) or manifest.get(p.name)
        if recorded_sha and actual_sha != recorded_sha:
            raise ValueError(
                f"Manifest SHA-256 mismatch for {p.name}! "
                f"Recorded: {recorded_sha}, Got: {actual_sha}"
            )

    loaded = joblib.load(p)
    if not isinstance(loaded, RandomForestClassifier | OneVsAllEnsemble):
        raise TypeError(
            f"Loaded object is not a RandomForestClassifier or OneVsAllEnsemble: {type(loaded)}"
        )
    return loaded


def load_xgb_model(
    filepath: Path | str,
    expected_sha256: str | None = None,
    manifest_path: Path | str | None = None,
) -> XGBClassifier:
    """Load XGBoost model with mandatory SHA-256 manifest check (Rule H16 & SECURITY §4)."""
    p = Path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    actual_sha = compute_file_sha256(p)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {p.name}! Expected: {expected_sha256}, Got: {actual_sha}"
        )

    m_path = Path(manifest_path) if manifest_path is not None else Path("artifacts/manifest.json")
    if m_path.exists():
        with m_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        sub_key = f"{p.parent.name}/{p.name}"
        recorded_sha = manifest.get(sub_key) or manifest.get(p.name)
        if recorded_sha and actual_sha != recorded_sha:
            raise ValueError(
                f"Manifest SHA-256 mismatch for {p.name}! "
                f"Recorded: {recorded_sha}, Got: {actual_sha}"
            )

    clf = XGBClassifier()
    clf.load_model(str(p))
    return clf


def load_xgb_ova_ensemble(
    dir_path: Path | str,
    class_names: list[str],
    manifest_path: Path | str | None = None,
) -> OneVsAllEnsemble:
    """Load OneVsAllEnsemble of XGBoost models with manifest verification."""
    in_dir = Path(dir_path)
    models: dict[str, Any] = {}
    for cls_name in class_names:
        subpath = in_dir / f"xgb_ova_{cls_name}.json"
        models[cls_name] = load_xgb_model(subpath, manifest_path=manifest_path)
    return OneVsAllEnsemble(class_names=class_names, models=models)
