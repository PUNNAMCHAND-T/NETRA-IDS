"""Sample extraction and preparation module for explainability studies (Phase 3).

Adheres to:
- AGENTS.md Rule H11 & H12 (Reproducible stratified sampling, seed 42, zero leakage).
- SECURITY.md §4 (Manifest tracking of sample arrays).
- Phase 3 Spec:
  - Background: 100 stratified TRAIN flows (seed 42).
  - SHAP sample: up to 200 flows per class from TEST split (all flows if fewer).
  - LIME sample: first 40 flows per class of the SHAP sample.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ids.data.cic_ids2017 import ALL_CLASSES as CIC_ALL_CLASSES
from ids.data.nsl_kdd import CLASS_NAMES as NSL_CLASS_NAMES
from ids.data.nsl_kdd import INT_TO_CLASS, load_and_preprocess_nsl_kdd
from ids.utils.reproducibility import compute_file_sha256, set_seed


@dataclass
class ExplanationDatasetSample:
    """Container for background and evaluation explanation samples."""

    x_background: np.ndarray
    y_background: np.ndarray
    bg_indices: np.ndarray

    x_shap: np.ndarray
    y_shap: np.ndarray
    shap_indices: np.ndarray

    x_lime: np.ndarray
    y_lime: np.ndarray
    lime_indices: np.ndarray

    feature_names: list[str]
    class_names: list[str]
    class_ids: list[int] | None = None


def extract_stratified_indices(
    labels: np.ndarray | Sequence[int | str],
    n_per_class: int | None = None,
    total_n: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Extract deterministic stratified indices across classes."""
    rng = np.random.default_rng(seed)
    s = pd.Series(labels)
    unique_classes = s.unique()

    selected_indices: list[int] = []

    if n_per_class is not None:
        for cls in unique_classes:
            cls_idx = s[s == cls].index.to_numpy()
            if len(cls_idx) <= n_per_class:
                selected_indices.extend(cls_idx)
            else:
                chosen = rng.choice(cls_idx, size=n_per_class, replace=False)
                selected_indices.extend(chosen)
    elif total_n is not None:
        counts = s.value_counts()
        for _cls, count in counts.items():
            k = max(1, int(round(total_n * (count / len(s)))))
            cls_idx = s[s == _cls].index.to_numpy()
            if len(cls_idx) <= k:
                selected_indices.extend(cls_idx)
            else:
                chosen = rng.choice(cls_idx, size=k, replace=False)
                selected_indices.extend(chosen)
        selected_indices = selected_indices[:total_n]
    else:
        raise ValueError("Must specify either n_per_class or total_n")

    return np.array(selected_indices, dtype=np.int64)


def extract_nsl_kdd_samples(
    data_dir: Path | str = "data/nsl_kdd",
    seed: int = 42,
) -> ExplanationDatasetSample:
    """Extract background, SHAP, and LIME samples for NSL-KDD."""
    set_seed(seed)
    train_path = Path(data_dir) / "KDDTrain+.txt"
    test_path = Path(data_dir) / "KDDTest+.txt"

    ds = load_and_preprocess_nsl_kdd(train_path, test_path, remove_cross_split_duplicates=True)

    y_train_str = np.array([INT_TO_CLASS[i] for i in ds.y_train_multi])
    y_test_str = np.array([INT_TO_CLASS[i] for i in ds.y_test_multi])

    # 1. Background: 100 stratified TRAIN flows (seed 42)
    bg_idx = extract_stratified_indices(y_train_str, total_n=100, seed=seed)
    x_bg = np.array(ds.X_train[bg_idx], copy=True)
    y_bg = np.array(y_train_str[bg_idx], copy=True)

    # Free X_train memory before test extraction
    del ds.X_train, y_train_str
    gc.collect()

    # 2. SHAP sample: up to 200 per class from TEST split (all if fewer)
    shap_idx = extract_stratified_indices(y_test_str, n_per_class=200, seed=seed)
    shap_idx = np.sort(shap_idx)
    x_shap = np.array(ds.X_test[shap_idx], copy=True)
    y_shap = np.array(y_test_str[shap_idx], copy=True)

    # 3. LIME sample: first 40 flows per class of the SHAP sample
    lime_indices_list: list[int] = []
    shap_df = pd.DataFrame({"idx": shap_idx, "label": y_shap})
    for _cls, grp in shap_df.groupby("label", sort=False):
        chosen_shap_rows = grp.iloc[:40]["idx"].to_numpy()
        lime_indices_list.extend(chosen_shap_rows)

    lime_idx = np.sort(np.array(lime_indices_list, dtype=np.int64))
    x_lime = np.array(ds.X_test[lime_idx], copy=True)
    y_lime = np.array(y_test_str[lime_idx], copy=True)

    feature_names = list(ds.feature_names)
    del ds
    gc.collect()

    class_names = list(NSL_CLASS_NAMES)
    class_ids = list(range(len(NSL_CLASS_NAMES)))

    return ExplanationDatasetSample(
        x_background=x_bg,
        y_background=y_bg,
        bg_indices=bg_idx,
        x_shap=x_shap,
        y_shap=y_shap,
        shap_indices=shap_idx,
        x_lime=x_lime,
        y_lime=y_lime,
        lime_indices=lime_idx,
        feature_names=feature_names,
        class_names=class_names,
        class_ids=class_ids,
    )


def extract_cic_ids2017_samples(
    data_dir: Path | str = "data/cic_ids2017",
    seed: int = 42,
) -> ExplanationDatasetSample:
    """Extract background, SHAP, and LIME samples for CIC-IDS2017."""
    set_seed(seed)
    train_p = Path(data_dir) / "train.parquet"
    test_p = Path(data_dir) / "test.parquet"

    train_df = pd.read_parquet(train_p)
    feature_cols = [c for c in train_df.columns if c not in ["label", "original_label"]]
    class_names = list(CIC_ALL_CLASSES)
    class_ids = list(range(len(CIC_ALL_CLASSES)))

    y_train_str = train_df["label"].to_numpy()
    bg_idx = extract_stratified_indices(y_train_str, total_n=100, seed=seed)
    x_bg = np.array(train_df.iloc[bg_idx][feature_cols].to_numpy(dtype=np.float32), copy=True)
    y_bg = np.array(y_train_str[bg_idx], copy=True)

    # Free train_df before reading test_df
    del train_df, y_train_str
    gc.collect()

    test_df = pd.read_parquet(test_p)
    y_test_str = test_df["label"].to_numpy()

    # 2. SHAP sample: up to 200 per class from TEST split (all if fewer)
    shap_idx = extract_stratified_indices(y_test_str, n_per_class=200, seed=seed)
    shap_idx = np.sort(shap_idx)
    x_shap = np.array(test_df.iloc[shap_idx][feature_cols].to_numpy(dtype=np.float32), copy=True)
    y_shap = np.array(y_test_str[shap_idx], copy=True)

    # 3. LIME sample: first 40 flows per class of the SHAP sample
    lime_indices_list: list[int] = []
    shap_df = pd.DataFrame({"idx": shap_idx, "label": y_shap})
    for _cls, grp in shap_df.groupby("label", sort=False):
        chosen_shap_rows = grp.iloc[:40]["idx"].to_numpy()
        lime_indices_list.extend(chosen_shap_rows)

    lime_idx = np.sort(np.array(lime_indices_list, dtype=np.int64))
    x_lime = np.array(test_df.iloc[lime_idx][feature_cols].to_numpy(dtype=np.float32), copy=True)
    y_lime = np.array(y_test_str[lime_idx], copy=True)

    del test_df, y_test_str, shap_df
    gc.collect()

    return ExplanationDatasetSample(
        x_background=x_bg,
        y_background=y_bg,
        bg_indices=bg_idx,
        x_shap=x_shap,
        y_shap=y_shap,
        shap_indices=shap_idx,
        x_lime=x_lime,
        y_lime=y_lime,
        lime_indices=lime_idx,
        feature_names=feature_cols,
        class_names=class_names,
        class_ids=class_ids,
    )


def save_explanation_samples(
    sample: ExplanationDatasetSample,
    output_dir: Path | str,
    prefix: str,
    manifest_path: Path | str | None = "artifacts/manifest.json",
) -> dict[str, str]:
    """Save extracted samples to compressed .npz archives with manifest hashing."""
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    manifest_updates: dict[str, str] = {}

    c_ids = (
        np.array(sample.class_ids, dtype=np.int64)
        if sample.class_ids is not None
        else np.arange(len(sample.class_names), dtype=np.int64)
    )

    files = {
        f"{prefix}_background.npz": {
            "X": sample.x_background,
            "y": sample.y_background,
            "indices": sample.bg_indices,
            "feature_names": np.array(sample.feature_names),
            "class_names": np.array(sample.class_names),
            "class_ids": c_ids,
        },
        f"{prefix}_shap_sample.npz": {
            "X": sample.x_shap,
            "y": sample.y_shap,
            "indices": sample.shap_indices,
            "feature_names": np.array(sample.feature_names),
            "class_names": np.array(sample.class_names),
            "class_ids": c_ids,
        },
        f"{prefix}_lime_sample.npz": {
            "X": sample.x_lime,
            "y": sample.y_lime,
            "indices": sample.lime_indices,
            "feature_names": np.array(sample.feature_names),
            "class_names": np.array(sample.class_names),
            "class_ids": c_ids,
        },
    }

    for fname, payload in files.items():
        fpath = out_d / fname
        np.savez_compressed(fpath, **payload)
        sha256 = str(compute_file_sha256(fpath))
        rel_key = f"{out_d.name}/{fname}" if out_d.name else fname
        manifest_updates[rel_key] = sha256

    if manifest_path is not None:
        m_path = Path(manifest_path)
        manifest: dict[str, str] = {}
        if m_path.exists():
            try:
                with m_path.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}
        manifest.update(manifest_updates)
        with m_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest_updates
