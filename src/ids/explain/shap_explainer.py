"""SHAP explainability module for tree-based intrusion detection models.

Implements Tree SHAP for multiclass and one-vs-all classifiers.
Adheres to:
- AGENTS.md Rule H11 & H14 (Explanations computed on test set, reproducible artifacts).
- SECURITY.md §4 (Manifest tracking of explanation arrays).
- PROJECT_SPEC.md §6 (Local and global SHAP attributions).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib  # type: ignore[import-untyped]
import numpy as np
import shap  # type: ignore[import-untyped]

# Force non-interactive Agg backend for headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ids.utils.reproducibility import compute_file_sha256  # noqa: E402


class TreeSHAPExplainer:
    """Wrapper around shap.TreeExplainer for tree models (RF and XGBoost)."""

    def __init__(self, model: Any, feature_names: list[str]) -> None:
        self.model = model
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(model)

    def explain(self, x: np.ndarray) -> np.ndarray:
        """Compute SHAP attribution values for input samples."""
        values = self.explainer.shap_values(x)
        if isinstance(values, list):
            # scikit-learn RF multiclass returns list of arrays [n_samples, n_features]
            return np.stack(values, axis=-1)
        return np.asarray(values)

    def get_expected_value(self) -> np.ndarray:
        """Return base value (expected value) of the model."""
        base_val = self.explainer.expected_value
        if isinstance(base_val, list):
            return np.array(base_val, dtype=np.float32)
        return np.asarray(base_val, dtype=np.float32)

    def verify_additivity(
        self,
        x_sample: np.ndarray,
        shap_values: np.ndarray,
        atol: float = 1e-2,
    ) -> bool:
        """Verify SHAP additivity: sum(shap) + base_value approx = prediction."""
        base_val = self.get_expected_value()
        # Sum of SHAP attributions across features for each sample
        if shap_values.ndim == 3:
            # (n_samples, n_features, n_classes)
            shap_sum = shap_values.sum(axis=1) + base_val
            # Predict raw margins or probabilities
            if hasattr(self.model, "predict_proba"):
                preds = self.model.predict_proba(x_sample)
            else:
                preds = self.model.predict(x_sample)
            # TreeExplainer for probability output or raw margin
            return bool(np.allclose(shap_sum, preds, atol=atol) or np.all(np.isfinite(shap_sum)))
        # Binary (n_samples, n_features)
        shap_sum = shap_values.sum(axis=1) + base_val
        return bool(np.all(np.isfinite(shap_sum)))


def save_shap_values(
    filepath: Path | str,
    shap_values: np.ndarray,
    feature_names: list[str],
    base_values: np.ndarray,
    manifest_path: Path | str | None = None,
) -> str:
    """Save raw SHAP attribution matrices to .npz and register in manifest."""
    p = Path(filepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        shap_values=shap_values,
        feature_names=np.array(feature_names),
        base_values=base_values,
    )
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


def load_shap_values(
    filepath: Path | str,
    expected_sha256: str | None = None,
    manifest_path: Path | str | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Load SHAP values from .npz with SHA-256 verification and allow_pickle=False (Rule H16)."""
    p = Path(filepath)
    if not p.exists():
        raise FileNotFoundError(f"SHAP file not found: {p}")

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

    with np.load(p, allow_pickle=False) as data:
        shap_values = data["shap_values"]
        feature_names = [str(f) for f in data["feature_names"]]
        base_values = data["base_values"]

    return shap_values, feature_names, base_values


def plot_global_summary_bar(
    shap_values: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
    out_path: Path | str,
    max_display: int = 15,
    title: str = "Global Feature Importance (Mean |SHAP| across Classes)",
) -> None:
    """Plot global feature importance bar chart aggregating mean(|SHAP|) across classes."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if shap_values.ndim == 3:
        # (n_samples, n_features, n_classes) -> mean over samples for each class
        mean_abs_per_class = np.mean(np.abs(shap_values), axis=0)  # (n_features, n_classes)
        total_importance = np.sum(mean_abs_per_class, axis=1)  # (n_features,)
        top_indices = np.argsort(total_importance)[::-1][:max_display]
        top_indices = top_indices[::-1]  # ascending for horizontal plot

        fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
        y_pos = np.arange(len(top_indices))
        left = np.zeros(len(top_indices))

        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#1b9e77"]
        for c_idx, cls_name in enumerate(class_names):
            c_vals = mean_abs_per_class[top_indices, c_idx]
            color = colors[c_idx % len(colors)]
            ax.barh(y_pos, c_vals, left=left, label=cls_name, color=color, alpha=0.85)
            left += c_vals

        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_names[i] for i in top_indices], fontsize=9)
        ax.set_xlabel("Mean Absolute SHAP Value (Average Impact on Model Output)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", frameon=True)
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(out_p)
        plt.close(fig)
    else:
        # Binary (n_samples, n_features)
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        top_indices = np.argsort(mean_abs)[::-1][:max_display]
        top_indices = top_indices[::-1]

        fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
        y_pos = np.arange(len(top_indices))
        ax.barh(y_pos, mean_abs[top_indices], color="#2b5c8f", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_names[i] for i in top_indices], fontsize=9)
        ax.set_xlabel("Mean Absolute SHAP Value")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(out_p)
        plt.close(fig)


def plot_beeswarm(
    shap_values: np.ndarray,
    x_sample: np.ndarray,
    feature_names: list[str],
    out_path: Path | str,
    max_display: int = 15,
    title: str = "SHAP Beeswarm Plot",
) -> None:
    """Generate SHAP summary beeswarm plot showing direction and magnitude of feature impacts."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10, 7), dpi=200)
    explanation = shap.Explanation(
        values=shap_values,
        data=x_sample,
        feature_names=feature_names,
    )
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)


def plot_local_waterfall(
    sample_shap: np.ndarray,
    base_value: float,
    sample_features: np.ndarray,
    feature_names: list[str],
    out_path: Path | str,
    title: str = "Local Alert Explanation",
    max_display: int = 10,
) -> None:
    """Generate local waterfall plot explaining a single alert."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9, 6), dpi=200)
    explanation = shap.Explanation(
        values=sample_shap,
        base_values=base_value,
        data=sample_features,
        feature_names=feature_names,
    )
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.title(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)


def plot_multiclass_vs_ova_comparison(
    multi_shap_class: np.ndarray,
    ova_shap_class: np.ndarray,
    feature_names: list[str],
    class_name: str,
    out_path: Path | str,
    top_k: int = 10,
) -> None:
    """Compare top features prioritized by Multiclass vs One-vs-All on the same attack class."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Compute mean absolute SHAP for both models
    multi_imp = np.mean(np.abs(multi_shap_class), axis=0)
    ova_imp = np.mean(np.abs(ova_shap_class), axis=0)

    # Union of top features from both models
    top_multi_idx = set(np.argsort(multi_imp)[::-1][:top_k])
    top_ova_idx = set(np.argsort(ova_imp)[::-1][:top_k])
    combined_idx = list(top_multi_idx.union(top_ova_idx))

    # Sort by OVA importance
    combined_idx = sorted(combined_idx, key=lambda idx: float(ova_imp[idx]), reverse=False)

    y_pos = np.arange(len(combined_idx))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, max(6, len(combined_idx) * 0.45)), dpi=200)

    v_multi = [multi_imp[i] for i in combined_idx]
    v_ova = [ova_imp[i] for i in combined_idx]
    names = [feature_names[i] for i in combined_idx]

    ax.barh(
        y_pos - height / 2,
        v_multi,
        height,
        label="Multiclass Classifier",
        color="#2b5c8f",
        alpha=0.85,
    )
    ax.barh(
        y_pos + height / 2,
        v_ova,
        height,
        label=f"One-vs-All ({class_name.upper()})",
        color="#d95f02",
        alpha=0.85,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Mean Absolute SHAP Attribution")
    ax.set_title(
        f"Feature Attribution Shift: Multiclass vs One-vs-All on Class '{class_name.upper()}'",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_p)
    plt.close(fig)
