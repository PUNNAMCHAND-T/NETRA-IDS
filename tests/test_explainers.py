"""Unit tests for SHAP explainer and visualization functions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ids.explain.shap_explainer import (
    TreeSHAPExplainer,
    plot_beeswarm,
    plot_global_summary_bar,
    plot_local_waterfall,
    plot_multiclass_vs_ova_comparison,
    save_shap_values,
)
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]


@pytest.fixture
def toy_data_and_model() -> (
    tuple[np.ndarray, np.ndarray, list[str], list[str], RandomForestClassifier]
):
    """Provide a small synthetic dataset and fitted Random Forest for fast testing."""
    rng = np.random.default_rng(42)
    n_samples = 40
    n_features = 8
    class_names = ["normal", "dos", "probe", "r2l", "u2r"]
    feature_names = [f"feat_{i}" for i in range(n_features)]

    x = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y = rng.integers(0, len(class_names), size=n_samples).astype(np.int64)

    rf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
    rf.fit(x, y)
    return x, y, feature_names, class_names, rf


def test_tree_shap_multiclass_shapes_and_additivity(
    toy_data_and_model: tuple[np.ndarray, np.ndarray, list[str], list[str], RandomForestClassifier],
) -> None:
    """Verify TreeSHAPExplainer shapes and efficiency/additivity property."""
    x, _, feature_names, _, rf = toy_data_and_model
    explainer = TreeSHAPExplainer(rf, feature_names)

    shap_vals = explainer.explain(x[:10])
    assert shap_vals.shape == (10, len(feature_names), len(rf.classes_))

    base_vals = explainer.get_expected_value()
    assert base_vals.shape == (len(rf.classes_),)

    # Verify additivity
    assert explainer.verify_additivity(x[:10], shap_vals)


def test_shap_figure_generation_and_saving(
    toy_data_and_model: tuple[np.ndarray, np.ndarray, list[str], list[str], RandomForestClassifier],
    tmp_path: Path,
) -> None:
    """Verify that plotting utilities generate valid PNG files without error."""
    x, _, feature_names, class_names, rf = toy_data_and_model
    explainer = TreeSHAPExplainer(rf, feature_names)
    shap_vals = explainer.explain(x[:20])

    # 1. Global summary bar
    summary_p = tmp_path / "summary.png"
    plot_global_summary_bar(shap_vals, feature_names, class_names, summary_p)
    assert summary_p.exists()
    assert summary_p.stat().st_size > 0

    # 2. Beeswarm plot for single class
    beeswarm_p = tmp_path / "beeswarm.png"
    plot_beeswarm(shap_vals[:, :, 0], x[:20], feature_names, beeswarm_p)
    assert beeswarm_p.exists()
    assert beeswarm_p.stat().st_size > 0

    # 3. Local waterfall plot
    waterfall_p = tmp_path / "waterfall.png"
    plot_local_waterfall(
        sample_shap=shap_vals[0, :, 0],
        base_value=float(explainer.get_expected_value()[0]),
        sample_features=x[0],
        feature_names=feature_names,
        out_path=waterfall_p,
    )
    assert waterfall_p.exists()
    assert waterfall_p.stat().st_size > 0

    # 4. Multiclass vs OVA comparison plot
    comp_p = tmp_path / "comparison.png"
    plot_multiclass_vs_ova_comparison(
        multi_shap_class=shap_vals[:, :, 1],
        ova_shap_class=shap_vals[:, :, 1] * 1.2,
        feature_names=feature_names,
        class_name="dos",
        out_path=comp_p,
    )
    assert comp_p.exists()
    assert comp_p.stat().st_size > 0

    # 5. Save raw SHAP values to .npz with manifest
    manifest_p = tmp_path / "manifest.json"
    npz_p = tmp_path / "shap.npz"
    sha = save_shap_values(
        npz_p,
        shap_vals,
        feature_names,
        explainer.get_expected_value(),
        manifest_path=manifest_p,
    )
    assert npz_p.exists()
    assert len(sha) == 64
