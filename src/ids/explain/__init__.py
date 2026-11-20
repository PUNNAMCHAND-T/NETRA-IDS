"""Explainability modules for NETRA-IDS: SHAP and LIME."""

from ids.explain.shap_explainer import (
    TreeSHAPExplainer,
    plot_beeswarm,
    plot_global_summary_bar,
    plot_local_waterfall,
    plot_multiclass_vs_ova_comparison,
    save_shap_values,
)

__all__ = [
    "TreeSHAPExplainer",
    "plot_beeswarm",
    "plot_global_summary_bar",
    "plot_local_waterfall",
    "plot_multiclass_vs_ova_comparison",
    "save_shap_values",
]
