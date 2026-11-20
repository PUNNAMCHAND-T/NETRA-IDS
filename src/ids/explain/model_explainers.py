"""Unified model explainers for SHAP and LIME across trees, neural nets, and linear SVMs.

Adheres to:
- AGENTS.md Rule H11, H14, H16.
- Phase 3 Specification (PART B):
  - Explained function per model:
    - RF, XGBoost, DNN: probability of the PREDICTED class (or margin for XGB TreeExplainer).
    - For One-vs-All ensembles: binary model of the predicted class.
    - Linear SVM: decision score of the predicted class.
  - TreeExplainer (path-dependent mode).
  - LinearExplainer with background mean exact attribution verification: w * (x - mean).
  - DeepExplainer for PyTorch DNN with Softmax/Sigmoid.
  - LIME with LimeTabularExplainer, discretize_continuous=False, regression on SVM decision score.
  - Additivity reporting: max, median, share above tolerance.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import lime.lime_tabular  # type: ignore[import-untyped]
import numpy as np
import shap  # type: ignore[import-untyped]
import torch
from ids.models.dnn import DNNClassifier
from ids.models.svm import LinearSVMModel


@dataclass
class ExplanationResult:
    """Standardized output container for a batch of explanations."""

    attributions: np.ndarray  # shape: (n_samples, n_features) for PREDICTED class
    base_values: np.ndarray  # shape: (n_samples,) base values for PREDICTED class
    predicted_classes: np.ndarray  # shape: (n_samples,) predicted class labels or ints
    predicted_scores: np.ndarray  # shape: (n_samples,) predicted probability / decision score
    additivity_max: float
    additivity_median: float
    share_above_tolerance: float
    runtime_seconds: float
    seconds_per_flow: float


# ---------------------------------------------------------------------------
# 1. Tree Explainers (Random Forest & XGBoost)
# ---------------------------------------------------------------------------


class TreeModelExplainer:
    """TreeSHAP explainer for Random Forest and XGBoost in multiclass and OVA configurations."""

    def __init__(
        self,
        model: Any,
        model_type: str,  # 'rf' or 'xgb'
        is_ova: bool = False,
        ova_models: dict[str | int, Any] | None = None,
        class_names: list[str] | None = None,
        class_ids: list[int] | None = None,
    ) -> None:
        self.model = model
        self.model_type = model_type.lower()
        self.is_ova = is_ova
        self.ova_models = ova_models or {}
        self.class_names = class_names or []
        self.class_ids = (
            class_ids
            if class_ids is not None
            else (list(range(len(self.class_names))) if self.class_names else None)
        )
        if self.class_names and self.class_ids and len(self.class_names) != len(self.class_ids):
            msg = (
                f"Class names count ({len(self.class_names)}) does not match "
                f"class IDs count ({len(self.class_ids)})"
            )
            raise ValueError(msg)

        if not is_ova:
            self.explainer = shap.TreeExplainer(model)
        else:
            self.ova_explainers = {k: shap.TreeExplainer(m) for k, m in self.ova_models.items()}

    def explain(
        self,
        x_data: np.ndarray,
        predicted_classes: np.ndarray,
        tolerance: float = 1e-3,
    ) -> ExplanationResult:
        """Compute path-dependent TreeSHAP explanations for the predicted class."""
        t0 = time.time()
        n_samples, n_features = x_data.shape
        attributions = np.zeros((n_samples, n_features), dtype=np.float32)
        base_values = np.zeros(n_samples, dtype=np.float32)
        predicted_scores = np.zeros(n_samples, dtype=np.float32)
        additivity_diffs = np.zeros(n_samples, dtype=np.float32)

        if not self.is_ova:
            shap_vals = self.explainer.shap_values(x_data)
            expected_vals = self.explainer.expected_value

            if self.model_type == "rf":
                scores_all = self.model.predict_proba(x_data)
            else:
                scores_all = self.model.predict(x_data, output_margin=True)

            if scores_all.ndim == 1:
                scores_all = np.vstack([-scores_all, scores_all]).T

            if (
                isinstance(shap_vals, np.ndarray)
                and shap_vals.ndim == 2
                and len(self.class_names) == 2
            ):
                shap_vals = np.stack([-shap_vals, shap_vals], axis=-1)

            for i in range(n_samples):
                pred_c = predicted_classes[i]
                if isinstance(pred_c, int | np.integer):
                    c_idx = int(pred_c)
                else:
                    c_idx = self.class_names.index(str(pred_c))

                if isinstance(shap_vals, list):
                    phi = shap_vals[c_idx][i]
                elif shap_vals.ndim == 3:
                    phi = shap_vals[i, :, c_idx]
                else:
                    phi = shap_vals[i]

                if hasattr(expected_vals, "__len__"):
                    base = float(expected_vals[c_idx])
                elif c_idx == 0 and len(self.class_names) == 2:
                    base = -float(expected_vals)
                else:
                    base = float(expected_vals)

                score = float(scores_all[i, c_idx])

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))

        else:
            for i in range(n_samples):
                pred_c = predicted_classes[i]
                c_key = pred_c if pred_c in self.ova_models else self.class_names[pred_c]
                bin_model = self.ova_models[c_key]
                bin_explainer = self.ova_explainers[c_key]

                row = x_data[i : i + 1]
                phi_row = bin_explainer.shap_values(row)
                exp_val = bin_explainer.expected_value

                if self.model_type == "rf":
                    score = float(bin_model.predict_proba(row)[0, 1])
                    if isinstance(phi_row, list):
                        phi = phi_row[1][0]
                    elif isinstance(phi_row, np.ndarray) and phi_row.ndim == 3:
                        phi = phi_row[0, :, 1]
                    else:
                        phi = phi_row[0]

                    base = float(exp_val[1]) if hasattr(exp_val, "__len__") else float(exp_val)
                else:
                    score = float(bin_model.predict(row, output_margin=True)[0])
                    phi = phi_row[0] if phi_row.ndim == 2 else phi_row
                    base = float(exp_val[0]) if hasattr(exp_val, "__len__") else float(exp_val)

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))

        runtime = time.time() - t0
        sec_per_flow = runtime / max(1, n_samples)
        share_above = float(np.mean(additivity_diffs > tolerance))

        return ExplanationResult(
            attributions=attributions,
            base_values=base_values,
            predicted_classes=predicted_classes,
            predicted_scores=predicted_scores,
            additivity_max=float(np.max(additivity_diffs)),
            additivity_median=float(np.median(additivity_diffs)),
            share_above_tolerance=share_above,
            runtime_seconds=runtime,
            seconds_per_flow=sec_per_flow,
        )


# ---------------------------------------------------------------------------
# 2. Linear SVM Explainer (Exact Known-Answer & LinearExplainer)
# ---------------------------------------------------------------------------


class LinearSVMExplainer:
    """Exact known-answer and shap.LinearExplainer for Linear SVM variants."""

    def __init__(
        self,
        model: LinearSVMModel | Any,
        background: np.ndarray,
        is_ova: bool = False,
        ova_models: dict[str | int, Any] | None = None,
        class_names: list[str] | None = None,
        class_ids: list[int] | None = None,
    ) -> None:
        self.model = model
        self.background = background
        self.bg_mean = np.mean(background, axis=0)
        self.is_ova = is_ova
        self.ova_models = ova_models or {}
        self.class_names = class_names or []
        self.class_ids = (
            class_ids
            if class_ids is not None
            else (list(range(len(self.class_names))) if self.class_names else None)
        )
        if self.class_names and self.class_ids and len(self.class_names) != len(self.class_ids):
            msg = (
                f"Class names count ({len(self.class_names)}) does not match "
                f"class IDs count ({len(self.class_ids)})"
            )
            raise ValueError(msg)

        if not is_ova:
            coef = getattr(model, "coef_", None)
            intercept = getattr(model, "intercept_", None)
            if coef is None:
                coef = model.model.coef_
                intercept = model.model.intercept_
            self.coef = coef
            self.intercept = intercept
            self.explainer = shap.LinearExplainer((coef, intercept), background)
        else:
            self.ova_explainers = {}
            for k, m in self.ova_models.items():
                c = getattr(m, "coef_", None)
                if c is None:
                    c = m.model.coef_
                    intercept_m = m.model.intercept_
                else:
                    intercept_m = m.intercept_
                self.ova_explainers[k] = shap.LinearExplainer((c, intercept_m), background)

    def explain(
        self,
        x_data: np.ndarray,
        predicted_classes: np.ndarray,
        tolerance: float = 1e-4,
    ) -> tuple[ExplanationResult, float]:
        """Compute exact LinearSHAP explanations and check known-answer diff."""
        t0 = time.time()
        n_samples, n_features = x_data.shape
        attributions = np.zeros((n_samples, n_features), dtype=np.float32)
        base_values = np.zeros(n_samples, dtype=np.float32)
        predicted_scores = np.zeros(n_samples, dtype=np.float32)
        additivity_diffs = np.zeros(n_samples, dtype=np.float32)
        exact_formula_diffs = np.zeros(n_samples, dtype=np.float32)

        if not self.is_ova:
            shap_vals = self.explainer.shap_values(x_data)
            exp_vals = self.explainer.expected_value
            scores_all = self.model.decision_function(x_data)
            if scores_all.ndim == 1:
                scores_all = np.vstack([-scores_all, scores_all]).T

            for i in range(n_samples):
                pred_c = predicted_classes[i]
                if isinstance(pred_c, int | np.integer):
                    c_idx = int(pred_c)
                else:
                    c_idx = self.class_names.index(str(pred_c))
                if self.coef.shape[0] == 1 and len(self.class_names) == 2:
                    w = self.coef[0] if c_idx == 1 else -self.coef[0]
                    if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                        phi_raw = shap_vals[i, :, 0] if c_idx == 1 else -shap_vals[i, :, 0]
                    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 2:
                        phi_raw = shap_vals[i] if c_idx == 1 else -shap_vals[i]
                    elif isinstance(shap_vals, list):
                        phi_raw = shap_vals[c_idx][i]
                    else:
                        phi_raw = shap_vals[i] if c_idx == 1 else -shap_vals[i]
                    val = float(np.squeeze(exp_vals))
                    base = val if c_idx == 1 else -val
                else:
                    w = self.coef[c_idx]
                    if isinstance(shap_vals, list):
                        phi_raw = shap_vals[c_idx][i]
                    elif shap_vals.ndim == 3:
                        phi_raw = shap_vals[i, :, c_idx]
                    else:
                        phi_raw = shap_vals[i]
                    base = (
                        float(np.squeeze(exp_vals[c_idx]))
                        if hasattr(exp_vals, "__len__")
                        else float(exp_vals)
                    )

                phi = np.asarray(np.squeeze(phi_raw), dtype=np.float32)
                exact_phi = np.asarray(np.squeeze(w * (x_data[i] - self.bg_mean)), dtype=np.float32)
                score = float(scores_all[i, c_idx])

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))
                exact_formula_diffs[i] = float(np.max(np.abs(phi - exact_phi)))

        else:
            for i in range(n_samples):
                pred_c = predicted_classes[i]
                c_key = pred_c if pred_c in self.ova_models else self.class_names[pred_c]
                m = self.ova_models[c_key]
                exp_bin = self.ova_explainers[c_key]
                w = getattr(m, "coef_", None)
                if w is None:
                    w = m.model.coef_
                w_vec = w[0] if w.ndim > 1 else w

                exact_phi = np.asarray(w_vec * (x_data[i] - self.bg_mean)).ravel()
                row = x_data[i : i + 1]
                phi_row = exp_bin.shap_values(row)
                phi = np.asarray(np.squeeze(phi_row), dtype=np.float32)
                base = float(np.squeeze(exp_bin.expected_value))
                score = float(m.decision_function(row)[0])

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))
                exact_formula_diffs[i] = float(np.max(np.abs(phi - exact_phi)))

        runtime = time.time() - t0
        sec_per_flow = runtime / max(1, n_samples)
        share_above = float(np.mean(additivity_diffs > tolerance))
        max_exact_diff = float(np.max(exact_formula_diffs))

        res = ExplanationResult(
            attributions=attributions,
            base_values=base_values,
            predicted_classes=predicted_classes,
            predicted_scores=predicted_scores,
            additivity_max=float(np.max(additivity_diffs)),
            additivity_median=float(np.median(additivity_diffs)),
            share_above_tolerance=share_above,
            runtime_seconds=runtime,
            seconds_per_flow=sec_per_flow,
        )
        return res, max_exact_diff


# ---------------------------------------------------------------------------
# 3. DNN DeepExplainer (PyTorch MLP with Softmax / Sigmoid)
# ---------------------------------------------------------------------------


class DNNModelExplainer:
    """DeepExplainer for PyTorch DNN models with probability output."""

    def __init__(
        self,
        classifier: DNNClassifier,
        background: np.ndarray,
        is_ova: bool = False,
        ova_models: dict[str | int, DNNClassifier] | None = None,
        class_names: list[str] | None = None,
        class_ids: list[int] | None = None,
    ) -> None:
        self.classifier = classifier
        self.background_tensor = torch.tensor(background, dtype=torch.float32)
        self.is_ova = is_ova
        self.ova_models = ova_models or {}
        self.class_names = class_names or []
        self.class_ids = (
            class_ids
            if class_ids is not None
            else (list(range(len(self.class_names))) if self.class_names else None)
        )
        if self.class_names and self.class_ids and len(self.class_names) != len(self.class_ids):
            msg = (
                f"Class names count ({len(self.class_names)}) does not match "
                f"class IDs count ({len(self.class_ids)})"
            )
            raise ValueError(msg)

        if not is_ova:
            self.classifier.model.eval()
            self.prob_model = self._make_prob_wrapper(
                self.classifier.model, self.classifier.num_classes
            )
            self.explainer = shap.DeepExplainer(self.prob_model, self.background_tensor)
            with torch.no_grad():
                self.expected_values = self.prob_model(self.background_tensor).numpy().mean(axis=0)
        else:
            self.ova_prob_models = {}
            self.ova_explainers = {}
            self.ova_expected_values = {}
            for k, dnn_m in self.ova_models.items():
                dnn_m.model.eval()
                wrapper = self._make_prob_wrapper(dnn_m.model, dnn_m.num_classes)
                self.ova_prob_models[k] = wrapper
                self.ova_explainers[k] = shap.DeepExplainer(wrapper, self.background_tensor)
                with torch.no_grad():
                    if dnn_m.num_classes == 1:
                        mean_val = wrapper(self.background_tensor).numpy().mean()
                    else:
                        mean_val = wrapper(self.background_tensor)[:, 1].numpy().mean()
                    self.ova_expected_values[k] = float(mean_val)

    @staticmethod
    def _make_prob_wrapper(model: torch.nn.Module, num_classes: int) -> torch.nn.Module:
        class Wrapper(torch.nn.Module):
            def __init__(self, m: torch.nn.Module, n_cls: int):
                super().__init__()
                self.m = m
                self.n_cls = n_cls
                self.act = torch.nn.Sigmoid() if n_cls == 1 else torch.nn.Softmax(dim=-1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.m(x)
                res: torch.Tensor = self.act(out)
                return res

        return Wrapper(model, num_classes)

    def explain(
        self,
        x_data: np.ndarray,
        predicted_classes: np.ndarray,
        tolerance: float = 1e-4,
    ) -> ExplanationResult:
        """Compute DeepSHAP explanations for predicted class probability."""
        t0 = time.time()
        n_samples, n_features = x_data.shape
        attributions = np.zeros((n_samples, n_features), dtype=np.float32)
        base_values = np.zeros(n_samples, dtype=np.float32)
        predicted_scores = np.zeros(n_samples, dtype=np.float32)
        additivity_diffs = np.zeros(n_samples, dtype=np.float32)

        x_tensor = torch.tensor(x_data, dtype=torch.float32)

        if not self.is_ova:
            shap_vals = self.explainer.shap_values(x_tensor)
            with torch.no_grad():
                scores_all = self.prob_model(x_tensor).numpy()

            for i in range(n_samples):
                pred_c = predicted_classes[i]
                if isinstance(pred_c, int | np.integer):
                    c_idx = int(pred_c)
                else:
                    c_idx = self.class_names.index(str(pred_c))
                phi = shap_vals[i, :, c_idx]
                base = float(self.expected_values[c_idx])
                score = float(scores_all[i, c_idx])

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))

        else:
            for i in range(n_samples):
                pred_c = predicted_classes[i]
                c_key = pred_c if pred_c in self.ova_models else self.class_names[pred_c]
                exp_bin = self.ova_explainers[c_key]
                wrapper = self.ova_prob_models[c_key]
                dnn_m = self.ova_models[c_key]

                row_tensor = x_tensor[i : i + 1]
                phi_row = exp_bin.shap_values(row_tensor)
                if dnn_m.num_classes == 1:
                    phi = np.squeeze(phi_row)
                    with torch.no_grad():
                        score = float(wrapper(row_tensor).numpy().ravel()[0])
                else:
                    if isinstance(phi_row, list):
                        phi = phi_row[1][0]
                    elif isinstance(phi_row, np.ndarray) and phi_row.ndim == 3:
                        phi = phi_row[0, :, 1]
                    else:
                        phi = phi_row[0]
                    with torch.no_grad():
                        score = float(wrapper(row_tensor)[:, 1].numpy().ravel()[0])

                base = self.ova_expected_values[c_key]

                attributions[i] = phi
                base_values[i] = base
                predicted_scores[i] = score
                additivity_diffs[i] = abs(float(phi.sum() + base - score))

        runtime = time.time() - t0
        sec_per_flow = runtime / max(1, n_samples)
        share_above = float(np.mean(additivity_diffs > tolerance))

        return ExplanationResult(
            attributions=attributions,
            base_values=base_values,
            predicted_classes=predicted_classes,
            predicted_scores=predicted_scores,
            additivity_max=float(np.max(additivity_diffs)),
            additivity_median=float(np.median(additivity_diffs)),
            share_above_tolerance=share_above,
            runtime_seconds=runtime,
            seconds_per_flow=sec_per_flow,
        )


# ---------------------------------------------------------------------------
# 4. LIME Explainer (Regression for SVM, Classification for Probabilities)
# ---------------------------------------------------------------------------


class LIMEExplainer:
    """LIME tabular explainer with continuous features (discretize_continuous=False)."""

    def __init__(
        self,
        training_data: np.ndarray,
        feature_names: list[str],
        class_names: list[str],
        predict_fn: Callable[[np.ndarray], np.ndarray],
        mode: str = "classification",  # 'classification' or 'regression'
        num_samples: int = 2000,
        random_state: int = 42,
        class_ids: list[int] | None = None,
    ) -> None:
        self.training_data = training_data
        self.feature_names = feature_names
        self.class_names = class_names
        self.class_ids = (
            class_ids
            if class_ids is not None
            else (list(range(len(self.class_names))) if self.class_names else None)
        )
        if self.class_names and self.class_ids and len(self.class_names) != len(self.class_ids):
            msg = (
                f"Class names count ({len(self.class_names)}) does not match "
                f"class IDs count ({len(self.class_ids)})"
            )
            raise ValueError(msg)
        self.predict_fn = predict_fn
        self.mode = mode
        self.num_samples = num_samples
        self.random_state = random_state

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=class_names,
            mode=mode,
            discretize_continuous=False,
            random_state=random_state,
        )

    def explain(
        self,
        x_data: np.ndarray,
        predicted_classes: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Compute LIME attributions for predicted class across samples."""
        t0 = time.time()
        n_samples, n_features = x_data.shape
        attributions = np.zeros((n_samples, n_features), dtype=np.float32)

        feat_idx_map = {name: i for i, name in enumerate(self.feature_names)}

        for i in range(n_samples):
            pred_c = predicted_classes[i]
            if isinstance(pred_c, int | np.integer):
                c_idx = int(pred_c)
            else:
                c_idx = self.class_names.index(str(pred_c))

            if self.mode == "regression":

                def eval_fn(x_arr: np.ndarray, c: int = c_idx) -> np.ndarray:
                    res = self.predict_fn(x_arr)
                    if res.ndim > 1:
                        return res[:, c].ravel()
                    return res.ravel()

                exp = self.explainer.explain_instance(
                    x_data[i],
                    eval_fn,
                    num_features=n_features,
                    num_samples=self.num_samples,
                )
                as_map = exp.as_map()
                label_key = 1 if 1 in as_map else (0 if 0 in as_map else None)
                if label_key is not None:
                    for f_idx, weight in as_map[label_key]:
                        attributions[i, f_idx] = weight
                else:
                    for f_name, weight in exp.as_list():
                        if f_name in feat_idx_map:
                            attributions[i, feat_idx_map[f_name]] = weight
            else:
                target = (c_idx,)
                exp = self.explainer.explain_instance(
                    x_data[i],
                    self.predict_fn,
                    labels=target,
                    num_features=n_features,
                    num_samples=self.num_samples,
                )
                as_map = exp.as_map()
                if c_idx in as_map:
                    for f_idx, weight in as_map[c_idx]:
                        attributions[i, f_idx] = weight
                else:
                    for f_name, weight in exp.as_list(label=c_idx):
                        if f_name in feat_idx_map:
                            attributions[i, feat_idx_map[f_name]] = weight

        runtime = time.time() - t0
        sec_per_flow = runtime / max(1, n_samples)
        return attributions, runtime, sec_per_flow
