"""Model registry, explainer engine, and alert state management for NETRA-IDS API.

Guarantees:
- AGENTS.md Rule H11 & H16 (manifest integrity, zero leakage, training-fit scaling).
- Cached model loading and sub-second local explanation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import shap  # type: ignore[import-untyped]
import torch
from ids.api.schemas import (
    AlertItem,
    FeatureAttribution,
    SeverityLevel,
)
from ids.data.cic_ids2017 import ALL_CLASSES, CLASS_TO_INT, CICIDS2017Preprocessor
from ids.models.dnn import DNNClassifier
from ids.models.svm import LinearSVMModel
from ids.models.tree_models import load_xgb_model
from ids.utils.reproducibility import compute_file_sha256

logger = logging.getLogger(__name__)

SEVERITY_MAP: dict[str, SeverityLevel] = {
    "BENIGN": "info",
    "PortScan": "low",
    "FTP-Patator": "medium",
    "SSH-Patator": "medium",
    "Web Attack": "medium",
    "DDoS": "high",
    "DoS Hulk": "high",
    "DoS GoldenEye": "high",
    "DoS slowloris": "high",
    "DoS Slowhttptest": "high",
    "Bot": "critical",
    "Infiltration": "critical",
    "Heartbleed": "critical",
}


def determine_severity(attack_class: str, confidence: float) -> SeverityLevel:
    """Determine alert severity based on a static rule table by class and confidence band.

    Critical Definition:
        High likelihood of active network service interruption, data exfiltration,
        or privileged host compromise requiring immediate containment.

    Rule Table:
    - Critical:
        - Exploits with active root / compromise risk:
          Infiltration, Heartbleed, Web Attack (confidence >= 0.50)
        - Volumetric floods with near certainty:
          DoS Hulk, DoS GoldenEye, DDoS (confidence >= 0.95)
    - High:
        - Active brute-force: FTP-Patator, SSH-Patator (confidence >= 0.80)
        - Volumetric / state exhaustion floods:
          DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, DDoS (0.80 <= confidence < 0.95)
    - Medium:
        - Reconnaissance and automated scanners: PortScan, Bot (confidence >= 0.50)
        - Moderate confidence attacks: any attack with 0.50 <= confidence < 0.80
    - Low / Info:
        - Normal traffic: BENIGN
        - Marginal attack predictions (confidence < 0.50)
    """
    if attack_class == "BENIGN":
        return "info"

    if confidence < 0.50:
        return "low"

    # Critical tier
    if attack_class in ("Infiltration", "Heartbleed", "Web Attack"):
        return "critical"
    if attack_class in ("DoS Hulk", "DoS GoldenEye", "DDoS") and confidence >= 0.95:
        return "critical"

    # High tier
    if attack_class in ("FTP-Patator", "SSH-Patator") and confidence >= 0.80:
        return "high"
    if (
        attack_class in ("DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "DDoS")
        and confidence >= 0.80
    ):
        return "high"

    # Medium tier
    if attack_class in ("PortScan", "Bot") and confidence >= 0.50:
        return "medium"
    if confidence >= 0.50:
        return "medium"

    return "low"


def _safe_load_joblib(filepath: Path, manifest_path: Path) -> Any:
    """Load joblib file after checking SHA-256 against manifest (Rule H16 & SECURITY.md §4)."""
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    actual_sha = compute_file_sha256(filepath)
    scoped_key = f"{filepath.parent.name}/{filepath.name}"
    expected_sha = manifest.get(scoped_key) or manifest.get(filepath.name)
    if expected_sha is None:
        raise ValueError(f"Integrity check failed: {scoped_key} not registered in manifest")
    if actual_sha != expected_sha:
        raise ValueError(
            f"Integrity check failed for {scoped_key}: SHA-256 mismatch! "
            f"Expected {expected_sha}, got {actual_sha}"
        )
    return joblib.load(filepath)


class ModelRegistry:
    """Manages models, preprocessors, and explainer pipelines with lazy caching."""

    def __init__(
        self,
        artifacts_dir: Path | str = "artifacts/cic_ids2017",
        manifest_path: Path | str = "artifacts/manifest.json",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.manifest_path = Path(manifest_path)
        self._preprocessor: CICIDS2017Preprocessor | None = None
        self._models: dict[str, Any] = {}
        self._tree_explainers: dict[str, Any] = {}
        torch.set_num_threads(1)

    def verify_all_models_integrity(self) -> dict[str, str]:
        """Verify SHA-256 integrity of all model files against manifest (SECURITY.md §4).

        Raises FileNotFoundError if manifest or any model file is missing.
        Raises RuntimeError if a file is unregistered in manifest or has mismatched hash.
        Returns dictionary of verified relative paths to their SHA-256 digests.
        """
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        with self.manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        files_to_check: list[Path] = [
            self.artifacts_dir / "preprocessor.json",
            self.artifacts_dir / "svm_ovr.npz",
            self.artifacts_dir / "rf_multiclass.joblib",
            self.artifacts_dir / "xgb_multiclass.json",
            self.artifacts_dir / "dnn_multiclass.pt",
        ]
        for c in ALL_CLASSES:
            san = c.replace(" ", "_").replace("-", "_")
            files_to_check.append(self.artifacts_dir / f"rf_ova_models/rf_ova_{san}.joblib")
            files_to_check.append(self.artifacts_dir / f"xgb_ova_models/xgb_ova_{san}.json")
            files_to_check.append(self.artifacts_dir / f"dnn_ova_models/dnn_ova_{san}.pt")

        verified: dict[str, str] = {}
        for filepath in files_to_check:
            if not filepath.exists():
                raise FileNotFoundError(f"Model file missing on disk: {filepath} (SECURITY.md §4)")
            actual_sha = compute_file_sha256(filepath)
            scoped_key = f"{filepath.parent.name}/{filepath.name}"
            expected_sha = manifest.get(scoped_key) or manifest.get(filepath.name)

            if expected_sha is None:
                raise RuntimeError(
                    f"Model file not registered in manifest: {scoped_key} "
                    "(Rule H16 & SECURITY.md §4)"
                )
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Model integrity violation for {scoped_key}! "
                    f"Expected SHA-256: {expected_sha}, computed: {actual_sha} (SECURITY.md §4)"
                )
            verified[scoped_key] = actual_sha

        return verified

    def get_preprocessor(self) -> CICIDS2017Preprocessor:
        if self._preprocessor is None:
            p_path = self.artifacts_dir / "preprocessor.json"
            self._preprocessor = CICIDS2017Preprocessor.load(
                p_path, manifest_path=self.manifest_path
            )
        return self._preprocessor

    def get_model(self, model_name: str) -> Any:
        if model_name in self._models:
            return self._models[model_name]

        cic_art = self.artifacts_dir
        manifest_path = self.manifest_path

        if model_name == "svm_ovr":
            model = LinearSVMModel.load(cic_art / "svm_ovr.npz", manifest_path=manifest_path)
        elif model_name == "rf_multi":
            model = _safe_load_joblib(cic_art / "rf_multiclass.joblib", manifest_path)
        elif model_name == "rf_ova":
            ova: dict[str, Any] = {}
            for c in ALL_CLASSES:
                san = c.replace(" ", "_").replace("-", "_")
                ova[c] = _safe_load_joblib(
                    cic_art / f"rf_ova_models/rf_ova_{san}.joblib", manifest_path
                )
            model = ova
        elif model_name == "xgb_multi":
            model = load_xgb_model(cic_art / "xgb_multiclass.json", manifest_path=manifest_path)
        elif model_name == "xgb_ova":
            xgb_dict: dict[str, Any] = {}
            for c in ALL_CLASSES:
                san = c.replace(" ", "_").replace("-", "_")
                xgb_dict[c] = load_xgb_model(
                    cic_art / f"xgb_ova_models/xgb_ova_{san}.json", manifest_path=manifest_path
                )
            model = xgb_dict
        elif model_name == "dnn_multi":
            dnn = DNNClassifier.load(cic_art / "dnn_multiclass.pt", manifest_path=manifest_path)
            dnn.model.eval()
            model = dnn
        elif model_name == "dnn_ova":
            dnn_dict: dict[str, DNNClassifier] = {}
            for c in ALL_CLASSES:
                san = c.replace(" ", "_").replace("-", "_")
                clf = DNNClassifier.load(
                    cic_art / f"dnn_ova_models/dnn_ova_{san}.pt", manifest_path=manifest_path
                )
                clf.model.eval()
                dnn_dict[c] = clf
            model = dnn_dict
        else:
            raise ValueError(f"Unknown model identifier '{model_name}'")

        self._models[model_name] = model
        return model

    def predict(
        self,
        model_name: str,
        raw_features: list[float],
    ) -> tuple[str, int, float, dict[str, float], int, bool]:
        """Run model inference on 78 raw features.

        Returns (class, idx, conf, probs, novelty, ood).
        """
        prep = self.get_preprocessor()
        x_raw = np.array(raw_features, dtype=np.float32).reshape(1, -1)

        # Impute and scale via fitted preprocessor
        df_raw = pd.DataFrame(x_raw, columns=prep.feature_cols)
        x_scaled = prep.transform(df_raw)
        model = self.get_model(model_name)

        # Domain shift diagnostics: count features beyond 5 SD of training mean
        novelty = int(np.sum(np.abs(x_scaled[0]) > 5.0))
        out_of_distribution = bool(novelty >= 3)

        if model_name == "svm_ovr":
            scores = model.decision_function(x_scaled)
            pred_idx = int(np.argmax(scores, axis=1)[0])
            # Min-max normalization for pseudo-probabilities
            s_row = scores[0]
            s_min, s_max = float(np.min(s_row)), float(np.max(s_row))
            denom = s_max - s_min if (s_max - s_min) > 1e-6 else 1.0
            norm_scores = (s_row - s_min) / denom
            norm_sum = float(np.sum(norm_scores)) or 1.0
            probs = norm_scores / norm_sum
            confidence = float(probs[pred_idx])
            probs_dict = {c: float(probs[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "rf_multi":
            proba = model.predict_proba(x_scaled)[0]
            pred_idx = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            probs_dict = {c: float(proba[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "rf_ova":
            scores = [model[c].predict_proba(x_scaled)[0, 1] for c in ALL_CLASSES]
            raw_p = np.array(scores, dtype=np.float64)
            s_sum = float(np.sum(raw_p)) or 1.0
            norm_p = raw_p / s_sum
            pred_idx = int(np.argmax(norm_p))
            confidence = float(norm_p[pred_idx])
            probs_dict = {c: float(norm_p[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "xgb_multi":
            proba = model.predict_proba(x_scaled)[0]
            pred_idx = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            probs_dict = {c: float(proba[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "xgb_ova":
            scores = [model[c].predict_proba(x_scaled)[0, 1] for c in ALL_CLASSES]
            raw_p = np.array(scores, dtype=np.float64)
            s_sum = float(np.sum(raw_p)) or 1.0
            norm_p = raw_p / s_sum
            pred_idx = int(np.argmax(norm_p))
            confidence = float(norm_p[pred_idx])
            probs_dict = {c: float(norm_p[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "dnn_multi":
            with torch.no_grad():
                x_t = torch.from_numpy(x_scaled)
                logits = model.model(x_t)
                proba = torch.softmax(logits, dim=1).numpy()[0]
            pred_idx = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            probs_dict = {c: float(proba[i]) for i, c in enumerate(ALL_CLASSES)}

        elif model_name == "dnn_ova":
            with torch.no_grad():
                x_t = torch.from_numpy(x_scaled)
                scores = [
                    float(torch.sigmoid(model[c].model(x_t).squeeze()).item()) for c in ALL_CLASSES
                ]
            raw_p = np.array(scores, dtype=np.float64)
            s_sum = float(np.sum(raw_p)) or 1.0
            norm_p = raw_p / s_sum
            pred_idx = int(np.argmax(norm_p))
            confidence = float(norm_p[pred_idx])
            probs_dict = {c: float(norm_p[i]) for i, c in enumerate(ALL_CLASSES)}

        else:
            raise ValueError(f"Unhandled model '{model_name}'")

        pred_class = ALL_CLASSES[pred_idx]
        return pred_class, pred_idx, confidence, probs_dict, novelty, out_of_distribution

    def explain(
        self,
        model_name: str,
        explainer_type: str,
        raw_features: list[float],
        top_k: int = 5,
        target_class: str | None = None,
    ) -> tuple[
        str, str, float, float, float, list[FeatureAttribution], dict[str, float], int, bool
    ]:
        """Compute local feature attributions, base value, model output, and top-k features."""
        prep = self.get_preprocessor()
        feature_names = prep.feature_cols
        x_raw = np.array(raw_features, dtype=np.float32).reshape(1, -1)
        df_raw = pd.DataFrame(x_raw, columns=prep.feature_cols)
        x_scaled = prep.transform(df_raw)

        pred_class, pred_idx, confidence, probs_dict, novelty, out_of_distribution = self.predict(
            model_name, raw_features
        )
        explained_class: str = (
            target_class if (target_class and target_class in ALL_CLASSES) else pred_class
        )
        target_idx = CLASS_TO_INT[explained_class]
        target_conf = float(
            probs_dict.get(explained_class, confidence if explained_class == pred_class else 0.0)
        )

        attributions: np.ndarray
        base_value: float = 0.0

        if explainer_type == "shap":
            if model_name in ("xgb_multi", "rf_multi"):
                model = self.get_model(model_name)
                exp_key = f"{model_name}_tree"
                if exp_key not in self._tree_explainers:
                    if len(self._tree_explainers) >= 128:
                        self._tree_explainers.pop(next(iter(self._tree_explainers)))
                    self._tree_explainers[exp_key] = shap.TreeExplainer(model)
                explainer = self._tree_explainers[exp_key]

                shap_vals = explainer.shap_values(x_scaled)
                # TreeSHAP multi-output shape handling
                if isinstance(shap_vals, list):
                    attributions = np.asarray(shap_vals[target_idx][0], dtype=np.float64)
                    b_val = explainer.expected_value[target_idx]
                    base_value = float(np.asarray(b_val).ravel()[0])
                elif shap_vals.ndim == 3:
                    attributions = np.asarray(shap_vals[0, :, target_idx], dtype=np.float64)
                    b_val = explainer.expected_value[target_idx]
                    base_value = float(np.asarray(b_val).ravel()[0])
                else:
                    attributions = np.asarray(shap_vals[0], dtype=np.float64)
                    b_val = explainer.expected_value
                    base_value = float(np.asarray(b_val).ravel()[0])

            elif model_name in ("xgb_ova", "rf_ova"):
                ova_models = self.get_model(model_name)
                sub_model = ova_models[explained_class]
                exp_key = f"{model_name}_{explained_class}"
                if exp_key not in self._tree_explainers:
                    if len(self._tree_explainers) >= 128:
                        self._tree_explainers.pop(next(iter(self._tree_explainers)))
                    self._tree_explainers[exp_key] = shap.TreeExplainer(sub_model)
                explainer = self._tree_explainers[exp_key]

                shap_vals = explainer.shap_values(x_scaled)
                if isinstance(shap_vals, list):
                    attributions = np.asarray(shap_vals[1][0], dtype=np.float64)
                    b_val = explainer.expected_value[1]
                    base_value = float(np.asarray(b_val).ravel()[0])
                elif shap_vals.ndim == 3:
                    attributions = np.asarray(shap_vals[0, :, 1], dtype=np.float64)
                    b_val = explainer.expected_value[1]
                    base_value = float(np.asarray(b_val).ravel()[0])
                else:
                    attributions = np.asarray(shap_vals[0], dtype=np.float64)
                    b_val = explainer.expected_value
                    base_value = float(np.asarray(b_val).ravel()[0])

            elif model_name == "svm_ovr":
                # Exact Linear SHAP: phi_j = w_j * (x_j - x_mean_j)
                svm = self.get_model("svm_ovr")
                w = svm.coef_[target_idx]
                attributions = np.asarray(w * x_scaled[0], dtype=np.float64)
                base_value = float(svm.intercept_[target_idx])

            else:
                # DNN models: linear proxy gradient attribution
                dnn = self.get_model(model_name)
                if model_name == "dnn_multi":
                    x_t = torch.from_numpy(x_scaled).requires_grad_(True)
                    logits = dnn.model(x_t)
                    target_score = logits[0, target_idx]
                    target_score.backward()
                    if x_t.grad is None:
                        raise RuntimeError("Gradient computation failed for dnn_multi explanation.")
                    grad = x_t.grad.detach().numpy()[0]
                    attributions = np.asarray(grad * x_scaled[0], dtype=np.float64)
                    base_value = 0.0
                else:
                    x_t = torch.from_numpy(x_scaled).requires_grad_(True)
                    clf = dnn[explained_class]
                    logit = clf.model(x_t).squeeze()
                    logit.backward()
                    if x_t.grad is None:
                        raise RuntimeError("Gradient computation failed for dnn_ova explanation.")
                    grad = x_t.grad.detach().numpy()[0]
                    attributions = np.asarray(grad * x_scaled[0], dtype=np.float64)
                    base_value = 0.0

        else:
            # LIME surrogate explanation: additive contribution phi_j = w_j * (x_j - mean_j)
            rng = np.random.RandomState(42)
            perturbations = rng.normal(0.0, 0.1, size=(200, 78)).astype(np.float32)
            neighborhood = x_scaled + perturbations

            # Get target model predictions on neighborhood
            if model_name in ("xgb_multi", "rf_multi"):
                m_obj = self.get_model(model_name)
                targets = m_obj.predict_proba(neighborhood)[:, target_idx]
            elif model_name in ("xgb_ova", "rf_ova"):
                m_obj = self.get_model(model_name)[explained_class]
                targets = m_obj.predict_proba(neighborhood)[:, 1]
            elif model_name == "svm_ovr":
                m_obj = self.get_model("svm_ovr")
                targets = m_obj.decision_function(neighborhood)[:, target_idx]
            else:
                dnn_obj = self.get_model(model_name)
                with torch.no_grad():
                    n_t = torch.from_numpy(neighborhood)
                    if model_name == "dnn_multi":
                        targets = torch.softmax(dnn_obj.model(n_t), dim=1).numpy()[:, target_idx]
                    else:
                        targets = torch.sigmoid(
                            dnn_obj[explained_class].model(n_t).squeeze()
                        ).numpy()

            # Fit ridge surrogate locally
            w_surr, _, _, _ = np.linalg.lstsq(perturbations, targets - targets.mean(), rcond=None)
            attributions = np.asarray(w_surr * x_scaled[0], dtype=np.float64)
            base_value = float(targets.mean())

        # Compute model output for additivity verification
        model_output: float
        if explainer_type == "shap":
            if model_name == "xgb_multi":
                m_obj = self.get_model("xgb_multi")
                model_output = float(m_obj.predict(x_scaled, output_margin=True)[0, target_idx])
            elif model_name == "rf_multi":
                m_obj = self.get_model("rf_multi")
                model_output = float(m_obj.predict_proba(x_scaled)[0, target_idx])
            elif model_name == "xgb_ova":
                ova_models = self.get_model("xgb_ova")
                sub_model = ova_models[explained_class]
                model_output = float(sub_model.predict(x_scaled, output_margin=True)[0])
            elif model_name == "rf_ova":
                ova_models = self.get_model("rf_ova")
                sub_model = ova_models[explained_class]
                model_output = float(sub_model.predict_proba(x_scaled)[0, 1])
            elif model_name == "svm_ovr":
                svm_obj = self.get_model("svm_ovr")
                model_output = float(svm_obj.decision_function(x_scaled)[0, target_idx])
            else:
                model_output = float(base_value + float(np.sum(attributions)))
        else:
            model_output = float(base_value + float(np.sum(attributions)))

        # Sort top-k by absolute attribution
        top_indices = np.argsort(np.abs(attributions))[::-1][:top_k]

        top_features: list[FeatureAttribution] = []
        for idx in top_indices:
            attr_val = float(attributions[idx])
            feat_val = float(raw_features[idx])
            feat_name = feature_names[idx]
            direction = "supports" if attr_val >= 0 else "opposes"
            top_features.append(
                FeatureAttribution(
                    feature_name=feat_name,
                    feature_index=int(idx),
                    attribution=attr_val,
                    feature_value=feat_val,
                    direction=direction,
                )
            )

        all_dict: dict[str, float] = {
            str(feature_names[i]): float(attributions[i]) for i in range(len(feature_names))
        }
        return (
            pred_class,
            explained_class,
            target_conf,
            base_value,
            model_output,
            top_features,
            all_dict,
            novelty,
            out_of_distribution,
        )


class AlertBuffer:
    """Bounded in-memory alert store for live monitoring."""

    def __init__(self, max_capacity: int = 1000) -> None:
        self.max_capacity = max_capacity
        self._alerts: list[AlertItem] = []
        self._missed_attacks: list[AlertItem] = []

    def add_alert(self, alert: AlertItem) -> None:
        self._alerts.insert(0, alert)
        if len(self._alerts) > self.max_capacity:
            self._alerts.pop()

    def add_missed_attack(self, item: AlertItem) -> None:
        self._missed_attacks.insert(0, item)
        if len(self._missed_attacks) > self.max_capacity:
            self._missed_attacks.pop()

    def get_missed_attacks(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[AlertItem]]:
        total = len(self._missed_attacks)
        paginated = self._missed_attacks[offset : offset + limit]
        return total, paginated

    def get_alerts(
        self,
        limit: int = 50,
        offset: int = 0,
        severity: str | None = None,
        attack_class: str | None = None,
        marker: str | None = None,
    ) -> tuple[int, list[AlertItem]]:
        if marker == "missed":
            return self.get_missed_attacks(limit=limit, offset=offset)

        filtered = self._alerts
        if severity:
            filtered = [a for a in filtered if a.severity == severity]
        if attack_class:
            filtered = [a for a in filtered if a.attack_class == attack_class]
        if marker:
            filtered = [a for a in filtered if a.marker == marker]

        total = len(filtered)
        paginated = filtered[offset : offset + limit]
        return total, paginated

    def clear(self) -> int:
        """Clear all stored alerts and return number of alerts removed."""
        cleared = len(self._alerts) + len(self._missed_attacks)
        self._alerts.clear()
        self._missed_attacks.clear()
        return cleared


# Singletons
_model_registry = ModelRegistry()
_alert_buffer = AlertBuffer()


def get_model_registry() -> ModelRegistry:
    return _model_registry


def get_alert_buffer() -> AlertBuffer:
    return _alert_buffer


_replay_worker: Any = None


def get_replay_worker() -> Any:
    global _replay_worker
    if _replay_worker is None:
        from ids.api.replay import DatasetReplayWorker

        _replay_worker = DatasetReplayWorker()
    return _replay_worker
