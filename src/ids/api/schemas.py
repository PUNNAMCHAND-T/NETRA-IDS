"""Pydantic schemas for the NETRA-IDS REST API.

Enforces:
- SECURITY.md §3: Strict input validation, extra='forbid', allow_inf_nan=False.
- Rejection of non-finite numbers (NaN, +inf, -inf).
- Novelty feature counting (>5 SD) and out-of-distribution flags on predictions and explanations.
- PROJECT_SPEC §10: predict, explain, report, alerts, replay schemas.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Supported model identifiers
AVAILABLE_MODELS = [
    "rf_multi",
    "rf_ova",
    "xgb_multi",
    "xgb_ova",
    "dnn_multi",
    "dnn_ova",
    "svm_ovr",
]

SeverityLevel = Literal["critical", "high", "medium", "low", "info"]


class FlowFeatures(BaseModel):
    """Raw flow features input container enforcing exactly 78 finite numeric features."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    values: list[float] = Field(
        ...,
        description="Ordered list of exactly 78 finite numeric flow features.",
    )

    @field_validator("values")
    @classmethod
    def validate_feature_length_and_finite(cls, v: list[float]) -> list[float]:
        if len(v) != 78:
            raise ValueError(f"Expected exactly 78 feature values, got {len(v)}")
        for idx, val in enumerate(v):
            if val is None or not isinstance(val, int | float) or not math.isfinite(val):
                raise ValueError(f"Feature at index {idx} must be a valid finite number; got {val}")
        return v


class PredictRequest(BaseModel):
    """Request payload for model prediction."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    features: list[float] = Field(
        ...,
        description=(
            "List of 78 finite numeric flow features matching CIC-IDS2017 feature ordering."
        ),
    )
    model: str = Field(
        default="xgb_ova",
        description=f"Model identifier to run inference with. Allowed: {AVAILABLE_MODELS}",
    )
    dataset: str = Field(
        default="cic_ids2017",
        description="Dataset context for model selection ('cic_ids2017').",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: list[float]) -> list[float]:
        if len(v) != 78:
            raise ValueError(f"Expected exactly 78 features, got {len(v)}")
        for idx, val in enumerate(v):
            if val is None or not isinstance(val, int | float) or not math.isfinite(val):
                raise ValueError(f"Feature at index {idx} must be a valid finite number; got {val}")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if v not in AVAILABLE_MODELS:
            raise ValueError(f"Unsupported model '{v}'. Must be one of {AVAILABLE_MODELS}")
        return v


class PredictResponse(BaseModel):
    """Response payload for model prediction with domain shift diagnostics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    predicted_class: str
    predicted_index: int
    confidence: float
    is_attack: bool
    severity: SeverityLevel
    probabilities: dict[str, float]
    model: str
    timestamp: str
    novelty: int = Field(
        default=0,
        description="Count of features exceeding 5 standard deviations from training mean.",
    )
    out_of_distribution: bool = Field(
        default=False,
        description="Flag indicating domain shift / out-of-distribution flow (novelty >= 3).",
    )


class FeatureAttribution(BaseModel):
    """Individual feature attribution item for local explanation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    feature_name: str
    feature_index: int
    attribution: float
    feature_value: float
    direction: Literal["supports", "opposes"]

    @field_validator("attribution", "feature_value")
    @classmethod
    def validate_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"Value must be finite; got {v}")
        return v


class ExplainRequest(BaseModel):
    """Request payload for local explanation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    features: list[float] = Field(
        ...,
        description=(
            "List of 78 finite numeric flow features matching CIC-IDS2017 feature ordering."
        ),
    )
    model: str = Field(
        default="xgb_ova",
        description=f"Model identifier. Allowed: {AVAILABLE_MODELS}",
    )
    explainer: Literal["shap", "lime"] = Field(
        default="shap",
        description="Explainer algorithm: 'shap' or 'lime'.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top features to return (1 to 20).",
    )
    target_class: str | None = Field(
        default=None,
        description="Optional class name to explain. Defaults to the model's predicted class.",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: list[float]) -> list[float]:
        if len(v) != 78:
            raise ValueError(f"Expected exactly 78 features, got {len(v)}")
        for idx, val in enumerate(v):
            if val is None or not isinstance(val, int | float) or not math.isfinite(val):
                raise ValueError(f"Feature at index {idx} must be a valid finite number; got {val}")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        if v not in AVAILABLE_MODELS:
            raise ValueError(f"Unsupported model '{v}'. Must be one of {AVAILABLE_MODELS}")
        return v


class ExplainResponse(BaseModel):
    """Response payload for local explanation with domain shift diagnostics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    model: str
    explainer: str
    predicted_class: str
    explained_class: str
    confidence: float = Field(
        default=0.0, description="Confidence of the predicted/explained class."
    )
    base_value: float
    model_output: float = Field(
        default=0.0,
        description=(
            "Raw model output (log-odds margin for tree margin explainer, "
            "decision function for SVM, probability for probability explainer)."
        ),
    )
    top_features: list[FeatureAttribution]
    all_attributions: dict[str, float] | None = None
    novelty: int = Field(
        default=0,
        description="Count of features exceeding 5 standard deviations from training mean.",
    )
    out_of_distribution: bool = Field(
        default=False,
        description="Flag indicating domain shift / out-of-distribution flow (novelty >= 3).",
    )


class ReportRequest(BaseModel):
    """Request payload for generating an analyst explanation report."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    alert_id: str | None = Field(default=None, description="Optional alert ID.")
    predicted_class: str = Field(..., description="Predicted attack or benign class.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model prediction confidence.")
    top_features: list[FeatureAttribution] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Top feature attributions grounding the explanation.",
    )
    use_llm: bool = Field(
        default=False,
        description=(
            "If True, dispatches to LLM provider when configured; "
            "otherwise uses deterministic template."
        ),
    )


class ReportResponse(BaseModel):
    """Response payload containing grounded explanation report."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    alert_id: str | None = None
    predicted_class: str
    confidence: float
    summary: str
    evidence: list[str]
    suggested_action: str
    confidence_note: str
    provider: str
    validated: bool


class AlertItem(BaseModel):
    """Security alert record for live monitoring."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    attack_class: str
    confidence: float
    severity: SeverityLevel
    model: str
    top_features: list[str]
    summary: str | None = None
    novelty: int = Field(default=0, description="Features > 5 SD from train mean.")
    out_of_distribution: bool = Field(default=False, description="OOD flag.")
    flow_features: list[float] | None = Field(
        default=None, description="Raw 78-feature vector for local attribution verification."
    )
    ground_truth: str | None = Field(
        default=None, description="Actual ground truth label from benchmark dataset (replay only)."
    )
    marker: str | None = Field(
        default=None,
        description="Triage evaluation marker: correct, false_positive, missed, wrong_class.",
    )


class AlertsResponse(BaseModel):
    """Paginated alerts query response."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    total: int
    limit: int
    offset: int
    alerts: list[AlertItem]


class HealthResponse(BaseModel):
    """Health and status check response."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    status: str
    version: str
    dataset: str
    num_features: int
    default_model: str
    available_models: list[str]
    models_loaded: list[str] = Field(
        default_factory=list, description="Currently loaded models in memory."
    )
    uptime_seconds: float = Field(default=0.0, description="Uptime of API process in seconds.")
    memory_mb: float = Field(default=0.0, description="Process working set RSS memory in MB.")
    device: str = Field(default="cpu", description="Compute device for model execution.")
    pid: int = Field(default=0, description="Operating system process ID.")
    process_name: str = Field(default="python", description="Process name.")


class ModelVerifyResponse(BaseModel):
    """Response payload for server-side model integrity verification."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    verified: bool
    files_checked: int
    timestamp: str
    hashes: dict[str, str]


class ReplayStartRequest(BaseModel):
    """Request schema for initiating simulated dataset replay."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    model: str = Field(default="xgb_ova", description="Target detection model architecture.")
    rate: float = Field(default=10.0, ge=0.1, le=1000.0, description="Flows to replay per second.")
    max_flows: int | None = Field(
        default=None,
        ge=1,
        description="Optional maximum number of flows to process before stopping.",
    )
    auto_explain: bool = Field(
        default=False,
        description="Whether to automatically compute local attributions for detected attacks.",
    )


class ReplayStatusResponse(BaseModel):
    """Status schema for the traffic replay engine."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())

    is_running: bool
    flows_streamed: int
    attacks_detected: int
    rate_flows_per_sec: float
    model: str
    uptime_seconds: float
    current_index: int
    last_error: str | None = None
