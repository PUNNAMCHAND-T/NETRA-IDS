"""Schema definitions for grounded LLM alert explanations and validation.

Enforces SECURITY.md section 5: strictly allowlisted feature inputs,
safe numeric representations (clipped z-scores, direction words),
and strict Pydantic models with extra="forbid".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# 78 Allowlisted numeric features from CIC-IDS2017 (preprocessor.json)
CIC_FEATURE_ALLOWLIST: tuple[str, ...] = (
    "Destination Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
)

CIC_CLASSES: tuple[str, ...] = (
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
)


class AlertFeature(BaseModel):
    """A single allowlisted feature attribution input for the LLM."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    attribution_share: float
    z_score: float = Field(ge=-10.0, le=10.0)
    direction: Literal["supports", "opposes"]

    @field_validator("feature_name")
    @classmethod
    def validate_feature_name(cls, v: str) -> str:
        if v not in CIC_FEATURE_ALLOWLIST:
            raise ValueError(f"Feature '{v}' is not in the allowlist of 78 features.")
        return v

    @field_validator("direction")
    @classmethod
    def validate_direction_matches_sign(cls, v: str, info) -> str:
        share = info.data.get("attribution_share")
        if share is not None:
            expected = "supports" if share >= 0 else "opposes"
            if v != expected:
                raise ValueError(
                    f"Direction '{v}' contradicts attribution_share sign ({share}). "
                    f"Expected '{expected}'."
                )
        return v


class AlertInput(BaseModel):
    """Strict input schema for an alert explanation request."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(min_length=1, max_length=100)
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_features: list[AlertFeature] = Field(min_length=5, max_length=5)

    @field_validator("predicted_class")
    @classmethod
    def validate_class_name(cls, v: str) -> str:
        if v not in CIC_CLASSES:
            raise ValueError(f"Class '{v}' is not a valid CIC-IDS2017 class.")
        return v


class LLMReportPayload(BaseModel):
    """Raw payload returned by the LLM or template generator."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=10, max_length=500)
    evidence: list[str] = Field(min_length=1, max_length=10)
    confidence_note: str = Field(min_length=5, max_length=300)


class ReportSchema(BaseModel):
    """Full validated report conforming to T5.1 schema requirements."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=10, max_length=500)
    evidence: list[str] = Field(min_length=1, max_length=10)
    suggested_action: str = Field(min_length=10, max_length=500)
    confidence_note: str = Field(min_length=5, max_length=300)
    source: Literal["template", "llm"]
    validation_passed: bool
