"""LLM Provider interfaces and deterministic template baseline.

Enforces T5.1: Provider interface plus template-based baseline report (no LLM).
The template generator guarantees 100% deterministic, zero-cost, schema-valid output.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from ids.llm.guidance import get_static_guidance
from ids.llm.schema import AlertInput, LLMReportPayload, ReportSchema


class LLMProvider(ABC):
    """Abstract interface for alert explanation report generation."""

    @abstractmethod
    def generate_raw(self, alert: AlertInput) -> str:
        """Generate raw JSON text response from the provider."""
        raise NotImplementedError

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the name/identifier of this provider."""
        raise NotImplementedError


class TemplateProvider(LLMProvider):
    """Deterministic, rule-based explanation generator without LLM calls.

    Serves as the reference baseline and the reliable fallback mechanism
    whenever an LLM response fails validation.
    """

    def get_provider_name(self) -> str:
        return "template"

    def build_payload(self, alert: AlertInput) -> LLMReportPayload:
        """Construct structured report payload deterministically."""
        is_benign = alert.predicted_class == "BENIGN"

        if is_benign:
            summary = (
                f"Traffic flow classified as BENIGN with {alert.confidence:.1%} "
                "model confidence indicating normal baseline network behavior."
            )
        else:
            summary = (
                f"Security alert: traffic flow classified as {alert.predicted_class} "
                f"with {alert.confidence:.1%} model confidence based on TreeSHAP attributions."
            )

        evidence: list[str] = []
        for feat in alert.top_features:
            line = (
                f"Feature '{feat.feature_name}' (z-score: {feat.z_score:+.2f}) "
                f"{feat.direction} the classification with a "
                f"{abs(feat.attribution_share):.1%} attribution share."
            )
            evidence.append(line)

        if alert.confidence >= 0.90:
            confidence_note = (
                f"Model confidence is high ({alert.confidence:.1%}), "
                "well above the operational triage threshold."
            )
        elif alert.confidence >= 0.70:
            confidence_note = (
                f"Model confidence is moderate ({alert.confidence:.1%}); "
                "secondary telemetry inspection is advised."
            )
        else:
            confidence_note = (
                f"Model confidence is low ({alert.confidence:.1%}); "
                "attribution features reflect boundary-case behavior."
            )

        return LLMReportPayload(
            summary=summary,
            evidence=evidence,
            confidence_note=confidence_note,
        )

    def generate_raw(self, alert: AlertInput) -> str:
        payload = self.build_payload(alert)
        return str(payload.model_dump_json(indent=2))

    def generate_report(self, alert: AlertInput) -> ReportSchema:
        """Directly construct the complete validated ReportSchema."""
        payload = self.build_payload(alert)
        return ReportSchema(
            alert_id=alert.alert_id,
            predicted_class=alert.predicted_class,
            confidence=alert.confidence,
            summary=payload.summary,
            evidence=payload.evidence,
            suggested_action=get_static_guidance(alert.predicted_class),
            confidence_note=payload.confidence_note,
            source="template",
            validation_passed=True,
        )


class FakeLLMProvider(LLMProvider):
    """Mock LLM provider for unit tests, security scans, and CI."""

    def __init__(
        self,
        canned_response: str | None = None,
        generator_fn: Callable[[AlertInput], str] | None = None,
    ) -> None:
        self.canned_response = canned_response
        self.generator_fn = generator_fn
        self.call_history: list[dict[str, Any]] = []

    def get_provider_name(self) -> str:
        return "fake_llm"

    def generate_raw(self, alert: AlertInput) -> str:
        self.call_history.append(alert.model_dump())
        if self.generator_fn is not None:
            return self.generator_fn(alert)
        if self.canned_response is not None:
            return self.canned_response
        # Default canned response mirroring template
        template = TemplateProvider()
        return template.generate_raw(alert)
