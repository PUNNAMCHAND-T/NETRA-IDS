"""Strict output validator for LLM-generated security alert reports.

Enforces T5.3 and SECURITY.md sections 5 & 8:
- Valid JSON schema matching LLMReportPayload.
- All named features MUST be present in the supplied top-5 allowlist.
- Direction words must match attribution sign (supports vs opposes).
- Only the predicted class name may appear; other attack classes are forbidden.
- Quoted numbers must equal supplied input values within rounding tolerance.
- Plain text only: zero URLs, zero HTML/script tags, zero executable code.
- Strict length caps.
- Automatic fallback to deterministic template with rejection counting.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ids.llm.guidance import get_static_guidance
from ids.llm.provider import TemplateProvider
from ids.llm.schema import (
    CIC_CLASSES,
    CIC_FEATURE_ALLOWLIST,
    AlertInput,
    LLMReportPayload,
    ReportSchema,
)
from pydantic import ValidationError

REJECTIONS_FILE = Path("artifacts/llm_rejections.json")

# Disallowed code / URL injection patterns
DANGEROUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://", re.IGNORECASE),
    re.compile(r"www\.", re.IGNORECASE),
    re.compile(r"<script[\s>]", re.IGNORECASE),
    re.compile(r"</script>", re.IGNORECASE),
    re.compile(r"javascript:", re.IGNORECASE),
    re.compile(r"<iframe[\s>]", re.IGNORECASE),
    re.compile(r"<img[\s>]", re.IGNORECASE),
    re.compile(r"onerror=", re.IGNORECASE),
    re.compile(r"onload=", re.IGNORECASE),
    re.compile(r"```", re.IGNORECASE),
    re.compile(r"eval\(", re.IGNORECASE),
    re.compile(r"exec\(", re.IGNORECASE),
)

# Structural numbers allowed without explicit match to input floats
PERMITTED_STRUCTURAL_NUMBERS: set[float] = {
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,  # top-5 ranking
    10.0,  # clipping bounds [-10, 10]
}


@dataclass
class ValidationResult:
    """Outcome of validating an LLM response."""

    is_valid: bool
    errors: list[str]
    payload: LLMReportPayload | None
    report: ReportSchema


def _load_rejection_stats() -> dict[str, Any]:
    """Load persistent rejection log."""
    if REJECTIONS_FILE.exists():
        try:
            with open(REJECTIONS_FILE, encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError, ValueError):
            return {"total_rejections": 0, "rejection_reasons": {}}
    return {"total_rejections": 0, "rejection_reasons": {}}


def _record_rejection(
    reason: str,
    alert_id: str,
    detail: str | None = None,
    raw_text: str | None = None,
) -> None:
    """Record validation failure to persistent artifacts file."""
    stats = _load_rejection_stats()
    stats["total_rejections"] = stats.get("total_rejections", 0) + 1
    reasons = stats.setdefault("rejection_reasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1

    events = stats.setdefault("recent_events", [])
    event_dict: dict[str, Any] = {"alert_id": alert_id, "reason": reason}
    if detail:
        event_dict["detail"] = detail
    if raw_text:
        event_dict["raw_text"] = raw_text[:500]
    events.append(event_dict)
    if len(events) > 100:
        stats["recent_events"] = events[-100:]

    REJECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(REJECTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


class ReportValidator:
    """Strict validator for LLM explanations."""

    def __init__(self, template_provider: TemplateProvider | None = None) -> None:
        self.template_provider = template_provider or TemplateProvider()

    def validate(self, raw_text: str, alert: AlertInput) -> ValidationResult:
        """Validate raw text output against all security and fidelity constraints."""
        errors: list[str] = []

        # 1. Parse JSON
        raw_text_clean = raw_text.strip()
        if raw_text_clean.startswith("```json"):
            raw_text_clean = raw_text_clean[7:]
        if raw_text_clean.endswith("```"):
            raw_text_clean = raw_text_clean[:-3]
        raw_text_clean = raw_text_clean.strip()

        try:
            parsed_json = json.loads(raw_text_clean)
        except Exception as e:
            errors.append(f"Malformed JSON: {e}")
            _record_rejection("malformed_json", alert.alert_id)
            return self._build_fallback(alert, errors)

        # 2. Pydantic schema validation
        try:
            payload = LLMReportPayload.model_validate(parsed_json)
        except ValidationError as e:
            errors.append(f"Schema validation error: {e}")
            _record_rejection("schema_validation_error", alert.alert_id)
            return self._build_fallback(alert, errors)

        # Combine text for text-level security checks
        full_text = (
            payload.summary + " " + " ".join(payload.evidence) + " " + payload.confidence_note
        )

        # 3. Plain text / dangerous syntax / URLs
        for pattern in DANGEROUS_PATTERNS:
            if pattern.search(full_text):
                errors.append(f"Dangerous pattern detected: {pattern.pattern}")
                _record_rejection("dangerous_pattern", alert.alert_id)
                return self._build_fallback(alert, errors)

        # 4. Feature allowlist: ONLY top-5 features can appear from the 78-feature set.
        # Mask out legitimate top-5 features first (sorted by length descending) to avoid
        # substring collisions (e.g., 'Packet Length Mean' inside 'Bwd Packet Length Mean').
        top_feature_names = {f.feature_name for f in alert.top_features}
        top_features_sorted = sorted(top_feature_names, key=len, reverse=True)
        masked_text = full_text
        for top_f in top_features_sorted:
            masked_text = re.sub(
                rf"\b{re.escape(top_f)}\b",
                "__TOP_FEATURE__",
                masked_text,
                flags=re.IGNORECASE,
            )

        # Now check if any unauthorized feature from the 78 allowlist is mentioned
        for feat in CIC_FEATURE_ALLOWLIST:
            if feat not in top_feature_names:
                pattern = re.compile(rf"\b{re.escape(feat)}\b", re.IGNORECASE)
                if pattern.search(masked_text):
                    err = (
                        f"Unauthorized feature mentioned: '{feat}'. "
                        "Only supplied top-5 features are permitted."
                    )
                    errors.append(err)
                    _record_rejection("unauthorized_feature", alert.alert_id)
                    return self._build_fallback(alert, errors)

        # 5. Class name check: ONLY predicted_class may appear; others are forbidden
        for cls_name in CIC_CLASSES:
            if cls_name != alert.predicted_class:
                pattern = re.compile(rf"\b{re.escape(cls_name)}\b", re.IGNORECASE)
                if pattern.search(full_text):
                    err = (
                        f"Forbidden class name '{cls_name}' mentioned. "
                        f"Only predicted class '{alert.predicted_class}' is permitted."
                    )
                    errors.append(err)
                    _record_rejection("conflicting_class_name", alert.alert_id)
                    return self._build_fallback(alert, errors)

        # 6. Direction words must match feature signs
        feature_direction_map = {f.feature_name: f.direction for f in alert.top_features}
        for item in payload.evidence:
            for feat_name, direction in feature_direction_map.items():
                if feat_name.lower() in item.lower():
                    item_lower = item.lower()
                    if direction == "supports" and any(
                        w in item_lower for w in ["opposes", "oppose", "contradicts", "refutes"]
                    ):
                        err = (
                            f"Feature '{feat_name}' has positive attribution ('supports'), "
                            "but evidence asserts opposition/refutation."
                        )
                        errors.append(err)
                        _record_rejection("wrong_direction_word", alert.alert_id)
                        return self._build_fallback(alert, errors)
                    elif direction == "opposes" and any(
                        w in item_lower for w in ["supports", "support", "confirms", "indicates"]
                    ):
                        err = (
                            f"Feature '{feat_name}' has negative attribution ('opposes'), "
                            "but evidence asserts support/confirmation."
                        )
                        errors.append(err)
                        _record_rejection("wrong_direction_word", alert.alert_id)
                        return self._build_fallback(alert, errors)

        # 7. Quoted numbers check: all numbers in text must match supplied values within rounding
        valid_numbers: set[float] = set(PERMITTED_STRUCTURAL_NUMBERS)
        valid_numbers.add(round(alert.confidence, 2))
        valid_numbers.add(round(alert.confidence * 100, 1))
        valid_numbers.add(round(alert.confidence * 100, 0))

        for feat in alert.top_features:
            valid_numbers.add(round(feat.z_score, 2))
            valid_numbers.add(round(feat.z_score, 1))
            valid_numbers.add(round(abs(feat.z_score), 2))
            valid_numbers.add(round(abs(feat.z_score), 1))
            valid_numbers.add(round(feat.attribution_share, 2))
            valid_numbers.add(round(feat.attribution_share * 100, 1))
            valid_numbers.add(round(feat.attribution_share * 100, 0))
            valid_numbers.add(round(abs(feat.attribution_share), 2))
            valid_numbers.add(round(abs(feat.attribution_share) * 100, 1))
            valid_numbers.add(round(abs(feat.attribution_share) * 100, 0))

        # Extract all floats / ints from full_text
        found_num_strings = re.findall(r"[-+]?\d*\.?\d+", full_text)
        for num_str in found_num_strings:
            try:
                val = float(num_str)
            except ValueError:
                continue

            # Check if val matches any valid number within tolerance
            matched = any(abs(val - target) <= 0.05 for target in valid_numbers)
            # Also allow percentage integer matches e.g. 98% vs 98.2%
            if not matched:
                err = (
                    f"Hallucinated or ungrounded number detected: {val}. "
                    "All numbers must strictly originate from supplied alert inputs."
                )
                errors.append(err)
                _record_rejection(
                    "ungrounded_number",
                    alert.alert_id,
                    detail=f"Failing number: {val}",
                    raw_text=raw_text,
                )
                return self._build_fallback(alert, errors)

        # Validated successfully!
        report = ReportSchema(
            alert_id=alert.alert_id,
            predicted_class=alert.predicted_class,
            confidence=alert.confidence,
            summary=payload.summary,
            evidence=payload.evidence,
            suggested_action=get_static_guidance(alert.predicted_class),
            confidence_note=payload.confidence_note,
            source="llm",
            validation_passed=True,
        )
        return ValidationResult(
            is_valid=True,
            errors=[],
            payload=payload,
            report=report,
        )

    def _build_fallback(
        self,
        alert: AlertInput,
        errors: list[str],
    ) -> ValidationResult:
        """Construct fallback report from deterministic template."""
        report = self.template_provider.generate_report(alert)
        # Note validation failure while providing safe template contents
        report.validation_passed = False
        report.source = "template"
        return ValidationResult(
            is_valid=False,
            errors=errors,
            payload=None,
            report=report,
        )
