"""Unit tests for Phase 5 LLM report layer (T5.1, T5.2, T5.3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ids.llm.generator import CallCounter, LLMCache, LLMReportGenerator
from ids.llm.guidance import STATIC_GUIDANCE_PREFIX, get_static_guidance
from ids.llm.provider import FakeLLMProvider, TemplateProvider
from ids.llm.schema import (
    CIC_CLASSES,
    AlertFeature,
    AlertInput,
)
from pydantic import ValidationError


@pytest.fixture
def sample_alert_benign() -> AlertInput:
    """Fixture providing a standard BENIGN alert input."""
    return AlertInput(
        alert_id="flow_test_001",
        predicted_class="BENIGN",
        confidence=0.9852,
        top_features=[
            AlertFeature(
                feature_name="Init_Win_bytes_forward",
                attribution_share=0.3120,
                z_score=0.45,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Total Length of Fwd Packets",
                attribution_share=0.2215,
                z_score=-0.12,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Flow Duration",
                attribution_share=-0.1540,
                z_score=1.85,
                direction="opposes",
            ),
            AlertFeature(
                feature_name="Destination Port",
                attribution_share=0.1420,
                z_score=-0.35,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Average Packet Size",
                attribution_share=-0.0810,
                z_score=-0.50,
                direction="opposes",
            ),
        ],
    )


@pytest.fixture
def sample_alert_bot() -> AlertInput:
    """Fixture providing a standard Bot alert input."""
    return AlertInput(
        alert_id="flow_test_002",
        predicted_class="Bot",
        confidence=0.9410,
        top_features=[
            AlertFeature(
                feature_name="Bwd Packet Length Mean",
                attribution_share=0.3500,
                z_score=-1.20,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Total Length of Fwd Packets",
                attribution_share=0.2500,
                z_score=-0.80,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Flow IAT Mean",
                attribution_share=0.1500,
                z_score=2.10,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Init_Win_bytes_forward",
                attribution_share=-0.1200,
                z_score=0.05,
                direction="opposes",
            ),
            AlertFeature(
                feature_name="Destination Port",
                attribution_share=0.0800,
                z_score=0.95,
                direction="supports",
            ),
        ],
    )


def test_schema_validates_allowlisted_features(sample_alert_benign: AlertInput):
    """Verify that allowlisted features pass and non-allowlisted features are rejected."""
    assert sample_alert_benign.predicted_class == "BENIGN"
    assert len(sample_alert_benign.top_features) == 5

    # Attempt to introduce non-allowlisted feature name
    with pytest.raises(ValidationError, match="not in the allowlist"):
        AlertFeature(
            feature_name="Invalid_Custom_Feature_Name",
            attribution_share=0.25,
            z_score=1.0,
            direction="supports",
        )


def test_schema_direction_matches_sign():
    """Verify that direction must match attribution_share sign."""
    # Positive share must have direction 'supports'
    with pytest.raises(ValidationError, match="contradicts attribution_share sign"):
        AlertFeature(
            feature_name="Destination Port",
            attribution_share=0.25,
            z_score=1.0,
            direction="opposes",
        )

    # Negative share must have direction 'opposes'
    with pytest.raises(ValidationError, match="contradicts attribution_share sign"):
        AlertFeature(
            feature_name="Destination Port",
            attribution_share=-0.25,
            z_score=1.0,
            direction="supports",
        )


def test_schema_extra_fields_forbidden(sample_alert_benign: AlertInput):
    """Verify that extra fields are strictly forbidden by ConfigDict(extra='forbid')."""
    data = sample_alert_benign.model_dump()
    data["extra_unauthorized_field"] = "malicious_payload"
    with pytest.raises(ValidationError, match="extra"):
        AlertInput.model_validate(data)


def test_static_guidance_completeness():
    """Verify static guidance table covers all 13 CIC-IDS2017 classes with required prefix."""
    for cls_name in CIC_CLASSES:
        guidance = get_static_guidance(cls_name)
        assert isinstance(guidance, str)
        assert guidance.startswith(STATIC_GUIDANCE_PREFIX)
        assert len(guidance) > len(STATIC_GUIDANCE_PREFIX) + 20

    with pytest.raises(KeyError, match="Unknown class"):
        get_static_guidance("NonExistentClass")


def test_template_provider_baseline(sample_alert_benign: AlertInput, sample_alert_bot: AlertInput):
    """Test deterministic template baseline generation and schema conformance (T5.1)."""
    provider = TemplateProvider()

    # Test BENIGN report
    report_benign = provider.generate_report(sample_alert_benign)
    assert report_benign.source == "template"
    assert report_benign.validation_passed is True
    assert "BENIGN" in report_benign.summary
    assert len(report_benign.evidence) == 5
    assert report_benign.suggested_action == get_static_guidance("BENIGN")

    # Test Attack report
    report_bot = provider.generate_report(sample_alert_bot)
    assert report_bot.source == "template"
    assert report_bot.validation_passed is True
    assert "Bot" in report_bot.summary
    assert len(report_bot.evidence) == 5
    assert report_bot.suggested_action == get_static_guidance("Bot")


def test_cache_sha256_persistence(tmp_path: Path, sample_alert_benign: AlertInput):
    """Verify SHA-256 caching persists and retrieves exact raw payloads (T5.2)."""
    cache_file = tmp_path / "test_cache.json"
    cache = LLMCache(filepath=cache_file)

    assert cache.get(sample_alert_benign) is None

    test_response = json.dumps(
        {
            "summary": "Sample test summary.",
            "evidence": ["Evidence 1", "Evidence 2"],
            "confidence_note": "Sample confidence note.",
        }
    )
    cache.put(sample_alert_benign, test_response)

    # Retrieval
    cached = cache.get(sample_alert_benign)
    assert cached == test_response

    # Verify underlying file contains sha256 key
    with open(cache_file, encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["entries"]) == 1


def test_call_counter_cap_enforcement(tmp_path: Path):
    """Verify call counter increments on disk and blocks calls beyond max_calls (T5.2)."""
    counter_file = tmp_path / "test_call_counter.json"
    counter = CallCounter(filepath=counter_file, max_calls=3)

    assert counter.get_count() == 0
    assert counter.can_call() is True

    counter.record_call("fake_provider", "model_v1")
    assert counter.get_count() == 1
    counter.record_call("fake_provider", "model_v1")
    assert counter.get_count() == 2
    counter.record_call("fake_provider", "model_v1")
    assert counter.get_count() == 3
    assert counter.can_call() is False

    with pytest.raises(RuntimeError, match="Hard call cap reached"):
        counter.record_call("fake_provider", "model_v1")


def test_generator_orchestration_with_fake_provider(
    tmp_path: Path, sample_alert_benign: AlertInput
):
    """Verify LLMReportGenerator flow: provider -> validator -> cache -> report."""
    cache_file = tmp_path / "cache.json"
    counter_file = tmp_path / "counter.json"
    cache = LLMCache(filepath=cache_file)
    counter = CallCounter(filepath=counter_file, max_calls=150)

    # Provide a valid canned response
    valid_payload = {
        "summary": "Traffic flow classified as BENIGN with 98.5% confidence.",
        "evidence": [
            "Feature 'Init_Win_bytes_forward' (z-score: 0.45) supports the classification.",
            "Feature 'Total Length of Fwd Packets' (z-score: -0.12) supports normal behavior.",
            "Feature 'Flow Duration' (z-score: 1.85) opposes the classification with 15.4% share.",
            "Feature 'Destination Port' (z-score: -0.35) supports normal baseline.",
            "Feature 'Average Packet Size' (z-score: -0.50) opposes normal baseline.",
        ],
        "confidence_note": "Model confidence is 98.5%, indicating reliable classification.",
    }
    fake_provider = FakeLLMProvider(canned_response=json.dumps(valid_payload))
    generator = LLMReportGenerator(
        provider=fake_provider,
        cache=cache,
        call_counter=counter,
    )

    report = generator.generate(sample_alert_benign)
    assert report.source == "llm"
    assert report.validation_passed is True
    assert report.summary == valid_payload["summary"]
    assert report.suggested_action == get_static_guidance("BENIGN")

    # Verify cached
    assert cache.get(sample_alert_benign, "fake_llm") is not None


def test_call_counter_http_attempts_tracking_with_retries_and_429(tmp_path: Path):
    """Verify CallCounter accurately tracks individual HTTP attempts during retries/429 (A6.5)."""
    counter_file = tmp_path / "retry_counter.json"
    counter = CallCounter(filepath=counter_file, max_calls=10)

    assert counter.get_count() == 0
    assert counter.get_http_attempts() == 0

    # Simulate flow 1: 1 call attempted, succeeds on first HTTP attempt
    counter.record_call("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
    counter.record_http_attempt("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
    assert counter.get_count() == 1
    assert counter.get_http_attempts() == 1

    # Simulate flow 2: 1 call attempted, hits HTTP 429 twice then fails on 3rd attempt
    counter.record_call("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
    # Attempt 1 (429 Rate Limit)
    counter.record_http_attempt("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
    # Attempt 2 (Retry 1 -> 429 Rate Limit)
    counter.record_http_attempt("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
    # Attempt 3 (Retry 2 -> 429 Rate Limit, raises exception)
    counter.record_http_attempt("gemini:gemini-3.5-flash-lite", "gemini-3.5-flash-lite")

    # In total: 2 flow-level calls recorded, but 4 outgoing HTTP requests dispatched across the wire
    assert counter.get_count() == 2
    assert counter.get_http_attempts() == 4

    # Verify state persistence on disk
    with open(counter_file, encoding="utf-8") as f:
        data = json.load(f)
    assert data["call_count"] == 2
    assert data["http_attempts"] == 4
    assert data["last_provider"] == "gemini:gemini-3.5-flash-lite"
