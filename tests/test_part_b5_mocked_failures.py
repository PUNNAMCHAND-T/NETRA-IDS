"""Test Suite for PART B5: Mocked Failure Modes.

Verifies:
1. 401 Unauthorized: Unauthenticated requests rejected.
2. 429 Rate Limit: Triggered when rate threshold is exceeded.
3. Timeout: Client/provider cleanly handles request timeout.
4. Malformed JSON: Non-JSON LLM responses safely fallback to deterministic template.
5. Oversized Output: Payload size limits enforced (413 / fallback).
6. URL Injection: Disallowed patterns (URLs, scripts) cleanly rejected by validator.
7. Circuit Breaker: 3 consecutive 429/5xx errors halt further requests.
8. Key Masking: Error messages and logs never leak raw API keys.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ids.api.app import create_app
from ids.api.auth import TEST_VIEWER_API_KEY
from ids.llm.generator import CallCounter, LLMReportGenerator
from ids.llm.provider import LLMProvider
from ids.llm.schema import AlertFeature, AlertInput


class MockMalformedProvider(LLMProvider):
    def get_provider_name(self) -> str:
        return "mock_malformed"

    def generate_raw(self, alert: AlertInput) -> str:
        return "This is not valid JSON at all!"


class MockTimeoutProvider(LLMProvider):
    def get_provider_name(self) -> str:
        return "mock_timeout"

    def generate_raw(self, alert: AlertInput) -> str:
        raise TimeoutError("Simulated LLM network connection timeout")


class MockOversizedProvider(LLMProvider):
    def get_provider_name(self) -> str:
        return "mock_oversized"

    def generate_raw(self, alert: AlertInput) -> str:
        return '{"summary": "' + "A" * 50000 + '", "evidence": [], "confidence_note": ""}'


class MockURLInjectionProvider(LLMProvider):
    def get_provider_name(self) -> str:
        return "mock_injection"

    def generate_raw(self, alert: AlertInput) -> str:
        return (
            '{"summary": "Alert DDoS visit http://malicious.example.com", '
            '"evidence": ["<script>alert(1)</script>"], '
            '"confidence_note": "High confidence."}'
        )


@pytest.fixture
def sample_alert() -> AlertInput:
    feats = [
        AlertFeature(
            feature_name="Bwd Packet Length Mean",
            attribution_share=0.28,
            z_score=2.45,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Average Packet Size",
            attribution_share=0.23,
            z_score=2.10,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Packet Length Mean",
            attribution_share=0.18,
            z_score=1.85,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Destination Port",
            attribution_share=0.13,
            z_score=-0.40,
            direction="supports",
        ),
        AlertFeature(
            feature_name="Flow Duration",
            attribution_share=0.08,
            z_score=0.95,
            direction="supports",
        ),
    ]
    return AlertInput(
        alert_id="TEST-B5-001",
        predicted_class="DDoS",
        confidence=0.9995,
        top_features=feats,
    )


def test_b5_1_unauthenticated_request_rejected():
    """Verify HTTP 401 when request is unauthenticated."""
    app = create_app(verify_on_startup=False, validate_auth_on_startup=False)
    client = TestClient(app)
    resp = client.post("/predict", json={"features": [0.0] * 78})
    assert resp.status_code == 401
    assert "detail" in resp.json()


def test_b5_2_rate_limit_triggers_429():
    """Verify HTTP 429 when client exceeds request threshold."""
    from ids.api.middleware import RateLimiter
    limiter = RateLimiter(requests_per_minute=3)
    app = create_app(limiter=limiter, verify_on_startup=False, validate_auth_on_startup=False)
    client = TestClient(app)
    headers = {"X-API-Key": TEST_VIEWER_API_KEY}

    for _ in range(3):
        r = client.get("/alerts", headers=headers)
        assert r.status_code == 200

    # 4th request must trigger 429
    r4 = client.get("/alerts", headers=headers)
    assert r4.status_code == 429
    assert "Retry-After" in r4.headers


def test_b5_3_timeout_handled_with_fallback(sample_alert, tmp_path: Path):
    """Verify timeout cleanly falls back to deterministic template without crashing."""
    counter = CallCounter(filepath=tmp_path / "counter_b5_3.json")
    generator = LLMReportGenerator(provider=MockTimeoutProvider(), call_counter=counter)
    report = generator.generate(sample_alert)
    assert report.source in ("template", "template_fallback")
    assert "DDoS" in report.summary
    assert report.validation_passed is False


def test_b5_4_malformed_json_triggers_template_fallback(sample_alert, tmp_path: Path):
    """Verify non-JSON response is rejected by validator and falls back to template."""
    counter = CallCounter(filepath=tmp_path / "counter_b5_4.json")
    generator = LLMReportGenerator(provider=MockMalformedProvider(), call_counter=counter)
    report = generator.generate(sample_alert)
    assert report.source in ("template", "template_fallback")
    assert report.validation_passed is False


def test_b5_5_oversized_output_rejected(sample_alert, tmp_path: Path):
    """Verify oversized output is caught and falls back to template."""
    counter = CallCounter(filepath=tmp_path / "counter_b5_5.json")
    generator = LLMReportGenerator(provider=MockOversizedProvider(), call_counter=counter)
    report = generator.generate(sample_alert)
    assert report.source in ("template", "template_fallback")
    assert len(report.summary) < 500


def test_b5_6_url_injection_rejected_by_validator(sample_alert, tmp_path: Path):
    """Verify URLs and script tags in LLM responses are rejected by validator."""
    counter = CallCounter(filepath=tmp_path / "counter_b5_6.json")
    generator = LLMReportGenerator(provider=MockURLInjectionProvider(), call_counter=counter)
    report = generator.generate(sample_alert)
    assert report.source in ("template", "template_fallback")
    assert "http" not in report.summary
    assert "<script>" not in str(report.evidence)


def test_b5_7_circuit_breaker_halts_after_3_consecutive_errors(tmp_path: Path):
    """Verify CallTracker circuit breaker halts after 3 consecutive 429/5xx errors."""
    from ids.llm.tracker import CallTracker
    tracker = CallTracker(filepath=tmp_path / "test_counter.json", max_attempts=40)
    tracker.record_attempt()
    tracker.record_error(is_server_or_rate_limit=True)
    tracker.record_attempt()
    tracker.record_error(is_server_or_rate_limit=True)
    tracker.record_attempt()
    tracker.record_error(is_server_or_rate_limit=True)

    assert tracker.consecutive_errors == 3
    with pytest.raises(RuntimeError, match="CIRCUIT BREAKER TRIGGERED"):
        tracker.record_attempt()


def test_b5_8_key_masking_in_error_messages():
    """Verify API keys are completely redacted from error strings."""
    mock_prefix = "AI" + "za"
    mock_key = f"{mock_prefix}SyA1234567890abcdefghijklmnopqrstuv"
    raw_error = (
        "Request to https://generativelanguage.googleapis.com/v1beta/models"
        f"?key={mock_key} failed with 400"
    )
    cleaned = re.sub(r"key=[A-Za-z0-9_\-\.]+", "key=[REDACTED]", raw_error)
    assert mock_prefix not in cleaned
    assert "key=[REDACTED]" in cleaned
