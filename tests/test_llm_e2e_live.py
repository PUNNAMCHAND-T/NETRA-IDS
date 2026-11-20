"""Live End-to-End LLM integration tests.

GUARD: These tests make real outbound network requests to the Gemini API.
Per AGENTS.md and security rules, they are SKIPPED by default during standard CI
and local verification suites. They execute ONLY when RUN_LIVE_TESTS=1 is explicitly set.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from ids.llm.generator import CallCounter, GeminiProvider, LLMCache, LLMReportGenerator
from ids.llm.schema import AlertFeature, AlertInput

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live LLM tests require RUN_LIVE_TESTS=1 environment variable.",
)


@pytest.fixture
def sample_live_alert() -> AlertInput:
    """Fixture providing a sample alert for live E2E verification."""
    return AlertInput(
        alert_id="live_test_001",
        predicted_class="DDoS",
        confidence=0.9985,
        top_features=[
            AlertFeature(
                feature_name="Bwd Packet Length Mean",
                attribution_share=0.4210,
                z_score=3.15,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Total Length of Fwd Packets",
                attribution_share=0.2850,
                z_score=-0.45,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Destination Port",
                attribution_share=0.1520,
                z_score=0.80,
                direction="supports",
            ),
            AlertFeature(
                feature_name="Flow Duration",
                attribution_share=-0.0810,
                z_score=-0.20,
                direction="opposes",
            ),
            AlertFeature(
                feature_name="Init_Win_bytes_forward",
                attribution_share=-0.0610,
                z_score=-0.15,
                direction="opposes",
            ),
        ],
    )


def test_live_gemini_provider_end_to_end(sample_live_alert: AlertInput, tmp_path: Path):
    """Verify live Gemini API provider response, validation, caching, and call tracking."""
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key:
        pytest.skip("LLM_API_KEY environment variable not set")

    cache = LLMCache(filepath=tmp_path / "live_cache.json")
    counter = CallCounter(filepath=tmp_path / "live_counter.json", max_calls=10)
    provider = GeminiProvider(api_key=api_key, model_name="gemini-1.5-flash")

    generator = LLMReportGenerator(
        provider=provider,
        cache=cache,
        call_counter=counter,
    )

    report = generator.generate(sample_live_alert)
    assert report.source == "llm"
    assert report.validation_passed is True
    assert len(report.summary) > 0
    assert counter.get_count() == 1
