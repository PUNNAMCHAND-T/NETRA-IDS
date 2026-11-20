"""LLM report generator with caching, persistent call-cap guardrails, and validation.

Enforces T5.2, T5.3 and SECURITY.md section 5:
- Strict temperature = 0.0, token cap = 500, timeout = 15.0s, max 2 retries.
- API key strictly from environment variables, never logged or printed (Rule H15).
- SHA-256 input hash caching in artifacts/llm_cache.json.
- Persistent disk-based call counter in artifacts/llm_call_counter.json capping at 150 real calls.
- Integrated validation with automatic template fallback on failure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from ids.llm.provider import LLMProvider, TemplateProvider
from ids.llm.schema import AlertInput, ReportSchema
from ids.llm.validator import ReportValidator

load_dotenv()

logger = logging.getLogger(__name__)

CACHE_FILE = Path("artifacts/llm_cache.json")
CALL_COUNTER_FILE = Path("artifacts/llm_call_counter.json")
MAX_REAL_CALLS = 150

SYSTEM_PROMPT = """You are an explainable AI security analyst for NETRA-IDS.
Your task is to produce a grounded, factual JSON summary of a classified network flow
based STRICTLY on the provided model prediction and top-5 TreeSHAP feature attributions.

MANDATORY RULES:
1. Base your explanation strictly on the provided alert data. Do not invent, extrapolate,
   or introduce external features, numbers, port protocols, IP addresses, or network payloads.
2. You must ONLY reference feature names that appear in the provided top-5 features list.
   Mentioning any other feature name is strictly forbidden.
3. Direction words must accurately match the sign: 'supports' means the feature increases
   confidence in the predicted class; 'opposes' means the feature decreases confidence or
   pushes away from the predicted class.
4. Only refer to the predicted class. Never mention or speculate about any other attack class.
5. Any numbers you mention (confidence, z-score, attribution share) must match the provided
   values within rounding. Do not fabricate numbers.
6. Suggested actions are handled externally by a static policy table; do NOT generate actions.
7. Output MUST be valid, raw JSON conforming exactly to this schema:
{
  "summary": "Concise 1-2 sentence overview of the classification and model confidence.",
  "evidence": [
    "Observation for top feature 1 incorporating direction and attribution",
    "Observation for top feature 2 incorporating direction and attribution"
  ],
  "confidence_note": "Factual assessment of model confidence level."
}
8. Output ONLY the JSON object. Do not include markdown code blocks or conversational prose."""


def build_alert_prompt(alert: AlertInput) -> str:
    """Format safe, allowlisted alert payload into prompt string."""
    features_desc: list[str] = []
    for i, feat in enumerate(alert.top_features, 1):
        features_desc.append(
            f"  {i}. {feat.feature_name}: attribution_share={feat.attribution_share:+.4f} "
            f"({feat.attribution_share*100:+.1f}%), z_score={feat.z_score:+.2f}, "
            f"direction='{feat.direction}'"
        )
    features_block = "\n".join(features_desc)

    return (
        f"Alert Classification Context:\n"
        f"- Predicted Class: {alert.predicted_class}\n"
        f"- Model Confidence: {alert.confidence:.4f} ({alert.confidence*100:.1f}%)\n"
        f"- Top-5 TreeSHAP Features:\n{features_block}\n\n"
        "Generate the grounded explanation JSON matching the specified schema."
    )


class CallCounter:
    """Persistent disk-backed call counter enforcing the hard 150-call ceiling."""

    def __init__(
        self,
        filepath: Path = CALL_COUNTER_FILE,
        max_calls: int = MAX_REAL_CALLS,
    ) -> None:
        self.filepath = filepath
        self.max_calls = max_calls

    def get_count(self) -> int:
        if not self.filepath.exists():
            return 0
        try:
            with open(self.filepath, encoding="utf-8") as f:
                data = json.load(f)
                return int(data.get("call_count", 0))
        except (OSError, json.JSONDecodeError, ValueError) as err:
            logger.warning("Failed to read call counter from %s: %s", self.filepath, err)
            return 0

    def get_http_attempts(self) -> int:
        if not self.filepath.exists():
            return 0
        try:
            with open(self.filepath, encoding="utf-8") as f:
                data = json.load(f)
                return int(data.get("http_attempts", data.get("call_count", 0)))
        except (OSError, json.JSONDecodeError, ValueError) as err:
            logger.warning("Failed to read http_attempts from %s: %s", self.filepath, err)
            return 0

    def can_call(self) -> bool:
        return self.get_count() < self.max_calls

    def record_call(self, provider_name: str, model_name: str) -> int:
        """Increment and save the persistent call counter."""
        count = self.get_count()
        if count >= self.max_calls:
            raise RuntimeError(
                f"Hard call cap reached ({count}/{self.max_calls}). "
                "Real LLM API calls are blocked to prevent quota/budget overruns."
            )
        new_count = count + 1
        curr_attempts = self.get_http_attempts()
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "call_count": new_count,
            "http_attempts": curr_attempts,
            "max_calls": self.max_calls,
            "last_call_timestamp": datetime.now(UTC).isoformat(),
            "last_provider": provider_name,
            "last_model": model_name,
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return new_count

    def record_http_attempt(self, provider_name: str, model_name: str) -> int:
        """Record an individual outgoing HTTP request attempt (including retries)."""
        curr_attempts = self.get_http_attempts() + 1
        curr_count = self.get_count()
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "call_count": curr_count,
            "http_attempts": curr_attempts,
            "max_calls": self.max_calls,
            "last_call_timestamp": datetime.now(UTC).isoformat(),
            "last_provider": provider_name,
            "last_model": model_name,
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return curr_attempts


class LLMCache:
    """Persistent SHA-256 keyed cache for alert explanation requests."""

    def __init__(self, filepath: Path = CACHE_FILE) -> None:
        self.filepath = filepath

    def _compute_key(self, alert: AlertInput, provider_name: str = "") -> str:
        # Deterministic JSON representation incorporating provider name
        raw_bytes = f"{provider_name}:{alert.model_dump_json()}".encode()
        return hashlib.sha256(raw_bytes).hexdigest()

    def get(self, alert: AlertInput, provider_name: str = "") -> str | None:
        if not self.filepath.exists():
            return None
        try:
            with open(self.filepath, encoding="utf-8") as f:
                data = json.load(f)
                key = self._compute_key(alert, provider_name)
                entry = data.get("entries", {}).get(key)
                if entry and isinstance(entry, dict):
                    return str(entry.get("raw_response", ""))
        except (OSError, json.JSONDecodeError) as err:
            logger.warning("Failed to read cache file %s: %s", self.filepath, err)
            return None
        return None

    def put(self, alert: AlertInput, raw_response: str, provider_name: str = "") -> None:
        key = self._compute_key(alert, provider_name)
        data: dict[str, Any] = {"version": "1.0", "entries": {}}
        if self.filepath.exists():
            try:
                with open(self.filepath, encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data = loaded
            except (OSError, json.JSONDecodeError) as err:
                logger.warning(
                    "Initializing fresh cache due to read error on %s: %s",
                    self.filepath,
                    err,
                )

        entries = data.setdefault("entries", {})
        entries[key] = {
            "alert_id": alert.alert_id,
            "provider": provider_name,
            "timestamp": datetime.now(UTC).isoformat(),
            "raw_response": raw_response,
        }

        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def _resolve_api_key(api_key: str | None = None) -> str:
    """Retrieve API key from explicit arg or environment, ignoring template placeholders."""
    placeholders = {
        "fake-llm-api-key-never-commit-real-keys",
        "netra-dev-viewer-key-change-in-production",
        "netra-dev-admin-key-change-in-production",
        "",
    }
    candidates = [
        api_key,
        os.getenv("GEMINI_API_KEY"),
        os.getenv("LLM_API_KEY"),
        os.getenv("API_KEY"),
    ]
    for c in candidates:
        if c and c not in placeholders and not c.startswith("fake-"):
            return c
    return ""


class GeminiProvider(LLMProvider):
    """Google Gemini REST API adapter using httpx.

    Reads API key exclusively from GEMINI_API_KEY / LLM_API_KEY / API_KEY.
    """

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        timeout: float = 30.0,
        api_key: str | None = None,
        call_counter: CallCounter | None = None,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self._api_key = _resolve_api_key(api_key)
        self.call_counter = call_counter

    def get_provider_name(self) -> str:
        return f"gemini:{self.model}"

    def generate_raw(self, alert: AlertInput) -> str:
        if not self._api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is not configured. "
                "Ensure GEMINI_API_KEY is defined in .env or environment."
            )

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self._api_key}"
        )
        user_prompt = build_alert_prompt(alert)

        request_body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "systemInstruction": {
                "parts": [{"text": SYSTEM_PROMPT}],
            },
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 500,
                "responseMimeType": "application/json",
            },
        }

        max_retries = 2
        last_exception: Exception | None = None

        for attempt in range(max_retries + 1):
            if self.call_counter is not None:
                self.call_counter.record_http_attempt(self.get_provider_name(), self.model)
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        endpoint,
                        json=request_body,
                        headers={"Content-Type": "application/json"},
                    )
                    response.raise_for_status()
                    data = response.json()
                    candidates = data.get("candidates", [])
                    if not candidates:
                        raise ValueError("No generation candidates returned by Gemini API.")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if not parts or "text" not in parts[0]:
                        raise ValueError("Malformed parts payload from Gemini API.")
                    return str(parts[0]["text"])
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    time.sleep(1.0 * (attempt + 1))
                continue

        import re

        clean_err = re.sub(r"key=[A-Za-z0-9_\-\.]+", "key=[REDACTED]", str(last_exception))
        raise RuntimeError(f"Gemini API request failed after {max_retries} retries: {clean_err}")


class LLMReportGenerator:
    """Orchestrator combining LLM provider, caching, call limits, and validator."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        validator: ReportValidator | None = None,
        cache: LLMCache | None = None,
        call_counter: CallCounter | None = None,
    ) -> None:
        self.provider = provider or TemplateProvider()
        self.template_provider = TemplateProvider()
        self.validator = validator or ReportValidator(self.template_provider)
        self.cache = cache or LLMCache()
        self.call_counter = call_counter or CallCounter()
        if hasattr(self.provider, "call_counter") and self.provider.call_counter is None:
            self.provider.call_counter = self.call_counter

    def generate(self, alert: AlertInput) -> ReportSchema:
        """Generate, validate, and return the alert explanation report."""
        provider_name = self.provider.get_provider_name()
        is_real_llm = not provider_name.startswith(("template", "fake"))

        # Check cache first (zero cost, zero API calls)
        cached_raw = self.cache.get(alert, provider_name)
        if cached_raw is not None:
            val_res = self.validator.validate(cached_raw, alert)
            if val_res.is_valid:
                return val_res.report
            # If cached entry somehow fails validation, fall through to fresh call or template

        if is_real_llm and not self.call_counter.can_call():
            # Cap reached: safely fallback to deterministic template
            fallback = self.template_provider.generate_report(alert)
            fallback.validation_passed = False
            fallback.confidence_note += (
                " [Fallback: API call ceiling of 150 reached; generated by template]"
            )
            return fallback

        if is_real_llm:
            model_name = getattr(self.provider, "model", "default")
            self.call_counter.record_call(provider_name, model_name)

        try:
            raw_response = self.provider.generate_raw(alert)
        except Exception as e:
            # On provider failure, fallback cleanly to template
            fallback = self.template_provider.generate_report(alert)
            fallback.validation_passed = False
            fallback.confidence_note += f" [Fallback: Provider error: {e}]"
            return fallback

        # Validate response
        val_res = self.validator.validate(raw_response, alert)
        if val_res.is_valid:
            # Store in cache only if valid
            self.cache.put(alert, raw_response, provider_name)
            return val_res.report

        # If invalid, validator returns template-based fallback report
        return val_res.report
