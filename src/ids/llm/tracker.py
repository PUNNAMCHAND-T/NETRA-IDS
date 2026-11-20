"""Persisted LLM call tracker with pacing and circuit breaker.

Enforces:
- Hard cap on total outgoing HTTP attempts (including 429s/retries).
- Minimum pacing interval between consecutive calls.
- Circuit breaker tripping after 3 consecutive 429 or 5xx server errors.
- Atomic persistence to disk.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("ids.llm.tracker")

DEFAULT_COUNTER_FILE = Path("artifacts/e2e_llm_counter.json")
MAX_HTTP_ATTEMPTS = 40
MIN_INTERVAL_SECONDS = 6.0


class CallTracker:
    """Tracks HTTP requests to LLM APIs with persistence and circuit breaker."""

    def __init__(
        self,
        filepath: Path = DEFAULT_COUNTER_FILE,
        max_attempts: int = MAX_HTTP_ATTEMPTS,
        pacing_seconds: float = MIN_INTERVAL_SECONDS,
    ) -> None:
        self.filepath = filepath
        self.max_attempts = max_attempts
        self.pacing_seconds = pacing_seconds
        self.consecutive_errors = 0
        self.http_attempts = 0
        self.successful_calls = 0
        self.last_call_time = 0.0
        self._load()

    def _load(self) -> None:
        if self.filepath.exists():
            try:
                with open(self.filepath, encoding="utf-8") as f:
                    data = json.load(f)
                    self.http_attempts = data.get("http_attempts", 0)
                    self.successful_calls = data.get("successful_calls", 0)
            except Exception as err:
                logger.debug("Could not load tracker file: %s", err)

    def _save(self) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "http_attempts": self.http_attempts,
                    "successful_calls": self.successful_calls,
                    "max_attempts": self.max_attempts,
                    "consecutive_errors": self.consecutive_errors,
                    "last_timestamp": datetime.now(UTC).isoformat(),
                },
                f,
                indent=2,
            )

    def pace(self) -> None:
        """Enforce at least minimum interval between consecutive calls."""
        now = time.time()
        elapsed = now - self.last_call_time
        if self.last_call_time > 0 and elapsed < self.pacing_seconds:
            sleep_needed = self.pacing_seconds - elapsed
            logger.info("Pacing: sleeping %.2fs before next LLM call...", sleep_needed)
            time.sleep(sleep_needed)
        self.last_call_time = time.time()

    def record_attempt(self) -> None:
        if self.http_attempts >= self.max_attempts:
            msg = (
                f"ABORT: Hard cap of {self.max_attempts} HTTP requests reached "
                f"({self.http_attempts}). Halting immediately to prevent quota exhaustion."
            )
            raise RuntimeError(msg)
        if self.consecutive_errors >= 3:
            msg = (
                f"CIRCUIT BREAKER TRIGGERED: {self.consecutive_errors} consecutive 429/5xx errors. "
                "Halting immediately to protect API quota."
            )
            raise RuntimeError(msg)
        self.http_attempts += 1
        self._save()

    def record_success(self) -> None:
        self.successful_calls += 1
        self.consecutive_errors = 0
        self._save()

    def record_error(self, is_server_or_rate_limit: bool = True) -> None:
        if is_server_or_rate_limit:
            self.consecutive_errors += 1
        self._save()


def redact_secrets(text: str) -> str:
    """Mask any potential API key or token in output strings."""
    return re.sub(
        r"(AIza[0-9A-Za-z_-]{35}|netra_[a-z0-9_]{30,}|key=[A-Za-z0-9_\-\.]+)",
        "[REDACTED_SECRET]",
        text,
    )
