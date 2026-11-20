"""Shared test fixtures for NETRA-IDS test suite."""

from __future__ import annotations

import gc
import os
from collections.abc import Generator

import pytest

# Ensure NETRA_TEST_MODE is enabled during automated testing
os.environ.setdefault("NETRA_TEST_MODE", "1")


@pytest.fixture(autouse=True)
def auto_garbage_collect() -> Generator[None, None, None]:
    """Run garbage collection after every test to maintain peak memory < 4 GB."""
    yield
    gc.collect()
