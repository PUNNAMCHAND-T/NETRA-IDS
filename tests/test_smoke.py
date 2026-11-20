"""Smoke test: verify that the package can be imported."""

import ids
import ids.api
import ids.data
import ids.explain
import ids.llm
import ids.metrics
import ids.models


def test_ids_package_imports() -> None:
    """Check that the top-level package and all subpackages import."""
    assert ids.__version__ == "0.1.0"
    assert ids.data is not None
    assert ids.models is not None
    assert ids.explain is not None
    assert ids.metrics is not None
    assert ids.llm is not None
    assert ids.api is not None
