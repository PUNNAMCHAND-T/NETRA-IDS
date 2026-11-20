"""Unit tests for seed reproducibility and experiment logging."""

import hashlib
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    get_git_commit_hash,
    set_seed,
)


def test_set_seed_deterministic() -> None:
    """Verify that set_seed ensures deterministic pseudo-random generation."""
    set_seed(1234)
    # S311 justified: testing pseudo-random generation reproducibility, not cryptographic secrets
    r1 = random.random()  # noqa: S311
    np1 = np.random.rand(5)
    t1 = torch.rand(5)

    set_seed(1234)
    r2 = random.random()  # noqa: S311
    np2 = np.random.rand(5)
    t2 = torch.rand(5)

    assert r1 == r2
    assert np.array_equal(np1, np2)
    assert torch.equal(t1, t2)


def test_get_git_commit_hash() -> None:
    """Verify git commit hash retrieval."""
    short_hash = get_git_commit_hash(short=True)
    assert isinstance(short_hash, str)
    assert len(short_hash) > 0
    assert short_hash != "unknown"


def test_compute_file_sha256(tmp_path: Path) -> None:
    """Verify SHA-256 hash computation against known output."""
    test_file = tmp_path / "sample.txt"
    test_file.write_bytes(b"netra-ids-verification-sample")

    expected = hashlib.sha256(b"netra-ids-verification-sample").hexdigest()
    computed = compute_file_sha256(test_file)
    assert computed == expected

    with pytest.raises(FileNotFoundError):
        compute_file_sha256(tmp_path / "non_existent.file")


def test_experiment_logger_flow() -> None:
    """Test experiment logging into a simulated ledger."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ledger_file = Path(tmpdir) / "EXPERIMENTS.md"
        ledger_file.write_text(
            "# EXPERIMENTS.md\n\n"
            "| Exp ID | Date | Git commit | Task | Dataset (+hash) | Model | Explainer | "
            "Seed | Config file | Key metrics (raw) | Artifact path | Notes |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
            "| E-000 | 2026-10-29 | abc1234 | T0.4 | dummy | dummy | none | 42 | "
            "configs/dummy.yaml | accuracy=n/a | artifacts/dummy/ | Logger smoke test |\n\n"
            "## Paper (for comparison only)\n",
            encoding="utf-8",
        )

        logger = ExperimentLogger(ledger_path=ledger_file)
        next_id = logger.get_next_exp_id()
        assert next_id == "E-001"

        assigned_id = logger.log(
            task="T0.4",
            dataset="test_data",
            model="RF",
            explainer="SHAP",
            seed=42,
            config_path="configs/dummy.yaml",
            key_metrics={"accuracy": 0.985, "f1_macro": 0.982},
            artifact_path="artifacts/test_run/",
            notes="Unit test experiment row",
            dataset_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )

        assert assigned_id == "E-001"
        assert logger.get_next_exp_id() == "E-002"

        updated_text = ledger_file.read_text(encoding="utf-8")
        assert "| E-001 |" in updated_text
        assert "RF" in updated_text
        assert "accuracy=0.985; f1_macro=0.982" in updated_text
        assert "## Paper (for comparison only)" in updated_text
