"""Model integrity security tests verifying SECURITY.md §4 and §8.

Verifies:
- Item 4: A tampered model file fails the SHA-256 check and is not loaded.
- Rule H16: pickle/joblib files are verified before loading to prevent malicious unpickling.
- Startup integrity verification against artifacts/manifest.json halts server on mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ids.api.app import create_app
from ids.api.dependencies import ModelRegistry, _safe_load_joblib


def test_security_item_4_all_saved_models_pass_integrity_check() -> None:
    """Requirement 4: All production model files pass SHA-256 manifest verification."""
    registry = ModelRegistry()
    verified = registry.verify_all_models_integrity()

    # 1 preprocessor + 1 svm + 1 rf_multi + 11 rf_ova + 1 xgb_multi + 11 xgb_ova
    # + 1 dnn_multi + 11 dnn_ova = 38 model artifacts
    assert len(verified) >= 38
    for rel_path, digest in verified.items():
        assert len(digest) == 64, f"Invalid SHA-256 hex digest for {rel_path}"
        assert rel_path in registry.manifest_path.read_text(encoding="utf-8")


def test_security_item_4_tampered_model_file_fails_sha256_and_is_not_loaded(
    tmp_path: Path,
) -> None:
    """Requirement 4: Tampered model weights fail hash check and are never loaded."""
    # Create an isolated mock model artifact directory
    mock_artifacts = tmp_path / "artifacts"
    mock_artifacts.mkdir(parents=True)
    manifest_file = tmp_path / "manifest.json"

    # Write a legitimate mock model file using joblib.dump and register its SHA-256
    model_file = mock_artifacts / "rf_multiclass.joblib"
    import joblib

    joblib.dump({"model": "dummy_trained_weights"}, model_file)

    from ids.utils.reproducibility import compute_file_sha256

    valid_sha = compute_file_sha256(model_file)
    manifest_dict = {
        "artifacts/rf_multiclass.joblib": valid_sha,
        "rf_multiclass.joblib": valid_sha,
    }
    manifest_file.write_text(json.dumps(manifest_dict), encoding="utf-8")

    # 1. Verification succeeds when untampered
    loaded = _safe_load_joblib(model_file, manifest_file)
    assert loaded == {"model": "dummy_trained_weights"}

    # 2. Attacker tampers with the model file (alters bytes)
    tampered_bytes = model_file.read_bytes() + b"_MALICIOUS_INJECTION"
    model_file.write_bytes(tampered_bytes)

    # 3. Safe joblib loader MUST reject tampered file without executing joblib.load
    with pytest.raises(ValueError, match="Integrity check failed.*SHA-256 mismatch"):
        _safe_load_joblib(model_file, manifest_file)


def test_security_item_4_unregistered_model_file_fails_check(tmp_path: Path) -> None:
    """Model file missing from manifest is rejected under Rule H16."""
    mock_artifacts = tmp_path / "artifacts"
    mock_artifacts.mkdir(parents=True)
    manifest_file = tmp_path / "manifest.json"

    model_file = mock_artifacts / "rf_multiclass.joblib"
    model_file.write_bytes(b"UNREGISTERED_MODEL_BYTES")

    # Empty manifest
    manifest_file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Integrity check failed.*not registered in manifest"):
        _safe_load_joblib(model_file, manifest_file)


def test_security_item_4_startup_fails_loudly_on_tampered_model(tmp_path: Path) -> None:
    """FastAPI startup halts immediately if any model file has an integrity violation."""
    # Copy manifest and artifacts to tmp_path to test startup failure safely
    mock_artifacts = tmp_path / "cic_ids2017"
    mock_artifacts.mkdir(parents=True)
    manifest_file = tmp_path / "manifest.json"

    # Write a corrupted preprocessor
    prep_file = mock_artifacts / "preprocessor.json"
    prep_file.write_text('{"tampered": true}', encoding="utf-8")
    dummy_sha = "0" * 64
    manifest_file.write_text(
        json.dumps({"preprocessor.json": dummy_sha}),
        encoding="utf-8",
    )

    tampered_registry = ModelRegistry(
        artifacts_dir=mock_artifacts,
        manifest_path=manifest_file,
    )

    # App creation with verify_on_startup MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="Model integrity violation"):
        create_app(model_registry=tampered_registry, verify_on_startup=True)
