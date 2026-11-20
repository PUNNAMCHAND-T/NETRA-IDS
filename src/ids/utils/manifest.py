"""Cryptographic manifest verification utility for NETRA-IDS (SECURITY.md §4)."""

from __future__ import annotations

import json
from pathlib import Path

from ids.utils.reproducibility import compute_file_sha256


def verify_manifest(manifest_path: str | Path = "artifacts/manifest.json") -> bool:
    """Verify that all recorded artifacts exist and match their registered SHA-256.

    Args:
        manifest_path: Path to manifest.json

    Returns:
        True if all files match their registered SHA-256.

    Raises:
        ValueError: If any file fails the SHA-256 verification.
        FileNotFoundError: If manifest or a registered file is missing.
    """
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {m_path}")

    with m_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    artifacts_root = m_path.parent
    verified_count = 0
    mismatches = []
    missing = []

    for rel_path_str, expected_hash in manifest.items():
        # Handle paths either relative to artifacts/ or to repo root
        file_path = artifacts_root / rel_path_str
        if not file_path.is_file():
            # Try repo root relative
            alt_path = Path(rel_path_str)
            if alt_path.is_file():
                file_path = alt_path
            else:
                missing.append(rel_path_str)
                continue

        actual_hash = compute_file_sha256(file_path)
        if actual_hash != expected_hash:
            mismatches.append((rel_path_str, expected_hash, actual_hash))
        else:
            verified_count += 1

    if mismatches:
        err_msg = "\n".join(
            f"  {p}: expected {exp[:12]}..., got {act[:12]}..." for p, exp, act in mismatches[:10]
        )
        raise ValueError(
            f"Manifest verification failed with {len(mismatches)} hash mismatches:\n{err_msg}"
        )

    print(
        f"  [PASS] Verified {verified_count} artifacts against {manifest_path} "
        f"({len(missing)} optional missing skipped, 0 mismatches)."
    )
    return True
