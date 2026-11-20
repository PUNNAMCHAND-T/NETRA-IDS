#!/usr/bin/env python3
"""Generate build info with cryptographic numbers hash and git commit state.

Executed during frontend pre-build to guarantee that:
1. `numbersSha256` is dynamically computed from actual benchmark and data files.
2. `gitCommit` reflects `git rev-parse --short HEAD` (+ '-dirty' if uncommitted).
3. `buildTime` reflects exact build timestamp in UTC.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_SRC = ROOT_DIR / "frontend" / "src"
BUILD_INFO_FILE = FRONTEND_SRC / "buildInfo.json"

NUMBERS_FILES = [
    FRONTEND_SRC / "api" / "benchmarksData.json",
    FRONTEND_SRC / "api" / "limitsData.json",
    FRONTEND_SRC / "api" / "globalImportance.json",
    FRONTEND_SRC / "data" / "curated_examples.json",
]


def compute_numbers_hash(files: list[Path]) -> str:
    """Compute SHA-256 digest of concatenated canonical content of numbers files."""
    hasher = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.name):
        if f.is_file():
            content = f.read_bytes()
            # Normalize line endings to LF before hashing
            normalized = content.replace(b"\r\n", b"\n")
            hasher.update(f.name.encode("utf-8") + b":")
            hasher.update(normalized)
    return hasher.hexdigest()[:12]


def get_git_commit() -> str:
    """Get short git commit hash, appending '-dirty' if working tree is uncommitted."""
    git_bin = shutil.which("git")
    if not git_bin:
        return "unknown"
    try:
        commit = subprocess.check_output(  # noqa: S603 - verified safe path from shutil.which
            [git_bin, "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(  # noqa: S603 - verified safe path from shutil.which
            [git_bin, "status", "--porcelain"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        # Ignore untracked buildInfo.json changes when checking dirty state
        status_lines = [line for line in status.splitlines() if "buildInfo.json" not in line]
        if status_lines:
            commit += "-dirty"
        return commit
    except Exception:
        return "unknown"


def generate_build_info() -> dict[str, str]:
    """Generate and write build info json."""
    numbers_hash = compute_numbers_hash(NUMBERS_FILES)
    commit = get_git_commit()
    build_time = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    info = {
        "numbersSha256": numbers_hash,
        "gitCommit": commit,
        "buildTime": build_time,
    }

    BUILD_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
    with BUILD_INFO_FILE.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"[build_info] Numbers SHA-256: {numbers_hash} | Commit: {commit} | Time: {build_time}")
    return info


if __name__ == "__main__":
    generate_build_info()
