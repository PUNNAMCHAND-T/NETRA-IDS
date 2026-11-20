"""Audit frontend and distribution bundles for secrets leakage.
Never prints or logs secret values; only variable names and lengths.
Fails with exit code 1 if any secret is discovered in source or dist.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DOTENV_PATH = ROOT_DIR / ".env"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
FRONTEND_SRC = ROOT_DIR / "frontend" / "src"

SECRET_KEY_NAMES = {
    "GEMINI_API_KEY",
    "API_KEY",
    "ADMIN_API_KEY",
    "VIEWER_API_KEY",
    "NETRA_ADMIN_API_KEY",
    "NETRA_VIEWER_API_KEY",
    "JWT_SECRET",
    "SECRET_KEY",
    "PASSWORD",
}


def load_secret_values() -> list[tuple[str, str]]:
    """Load secret values from .env without printing them."""
    secrets: list[tuple[str, str]] = []
    if not DOTENV_PATH.exists():
        return secrets

    with DOTENV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip("\"' ")
            # Only track actual credentials matching secret keywords
            if (
                any(s in k.upper() for s in ("KEY", "SECRET", "TOKEN", "PASS"))
                and len(v) >= 12
                and not v.startswith("placeholder")
                and not v.startswith("http")
            ):
                secrets.append((k, v))
    return secrets


def audit_directory(dir_path: Path, secrets: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Scan directory files for presence of secret substrings."""
    violations: list[tuple[str, str]] = []
    if not dir_path.exists():
        return violations

    for p in dir_path.rglob("*"):
        if not p.is_file() or p.name.endswith(".map"):
            continue
        try:
            content_bytes = p.read_bytes()
            for key_name, secret_val in secrets:
                if secret_val.encode("utf-8") in content_bytes:
                    violations.append((key_name, str(p.relative_to(ROOT_DIR))))
        except (OSError, UnicodeDecodeError):
            continue
    return violations


def main() -> int:
    secrets = load_secret_values()
    print(
        f"Auditing against {len(secrets)} credential secrets from .env "
        f"(key names: {[k for k, _ in secrets]}, lengths: {[len(v) for _, v in secrets]})"
    )

    # 1. Audit frontend/src
    src_violations = audit_directory(FRONTEND_SRC, secrets)
    # 2. Audit frontend/dist
    dist_violations = audit_directory(FRONTEND_DIST, secrets)

    total_violations = len(src_violations) + len(dist_violations)
    if total_violations > 0:
        print(f"FAILED: Found {total_violations} secret leakage violation(s):")
        for k_name, file_rel in src_violations:
            print(f"  - Key [{k_name}] leaked in source file: {file_rel}")
        for k_name, file_rel in dist_violations:
            print(f"  - Key [{k_name}] leaked in distribution file: {file_rel}")
        return 1

    print("SUCCESS: 0 secret leaks found across frontend source and dist bundles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
