"""Security test verifying zero secret leakage into frontend source or distribution bundles."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DOTENV_PATH = ROOT_DIR / ".env"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
FRONTEND_SRC = ROOT_DIR / "frontend" / "src"


def _load_secret_values() -> list[tuple[str, str]]:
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
            if (
                any(s in k.upper() for s in ("KEY", "SECRET", "TOKEN", "PASS"))
                and len(v) >= 12
                and not v.startswith("placeholder")
                and not v.startswith("http")
            ):
                secrets.append((k, v))
    return secrets


def _audit_directory(dir_path: Path, secrets: list[tuple[str, str]]) -> list[tuple[str, str]]:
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
            pass
    return violations


def test_zero_secrets_leaked_into_frontend_source_or_dist() -> None:
    """Ensure no secrets from .env appear in frontend/src or frontend/dist."""
    secrets = _load_secret_values()
    if not secrets:
        return

    src_leaks = _audit_directory(FRONTEND_SRC, secrets)
    dist_leaks = _audit_directory(FRONTEND_DIST, secrets)
    all_leaks = src_leaks + dist_leaks

    assert len(all_leaks) == 0, f"Detected secret leakage in frontend bundles: {all_leaks}"
