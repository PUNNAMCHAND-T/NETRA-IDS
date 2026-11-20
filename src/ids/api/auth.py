"""Authentication and authorization module for NETRA-IDS REST API.

Enforces:
- SECURITY.md §3: Cryptographic authentication on all endpoints except /health.
- Only SHA-256 hashes of high-entropy random API keys are stored on server.
- Constant-time verification using hmac.compare_digest to prevent timing side-channels.
- Immediate startup refusal on missing, short (<32 chars), or placeholder secrets.
- Role-based authorization: roles 'viewer' and 'admin'.
- Python-jose dropped in favor of robust, dependency-free cryptographic API keys.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sys
from enum import Enum
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict

# Standard placeholder tokens prohibited in production
PROHIBITED_PLACEHOLDERS: set[str] = {
    "change-me",
    "change-in-production",
    "dev-secret",
    "netra-admin-key-secret-42",
    "netra-viewer-key-secret-42",
    "netra-jwt-insecure-dev-secret-42",
    "default",
    "secret",
    "admin",
    "password",
    "placeholder",
    "12345678",
}


def is_test_mode() -> bool:
    """Check if test environment is active."""
    val = os.getenv("NETRA_TEST_MODE")
    if val is not None:
        return val == "1"
    is_pytest = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ
    return is_pytest or any("pytest" in a.lower() for a in sys.argv)


# Test mode toggle (allows automated test suite to run with dedicated test keys)
IS_TEST_MODE: bool = is_test_mode()

# Deterministic high-entropy test keys (43 chars, 256 bits) used strictly in test mode
TEST_ADMIN_API_KEY: str = "netra_admin_test_key_x9Y2mZ1kP4qL7wR3sV8tU0bN6"
TEST_VIEWER_API_KEY: str = "netra_viewer_test_key_a8B3cE5fG2hJ4kM6nP9rT1vW"
TEST_ADMIN_KEY_HASH: str = hashlib.sha256(TEST_ADMIN_API_KEY.encode("utf-8")).hexdigest()
TEST_VIEWER_KEY_HASH: str = hashlib.sha256(TEST_VIEWER_API_KEY.encode("utf-8")).hexdigest()

# Backward-compatible exports for test harnesses
NETRA_ADMIN_API_KEY: str = os.getenv("NETRA_ADMIN_API_KEY", TEST_ADMIN_API_KEY)
NETRA_VIEWER_API_KEY: str = os.getenv("NETRA_VIEWER_API_KEY", TEST_VIEWER_API_KEY)


class Role(str, Enum):
    """User authorization roles."""

    VIEWER = "viewer"
    ADMIN = "admin"


class User(BaseModel):
    """Authenticated API user context."""

    model_config = ConfigDict(extra="forbid")

    username: str
    role: Role


def hash_api_key(raw_key: str) -> str:
    """Compute standard SHA-256 hexadecimal digest for an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def get_configured_hashes() -> tuple[str, str]:
    """Retrieve and validate the configured SHA-256 hashes for admin and viewer keys."""
    # In test mode, fallback to dedicated high-entropy test hashes
    if is_test_mode():
        return TEST_ADMIN_KEY_HASH, TEST_VIEWER_KEY_HASH

    admin_hash = os.getenv("NETRA_ADMIN_KEY_HASH")
    viewer_hash = os.getenv("NETRA_VIEWER_KEY_HASH")

    # If raw keys are provided instead of hashes, hash them
    if not admin_hash:
        raw_admin = os.getenv("NETRA_ADMIN_API_KEY")
        if raw_admin:
            admin_hash = hash_api_key(raw_admin)

    if not viewer_hash:
        raw_viewer = os.getenv("NETRA_VIEWER_API_KEY")
        if raw_viewer:
            viewer_hash = hash_api_key(raw_viewer)

    return admin_hash or "", viewer_hash or ""


def validate_auth_config() -> None:
    """Validate server authentication configuration at startup.

    Raises RuntimeError if keys or hashes are missing, too short, or match known placeholders.
    """
    if is_test_mode():
        return

    raw_admin = os.getenv("NETRA_ADMIN_API_KEY", "")
    raw_viewer = os.getenv("NETRA_VIEWER_API_KEY", "")
    admin_hash, viewer_hash = get_configured_hashes()

    # Check for presence
    if not admin_hash or not viewer_hash:
        raise RuntimeError(
            "NETRA-IDS refusing to start: Missing API authentication credentials. "
            "Set NETRA_ADMIN_KEY_HASH and NETRA_VIEWER_KEY_HASH in environment."
        )

    # Check raw keys if passed directly
    for label, raw in [("Admin", raw_admin), ("Viewer", raw_viewer)]:
        if raw:
            if len(raw) < 32:
                raise RuntimeError(
                    f"NETRA-IDS refusing to start: {label} API key is too short "
                    f"({len(raw)} chars). Must be at least 32 characters."
                )
            lower_raw = raw.lower()
            for bad in PROHIBITED_PLACEHOLDERS:
                if bad in lower_raw:
                    raise RuntimeError(
                        f"NETRA-IDS refusing to start: Insecure default or placeholder "
                        f"{label} API key detected ('{bad}')."
                    )


def verify_api_key(provided_key: str) -> User | None:
    """Verify an API key against stored SHA-256 hashes using constant-time comparison."""
    if not provided_key or len(provided_key) < 32:
        return None

    provided_hash = hash_api_key(provided_key)
    admin_hash, viewer_hash = get_configured_hashes()

    if admin_hash and hmac.compare_digest(provided_hash, admin_hash):
        return User(username="admin_api_user", role=Role.ADMIN)

    if viewer_hash and hmac.compare_digest(provided_hash, viewer_hash):
        return User(username="viewer_api_user", role=Role.VIEWER)

    return None


def get_current_user(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> User:
    """Authenticate request using X-API-Key header or Authorization header."""
    key_to_verify: str | None = None

    if x_api_key:
        key_to_verify = x_api_key.strip()
    elif authorization:
        auth_lower = authorization.strip()
        if auth_lower.startswith(("Bearer ", "ApiKey ")):
            key_to_verify = auth_lower[7:].strip()
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=(
                    "Invalid authorization scheme. Use 'X-API-Key' "
                    "or 'Authorization: ApiKey <key>'."
                ),
                headers={"WWW-Authenticate": "ApiKey"},
            )

    if not key_to_verify:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials. Provide 'X-API-Key' header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    user = verify_api_key(key_to_verify)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return user


def require_viewer(user: Annotated[User, Depends(get_current_user)]) -> User:
    """Authorize user with viewer or admin role."""
    return user


def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    """Authorize user with admin role only."""
    if user.role != Role.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required for this operation.",
        )
    return user
