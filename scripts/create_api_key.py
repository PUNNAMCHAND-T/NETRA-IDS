"""CLI utility to generate high-entropy API keys and their SHA-256 digests.

Adheres to:
- docs/SECURITY.md §3: API keys stored only as cryptographic SHA-256 hashes.
- AGENTS.md Rule H15: Secrets are never logged or committed.
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
import sys


def generate_key(role: str) -> tuple[str, str]:
    """Generate a high-entropy random key and its SHA-256 hex digest.

    Returns:
        (raw_key, sha256_hash)
    """
    # 32 random bytes = 256 bits of entropy, URL-safe base64 encoded (~43 chars)
    raw_key = secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    return raw_key, key_hash


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate NETRA-IDS API keys.")
    parser.add_argument(
        "--role",
        choices=["admin", "viewer"],
        default="viewer",
        help="Authorization role for the key (admin or viewer)",
    )
    args = parser.parse_args()

    raw_key, key_hash = generate_key(args.role)
    env_var_name = f"NETRA_{args.role.upper()}_KEY_HASH"

    print("=" * 64)
    print("      NETRA-IDS SECURE API KEY GENERATOR")
    print("=" * 64)
    print(f"Role: {args.role.upper()}")
    print("-" * 64)
    print("PLAINTEXT API KEY (COPY NOW — IT WILL NEVER BE SHOWN AGAIN):")
    print(f"\n  {raw_key}\n")
    print("-" * 64)
    print("SHA-256 HASH (STORE THIS IN YOUR .env FILE OR SERVER ENVIRONMENT):")
    print(f"\n  {env_var_name}={key_hash}\n")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
