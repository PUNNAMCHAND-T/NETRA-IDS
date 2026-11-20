"""Download and integrity check for the NSL-KDD benchmark dataset.

Downloads official NSL-KDD dataset files over HTTPS and verifies SHA-256 hashes.
Adheres to AGENTS.md rules and SECURITY.md §4 (data integrity).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
from pathlib import Path
from urllib.parse import urlsplit

NSL_KDD_URLS: dict[str, str] = {
    "KDDTrain+.txt": ("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"),
    "KDDTest+.txt": ("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"),
    "KDDTrain+_20Percent.txt": (
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B_20Percent.txt"
    ),
    "KDDTest-21.txt": ("https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest-21.txt"),
}

EXPECTED_SHA256: dict[str, str] = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
    "KDDTrain+_20Percent.txt": ("ef57d603e5cbb483f99a531e2ecfa9b244d326f59c88be2bf2cbb4d974ff76b0"),
    "KDDTest-21.txt": ("3d11b8163f9ef21bf63aa019a8f4c2813c9b74070a2569c73336c5357805177b"),
}


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 checksum of a file in 64KB blocks."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str, dest_path: Path, expected_sha256: str | None = None) -> bool:
    """Download a file securely over HTTPS with SHA-256 validation."""
    parsed = urlsplit(url)
    if parsed.scheme != "https":
        raise ValueError(f"Insecure scheme: {parsed.scheme}. Only HTTPS is permitted.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        actual_sha = compute_sha256(dest_path)
        if expected_sha256 and actual_sha == expected_sha256:
            short_sha = actual_sha[:12]
            print(f"[OK] {dest_path.name} exists with valid SHA-256 ({short_sha}...).")
            return True
        print(f"[RE-DOWNLOAD] {dest_path.name} exists but hash mismatch. Redownloading...")

    temp_path = dest_path.with_suffix(".tmp")
    print(f"Downloading {dest_path.name} from {url}...")
    try:
        conn = http.client.HTTPSConnection(parsed.netloc, timeout=60)
        req_path = parsed.path
        if parsed.query:
            req_path = f"{req_path}?{parsed.query}"
        conn.request(
            "GET",
            req_path,
            headers={"User-Agent": "Mozilla/5.0 NETRA-IDS/0.1.0"},
        )
        response = conn.getresponse()
        if response.status != 200:
            print(f"[ERROR] HTTP status {response.status} for {url}", file=sys.stderr)
            conn.close()
            return False

        with temp_path.open("wb") as out_file:
            while chunk := response.read(65536):
                out_file.write(chunk)
        conn.close()

        actual_sha = compute_sha256(temp_path)
        if expected_sha256 and actual_sha != expected_sha256:
            temp_path.unlink(missing_ok=True)
            print(
                f"[ERROR] SHA-256 mismatch for {dest_path.name}!\n"
                f"  Expected: {expected_sha256}\n"
                f"  Actual:   {actual_sha}",
                file=sys.stderr,
            )
            return False

        temp_path.replace(dest_path)
        print(f"[SUCCESS] Downloaded {dest_path.name} (SHA-256: {actual_sha}).")
        return True
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        print(f"[ERROR] Failed downloading {dest_path.name}: {exc}", file=sys.stderr)
        return False


def download_nsl_kdd(
    dest_dir: Path,
    include_subsets: bool = False,
    verify_only: bool = False,
) -> bool:
    """Download and verify NSL-KDD files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    targets = ["KDDTrain+.txt", "KDDTest+.txt"]
    if include_subsets:
        targets.extend(["KDDTrain+_20Percent.txt", "KDDTest-21.txt"])

    all_ok = True
    for filename in targets:
        filepath = dest_dir / filename
        expected = EXPECTED_SHA256.get(filename)

        if verify_only:
            if not filepath.exists():
                print(f"[FAIL] Missing {filename}", file=sys.stderr)
                all_ok = False
            else:
                actual = compute_sha256(filepath)
                if expected and actual == expected:
                    print(f"[PASS] {filename}: SHA-256 verified ({actual}).")
                else:
                    print(f"[FAIL] {filename}: Hash mismatch (actual {actual}).", file=sys.stderr)
                    all_ok = False
        else:
            url = NSL_KDD_URLS[filename]
            ok = download_file(url, filepath, expected)
            if not ok:
                all_ok = False

    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify the NSL-KDD dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/nsl_kdd"),
        help="Destination directory (default: data/nsl_kdd)",
    )
    parser.add_argument(
        "--include-subsets",
        action="store_true",
        help="Also download 20%% training and test-21 subsets",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify hashes of existing files without downloading",
    )
    args = parser.parse_args()

    success = download_nsl_kdd(
        dest_dir=args.data_dir,
        include_subsets=args.include_subsets,
        verify_only=args.verify_only,
    )
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
