"""Streaming downloader for CSE-CIC-IDS2018 processed CSV files from AWS Open Data.

Adheres to:
- AGENTS.md Rule H1 (Exact verified sizes from AWS S3 ca-central-1 bucket).
- AGENTS.md Rule H18 (Offline public datasets only).
- Memory Safety: Streams in 1 MB chunks to maintain peak RSS < 50 MB on 8 GB laptop.
- Time Safety: --max-minutes flag to enforce strict execution limits.
- Resumability: Skips already-downloaded files matching expected sizes.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import httpx

S3_BASE_URL = (
    "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com"
    "/Processed+Traffic+Data+for+ML+Algorithms"
)

# Verified live S3 sizes from AWS Open Data registry (retrieved 2026-11-09)
EXPECTED_FILES: dict[str, int] = {
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv": 107_842_858,
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv": 209_249_758,
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv": 328_893_673,
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv": 333_723_605,
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv": 352_368_373,
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv": 358_223_333,
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv": 375_945_899,
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv": 382_636_202,
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv": 382_840_456,
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv": 4_054_925_350,
}

CHUNK_SIZE = 1024 * 1024  # 1 MiB stream buffer


def check_disk_space(target_dir: Path, min_free_gib: float = 15.0) -> None:
    """Ensure destination drive has sufficient free space."""
    total, used, free = shutil.disk_usage(target_dir)
    free_gib = free / (1024**3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient disk space on {target_dir.drive}: {free_gib:.2f} GiB available, "
            f"minimum required is {min_free_gib:.2f} GiB."
        )


def download_file(
    filename: str,
    expected_size: int,
    out_dir: Path,
    start_time: float,
    max_seconds: float,
) -> bool:
    """Download a single file in chunks with timeout checks and resumability.

    Returns True if file is fully downloaded/verified, False if timeout interrupted.
    """
    final_path = out_dir / filename
    part_path = out_dir / f"{filename}.part"

    # If already downloaded and complete, verify size and skip
    if final_path.exists():
        actual_size = final_path.stat().st_size
        if actual_size == expected_size:
            print(
                f"[SKIP] {filename} already exists and matches expected size "
                f"({actual_size:,} bytes).",
                flush=True,
            )
            return True
        print(
            f"[WARN] {filename} exists but size mismatch "
            f"({actual_size:,} vs {expected_size:,} bytes). Re-downloading.",
            flush=True,
        )

    encoded_name = urllib.parse.quote(filename)
    url = f"{S3_BASE_URL}/{encoded_name}"
    headers_base = {"User-Agent": "Mozilla/5.0 NETRA-IDS Academic Downloader"}

    max_retries = 5
    for attempt in range(1, max_retries + 1):
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            print(
                f"\n[TIMEOUT] Reached max-minutes limit ({max_seconds / 60:.1f}m) "
                f"during {filename}. Partial file saved at {part_path.name}.",
                flush=True,
            )
            return False

        existing_bytes = 0
        file_mode = "wb"
        headers = dict(headers_base)

        if part_path.exists():
            existing_bytes = part_path.stat().st_size
            if 0 < existing_bytes < expected_size:
                headers["Range"] = f"bytes={existing_bytes}-"
                file_mode = "ab"
                print(
                    f"[RESUME] Resuming {filename} from byte {existing_bytes:,} / "
                    f"{expected_size:,} ({existing_bytes / (1024**2):.1f} MiB)...",
                    flush=True,
                )
            elif existing_bytes >= expected_size:
                part_path.unlink()
                existing_bytes = 0

        if existing_bytes == 0 and attempt == 1:
            print(
                f"\n[DOWNLOAD] Starting {filename} ({expected_size / (1024**2):.2f} MiB)...",
                flush=True,
            )

        downloaded = existing_bytes
        last_report_time = time.time()

        try:
            with (
                httpx.Client(timeout=30.0, follow_redirects=True) as client,
                client.stream("GET", url, headers=headers) as resp,
            ):
                resp.raise_for_status()
                if resp.status_code == 200 and existing_bytes > 0:
                    # Server sent full content instead of partial; reset
                    file_mode = "wb"
                    downloaded = 0

                with open(part_path, file_mode) as f_out:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                        # Time limit check
                        elapsed = time.time() - start_time
                        if elapsed >= max_seconds:
                            print(
                                f"\n[TIMEOUT] Reached max-minutes limit ({max_seconds / 60:.1f}m) "
                                f"during {filename}. Partial file saved at {part_path.name} "
                                f"({downloaded:,} bytes).",
                                flush=True,
                            )
                            return False

                        f_out.write(chunk)
                        downloaded += len(chunk)

                        now = time.time()
                        if now - last_report_time >= 5.0 or downloaded == expected_size:
                            pct = (downloaded / expected_size) * 100 if expected_size > 0 else 0
                            mb = downloaded / (1024**2)
                            speed_mb = mb / (elapsed if elapsed > 0 else 1)
                            print(
                                f"  -> {filename}: {mb:.1f} / {expected_size / (1024**2):.1f} MiB "
                                f"({pct:.1f}%) | Avg speed: {speed_mb:.2f} MiB/s",
                                flush=True,
                            )
                            last_report_time = now

            # Verification after completion
            if downloaded == expected_size:
                if final_path.exists():
                    final_path.unlink()
                part_path.rename(final_path)
                print(
                    f"[COMPLETE] {filename} successfully downloaded and verified "
                    f"({downloaded:,} bytes).",
                    flush=True,
                )
                return True
            print(
                f"[WARN] Size mismatch for {filename}: got {downloaded} bytes, "
                f"expected {expected_size} bytes. Attempt {attempt}/{max_retries}.",
                flush=True,
            )

        except Exception as exc:
            print(
                f"[RETRY {attempt}/{max_retries}] Interrupted on {filename}: {exc}. "
                f"Backing off {attempt * 3}s...",
                flush=True,
            )
            time.sleep(attempt * 3.0)

    print(f"[ERROR] Exceeded max retries for {filename}.", flush=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CSE-CIC-IDS2018 processed CSV files.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/cse_cic_ids2018/raw",
        help="Target folder on Drive E: for downloaded CSVs.",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=25.0,
        help="Maximum runtime in minutes before graceful exit (Rule: < 30 min).",
    )
    parser.add_argument(
        "--single-file",
        type=str,
        default=None,
        help="Download only a specific file from the dataset (optional).",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Download core attack files (~2.55 GiB), excluding the 3.8 GiB LOIC dump.",
    )
    args = parser.parse_args()

    out_dir = Path(args.data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CSE-CIC-IDS2018 Stream Downloader ===")
    print(f"Timestamp: {datetime.now(UTC).isoformat()}")
    print(f"Target Directory: {out_dir}")
    print(f"Enforced Max Minutes: {args.max_minutes:.1f} minutes")

    check_disk_space(out_dir, min_free_gib=15.0)
    print("Disk Space Check: PASSED (minimum 15 GiB verified).")

    start_time = time.time()
    max_seconds = args.max_minutes * 60.0

    files_to_download = dict(EXPECTED_FILES)
    if args.core_only:
        files_to_download = {
            k: v
            for k, v in EXPECTED_FILES.items()
            if k != "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
        }
        print("Scope: Core attack classes subset (9 files, ~2.55 GiB).")
    if args.single_file:
        if args.single_file not in EXPECTED_FILES:
            print(f"[FATAL] Unknown file {args.single_file}. Valid options: {list(EXPECTED_FILES)}")
            sys.exit(1)
        files_to_download = {args.single_file: EXPECTED_FILES[args.single_file]}

    completed_count = 0
    total_files = len(files_to_download)

    for idx, (fname, size) in enumerate(files_to_download.items(), 1):
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            print(f"\n[TIME CEILING] Exiting cleanly: time limit {args.max_minutes:.1f}m reached.")
            break

        print(f"\n--- [{idx}/{total_files}] Processing {fname} ---")
        ok = download_file(fname, size, out_dir, start_time, max_seconds)
        if ok:
            completed_count += 1
        else:
            # If failed or timed out, stop to inspect
            break

    elapsed_final = (time.time() - start_time) / 60.0
    print("\n=== Download Session Summary ===")
    print(f"Completed Files: {completed_count}/{total_files}")
    print(f"Total Session Time: {elapsed_final:.2f} minutes")

    if completed_count == total_files:
        print("[SUCCESS] All requested files downloaded and verified.")
        sys.exit(0)
    else:
        print("[PARTIAL] Session paused. Re-run command to resume where it left off.")
        sys.exit(0)


if __name__ == "__main__":
    main()
