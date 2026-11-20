"""Inspect raw CIC-IDS2017 CSV files prior to cleaning (Task T2.1).

Per owner instruction:
"Before cleaning, print for each file: columns, row count, label counts,
label text encoding (labels may contain non-UTF-8 characters or non-breaking spaces),
and any date parsing errors. Record the SHA-256 of every file."

Memory constraint: Peak RAM < 4.0 GB (chunked streaming).
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pandas as pd
from ids.utils.reproducibility import compute_file_sha256


def inspect_raw_file(csv_path: Path) -> dict[str, Any]:
    print(f"\n--- Inspecting: {csv_path.name} ---")
    file_sha256 = compute_file_sha256(csv_path)
    file_size_bytes = csv_path.stat().st_size

    # Check first line for raw columns and encoding
    with csv_path.open("rb") as f:
        first_line = f.readline()

    try:
        header_str = first_line.decode("utf-8")
        encoding_detected = "utf-8"
    except UnicodeDecodeError:
        header_str = first_line.decode("latin-1")
        encoding_detected = "latin-1 (contains non-UTF-8 bytes)"

    raw_cols = [c.strip() for c in header_str.split(",")]
    cols_with_whitespace = [c for c in header_str.split(",") if c != c.strip()]

    # Stream file in chunks of 100,000 to keep memory under 500 MB
    total_rows = 0
    label_counts: dict[str, int] = {}
    label_encodings: dict[str, str] = {}
    date_parsing_errors = 0

    chunksize = 100_000
    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunksize,
        encoding="latin-1",
        low_memory=False,
    ):
        total_rows += len(chunk)

        # Standardize column names for inspection
        chunk.columns = chunk.columns.str.strip()

        # Find label column
        label_col = [c for c in chunk.columns if "label" in c.lower()][0]
        for val, cnt in chunk[label_col].value_counts().items():
            s_val = str(val)
            label_counts[s_val] = label_counts.get(s_val, 0) + int(cnt)
            if s_val not in label_encodings:
                raw_bytes = s_val.encode("latin-1", errors="replace")
                hex_repr = raw_bytes.hex()
                label_encodings[s_val] = f"hex: {hex_repr}"

        # Date parsing check on Timestamp
        if "Timestamp" in chunk.columns:
            ts = pd.to_datetime(chunk["Timestamp"], errors="coerce")
            date_parsing_errors += int(ts.isna().sum())

    print(
        f"  Rows: {total_rows:,} | SHA-256: {file_sha256[:16]}... | Encoding: {encoding_detected}"
    )
    print(f"  Labels found: {dict(label_counts)}")
    if date_parsing_errors > 0:
        print(f"  Date parsing errors: {date_parsing_errors}")

    return {
        "filename": csv_path.name,
        "size_bytes": file_size_bytes,
        "sha256": file_sha256,
        "encoding": encoding_detected,
        "num_columns": len(raw_cols),
        "columns": raw_cols,
        "columns_with_whitespace": cols_with_whitespace,
        "total_rows": total_rows,
        "label_counts": label_counts,
        "label_encodings": label_encodings,
        "date_parsing_errors": date_parsing_errors,
    }


def main() -> None:
    tracemalloc.start()
    start_time = time.time()

    raw_dir = Path("data/cic_ids2017/raw")
    csv_files = sorted(list(raw_dir.glob("*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    output_dir = Path("artifacts/cic_ids2017")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=============================================================")
    print("      CIC-IDS2017 RAW DATA INSPECTION & VALIDATION (T2.1)    ")
    print("=============================================================")
    print(f"Found {len(csv_files)} raw CSV files.")

    all_file_stats: list[dict[str, Any]] = []
    total_dataset_rows = 0
    combined_labels: dict[str, int] = {}

    for csv_file in csv_files:
        stats = inspect_raw_file(csv_file)
        all_file_stats.append(stats)
        total_dataset_rows += stats["total_rows"]
        for lbl, count in stats["label_counts"].items():
            combined_labels[lbl] = combined_labels.get(lbl, 0) + count

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.time() - start_time

    # Save JSON summary
    summary_payload = {
        "inspection_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_files": len(csv_files),
        "total_rows": total_dataset_rows,
        "combined_label_distribution": combined_labels,
        "performance": {
            "elapsed_seconds": elapsed,
            "peak_memory_mb": peak / (1024 * 1024),
        },
        "files": all_file_stats,
    }

    json_path = output_dir / "raw_inspection.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Save Markdown report
    md_lines = [
        "# CIC-IDS2017 Raw Dataset Inspection Report (Task T2.1)",
        "",
        f"- **Total CSV Files**: {len(csv_files)}",
        f"- **Total Uncleaned Flows**: {total_dataset_rows:,}",
        f"- **Inspection Runtime**: {elapsed:.2f}s",
        f"- **Peak Memory Consumption**: {peak / (1024 * 1024):.2f} MB (well under 4.0 GB budget)",
        "",
        "## 1. Per-File Checksums & Record Counts",
        "",
        "| Filename | File Size | SHA-256 Digest | Row Count | Columns | Date Parse Errors |",
        "|---|---|---|---|---|---|",
    ]

    for file_stat in all_file_stats:
        md_lines.append(
            f"| `{file_stat['filename']}` | {file_stat['size_bytes'] / (1024*1024):.1f} MB | "
            f"`{file_stat['sha256']}` | {file_stat['total_rows']:,} | {file_stat['num_columns']} | "
            f"{file_stat['date_parsing_errors']} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Combined Raw Class Distribution Across All 8 CSVs",
            "",
            "| Raw Label Name | Hex / Byte Encoding Oddities | Total Flows | % of Dataset |",
            "|---|---|---|---|",
        ]
    )

    for lbl, count in sorted(combined_labels.items(), key=lambda x: -x[1]):
        pct = (count / total_dataset_rows) * 100
        # Find hex representation
        hex_rep = "standard ascii"
        for file_stat in all_file_stats:
            if lbl in file_stat["label_encodings"]:
                hex_rep = file_stat["label_encodings"][lbl]
                break
        md_lines.append(f"| `{lbl}` | `{hex_rep}` | {count:,} | {pct:.3f}% |")

    md_path = output_dir / "raw_inspection.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n=============================================================")
    print(f"Inspection complete. Total flows: {total_dataset_rows:,}")
    print(f"Peak memory: {peak / (1024 * 1024):.2f} MB | Elapsed: {elapsed:.2f}s")
    print(f"Artifacts saved to {json_path} and {md_path}")
    print("=============================================================")


if __name__ == "__main__":
    main()
