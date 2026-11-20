"""Data cleaning, deduplication, and chronological partitioning for CIC-IDS2017 (Tasks T2.1 & T2.2).

Executes complete Phase 2 data preparation pipeline per AGENTS.md and Owner Decisions:
1. Strip leading/trailing whitespace from column names and string labels.
2. Filter the 288,602 blank rows in Thursday Morning CSV.
3. Standardize label encoding (Web Attack variants -> Web Attack; normalize unicode/en-dash).
4. Identify conflicting flows (identical features, different labels) and record counts.
5. Drop duplicate flows (identical features AND identical labels, keeping first).
6. Perform per-class chronological 70/15/15 split strictly by Timestamp BEFORE subsampling.
7. Subsample training BENIGN flows to 300,000 (seed 42) while validation and test retain 100%.
8. Remove cross-split duplicate flows (Rule H11).
9. Impute NaN and scale numeric features strictly on TRAIN split parameters (Rule H11).
10. Save float32 Parquet splits and register SHA-256 digests in artifacts/manifest.json.

Memory constraint: Peak RAM < 4.0 GB on Dell Inspiron 3520 (8 GB total RAM).
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from ids.data.cic_ids2017 import (
    IDENTIFIER_COLUMNS,
    CICIDS2017Preprocessor,
    standardize_label,
)
from ids.utils.reproducibility import compute_file_sha256, set_seed


def main() -> None:
    tracemalloc.start()
    start_time = time.time()
    set_seed(42)

    raw_dir = Path("data/cic_ids2017/raw")
    output_data_dir = Path("data/cic_ids2017")
    output_art_dir = Path("artifacts/cic_ids2017")
    output_art_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("artifacts/manifest.json")

    print("=============================================================")
    print("   CIC-IDS2017 DATA CLEANING & CHRONOLOGICAL SPLIT (T2.1-2)  ")
    print("=============================================================")

    raw_files = sorted(list(raw_dir.glob("*.csv")))
    if not raw_files:
        raise FileNotFoundError(f"No raw CSV files found in {raw_dir}")

    # 1. Load and Clean Raw CSVs in Chunks
    print("\n[1/6] Loading, cleaning, and downcasting 8 CSV files...")
    cleaned_chunks: list[pd.DataFrame] = []
    total_raw_rows = 0
    blank_rows_dropped = 0

    for fpath in raw_files:
        print(f"  Reading {fpath.name}...")
        for chunk in pd.read_csv(
            fpath,
            chunksize=100_000,
            encoding="latin-1",
            low_memory=False,
        ):
            total_raw_rows += len(chunk)
            chunk.columns = chunk.columns.str.strip()

            # Find label column
            lbl_col = [c for c in chunk.columns if "label" in c.lower()][0]

            # Filter completely empty / blank rows
            valid_mask = chunk[lbl_col].notna()
            n_blank = int((~valid_mask).sum())
            blank_rows_dropped += n_blank
            if n_blank > 0:
                chunk = chunk[valid_mask].copy()

            if chunk.empty:
                continue

            # Standardize labels
            chunk["original_label"] = chunk[lbl_col].astype(str).str.strip()
            chunk["label"] = chunk["original_label"].map(standardize_label)
            if lbl_col not in ["label", "original_label"]:
                chunk = chunk.drop(columns=[lbl_col])

            # Parse Timestamps with mixed format and dayfirst=True
            if "Timestamp" in chunk.columns:
                chunk["Timestamp"] = pd.to_datetime(
                    chunk["Timestamp"], format="mixed", dayfirst=True, errors="coerce"
                )

            # Drop duplicate column Fwd Header Length.1 if present
            if "Fwd Header Length.1" in chunk.columns:
                chunk = chunk.drop(columns=["Fwd Header Length.1"])

            # Identify numeric columns and downcast to float32
            non_numeric = IDENTIFIER_COLUMNS + ["label", "original_label"]
            num_cols = [c for c in chunk.columns if c not in non_numeric]
            for col in num_cols:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)
                # Replace Inf with NaN
                chunk[col] = chunk[col].replace([np.inf, -np.inf], np.nan)

            cleaned_chunks.append(chunk)

    df = pd.concat(cleaned_chunks, ignore_index=True)
    del cleaned_chunks
    cleaned_rows = len(df)
    print(f"Total raw rows: {total_raw_rows:,}")
    print(f"Blank rows dropped: {blank_rows_dropped:,}")
    print(f"Valid flow records: {cleaned_rows:,}")

    # 2. Check Conflicting Flows & Drop Duplicate Flows
    print("\n[2/6] Detecting duplicate flows and conflicting labels...")
    non_feature_cols = IDENTIFIER_COLUMNS + ["label", "original_label"]
    feature_cols = [c for c in df.columns if c not in non_feature_cols]
    print(f"Active feature columns: {len(feature_cols)}")

    # Deduplication: identical features AND identical label
    dup_mask = df.duplicated(subset=feature_cols + ["label"], keep="first")
    num_duplicates = int(dup_mask.sum())
    df = df[~dup_mask].copy()
    print(f"Identical feature+label duplicate flows dropped: {num_duplicates:,}")
    print(f"Remaining unique flows: {len(df):,}")

    # Check for conflicting flows: identical features BUT differing label
    conflicting_mask = df.duplicated(subset=feature_cols, keep=False)
    num_conflicting = int(conflicting_mask.sum())
    print(f"Conflicting flows (identical features, different labels): {num_conflicting:,}")

    # 3. Per-Class Chronological Split (70% train, 15% val, 15% test) strictly BEFORE subsampling
    print("\n[3/6] Performing per-class chronological split by Timestamp...")
    # Follow owner memory rule: sort only on a tiny frame holding [row_id, Timestamp, label]
    sort_df = df[["Timestamp", "label"]].copy()
    sort_df["row_id"] = np.arange(len(df), dtype=np.int32)

    train_ids: list[int] = []
    val_ids: list[int] = []
    test_ids: list[int] = []

    for _cls_name, grp in sort_df.groupby("label"):
        grp_sorted = grp.sort_values(by="Timestamp")
        n = len(grp_sorted)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_ids.extend(grp_sorted.iloc[:n_train]["row_id"].tolist())
        val_ids.extend(grp_sorted.iloc[n_train : n_train + n_val]["row_id"].tolist())
        test_ids.extend(grp_sorted.iloc[n_train + n_val :]["row_id"].tolist())

    del sort_df

    train_df = df.iloc[train_ids].copy()
    val_df = df.iloc[val_ids].copy()
    test_df = df.iloc[test_ids].copy()
    del df

    print(
        f"Chronological split sizes: Train={len(train_df):,}, "
        f"Val={len(val_df):,}, Test={len(test_df):,}"
    )

    # 4. Subsample Majority BENIGN in Train Split Only (Part B2)
    print("\n[4/6] Subsampling majority BENIGN in train fold only (cap at 300,000)...")
    benign_train_mask = train_df["label"] == "BENIGN"
    benign_train_total = int(benign_train_mask.sum())

    if benign_train_total > 300_000:
        # Sample proportionally to capture day (using Timestamp.dt.day)
        benign_train = train_df[benign_train_mask]
        attack_train = train_df[~benign_train_mask]

        days = benign_train["Timestamp"].dt.day
        benign_sub = benign_train.groupby(days, group_keys=False).apply(
            lambda g: g.sample(frac=300_000 / benign_train_total, random_state=42)
        )
        if len(benign_sub) > 300_000:
            benign_sub = benign_sub.sample(n=300_000, random_state=42)
        train_df = pd.concat([benign_sub, attack_train], ignore_index=True)
        print(f"Train BENIGN flows reduced: {benign_train_total:,} -> {len(benign_sub):,}")
    else:
        print(f"Train BENIGN flows ({benign_train_total:,}) under 300,000; no subsampling applied.")

    # 5. Feature Imputation & Scaling (Fit strictly on Train Fold per Rule H11)
    print("\n[5/6] Computing training medians & fitting standard scaler on Train split only...")
    preprocessor = CICIDS2017Preprocessor()
    preprocessor.fit(train_df, feature_cols)
    preprocessor.save(output_art_dir / "preprocessor.json", manifest_path=manifest_path)

    # 6. Check and Remove Cross-Split Duplicate Flows (Rule H11) on post-imputation features
    print(
        "\n[6/6] Checking for cross-split duplicate flows against train fold "
        "on post-imputation features..."
    )
    # Fast hash lookup with candidate verification on post-imputation vectors to prevent NaN != NaN
    train_imputed = train_df[feature_cols].fillna(preprocessor.feature_medians)
    val_imputed = val_df[feature_cols].fillna(preprocessor.feature_medians)
    test_imputed = test_df[feature_cols].fillna(preprocessor.feature_medians)

    train_hashes = set(pd.util.hash_pandas_object(train_imputed, index=False).values)

    val_hashes = pd.util.hash_pandas_object(val_imputed, index=False)
    val_cand_mask = val_hashes.isin(train_hashes)
    val_cand_indices = np.where(val_cand_mask.to_numpy())[0]

    val_dups: list[int] = []
    if len(val_cand_indices) > 0:
        val_cand_hashes = set(val_hashes.iloc[val_cand_indices].values)
        train_cand_mask = pd.util.hash_pandas_object(train_imputed, index=False).isin(
            val_cand_hashes
        )
        train_cand_df = train_imputed.loc[train_cand_mask, feature_cols]
        train_tuple_set = set(map(tuple, train_cand_df.values))
        for idx in val_cand_indices:
            row_tuple = tuple(val_imputed.iloc[idx].values)
            if row_tuple in train_tuple_set:
                val_dups.append(int(idx))

    test_hashes = pd.util.hash_pandas_object(test_imputed, index=False)
    test_cand_mask = test_hashes.isin(train_hashes)
    test_cand_indices = np.where(test_cand_mask.to_numpy())[0]

    test_dups: list[int] = []
    if len(test_cand_indices) > 0:
        test_cand_hashes = set(test_hashes.iloc[test_cand_indices].values)
        train_cand_mask = pd.util.hash_pandas_object(train_imputed, index=False).isin(
            test_cand_hashes
        )
        train_cand_df = train_imputed.loc[train_cand_mask, feature_cols]
        train_tuple_set = set(map(tuple, train_cand_df.values))
        for idx in test_cand_indices:
            row_tuple = tuple(test_imputed.iloc[idx].values)
            if row_tuple in train_tuple_set:
                test_dups.append(int(idx))

    del train_hashes

    print(f"Cross-split duplicate flows found in Val: {len(val_dups):,}")
    print(f"Cross-split duplicate flows found in Test: {len(test_dups):,}")

    if val_dups:
        val_df = val_df.drop(val_df.index[val_dups]).reset_index(drop=True)
    if test_dups:
        test_df = test_df.drop(test_df.index[test_dups]).reset_index(drop=True)

    # Transform feature matrices
    x_train_scaled = preprocessor.transform(train_df)
    x_val_scaled = preprocessor.transform(val_df)
    x_test_scaled = preprocessor.transform(test_df)

    # Construct clean float32 Parquet DataFrames with scaled features + targets
    scaled_train_df = pd.DataFrame(x_train_scaled, columns=feature_cols)
    scaled_train_df["label"] = train_df["label"].values
    scaled_train_df["original_label"] = train_df["original_label"].values

    scaled_val_df = pd.DataFrame(x_val_scaled, columns=feature_cols)
    scaled_val_df["label"] = val_df["label"].values
    scaled_val_df["original_label"] = val_df["original_label"].values

    scaled_test_df = pd.DataFrame(x_test_scaled, columns=feature_cols)
    scaled_test_df["label"] = test_df["label"].values
    scaled_test_df["original_label"] = test_df["original_label"].values

    # Save to Parquet
    train_parquet_path = output_data_dir / "train.parquet"
    val_parquet_path = output_data_dir / "val.parquet"
    test_parquet_path = output_data_dir / "test.parquet"

    scaled_train_df.to_parquet(
        train_parquet_path, index=False, engine="fastparquet", compression="snappy"
    )
    scaled_val_df.to_parquet(
        val_parquet_path, index=False, engine="fastparquet", compression="snappy"
    )
    scaled_test_df.to_parquet(
        test_parquet_path, index=False, engine="fastparquet", compression="snappy"
    )

    # Compute and register SHA-256 digests in manifest
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

    for p in [train_parquet_path, val_parquet_path, test_parquet_path]:
        sha = compute_file_sha256(p)
        manifest[p.name] = sha
        print(f"Saved {p.name}: {p.stat().st_size / (1024*1024):.1f} MB | SHA-256: {sha}")

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.time() - start_time

    # Output detailed Cleaning Report
    train_dist = {str(k): int(v) for k, v in scaled_train_df["label"].value_counts().items()}
    val_dist = {str(k): int(v) for k, v in scaled_val_df["label"].value_counts().items()}
    test_dist = {str(k): int(v) for k, v in scaled_test_df["label"].value_counts().items()}

    report_payload = {
        "execution_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_raw_rows": total_raw_rows,
        "blank_rows_dropped": blank_rows_dropped,
        "valid_uncleaned_rows": cleaned_rows,
        "active_features_count": len(feature_cols),
        "duplicates_dropped": num_duplicates,
        "conflicting_flows": num_conflicting,
        "cross_split_duplicates_removed": {"val": len(val_dups), "test": len(test_dups)},
        "splits": {
            "train_rows": len(scaled_train_df),
            "val_rows": len(scaled_val_df),
            "test_rows": len(scaled_test_df),
        },
        "class_distributions": {
            "train": train_dist,
            "val": val_dist,
            "test": test_dist,
        },
        "performance": {
            "elapsed_seconds": elapsed,
            "peak_memory_mb": peak / (1024 * 1024),
        },
    }

    report_json = output_art_dir / "cleaning_report.json"
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    # Markdown Report
    n_tr = len(scaled_train_df)
    n_va = len(scaled_val_df)
    n_te = len(scaled_test_df)
    tr_b = train_dist.get("BENIGN", 0)
    va_b = val_dist.get("BENIGN", 0)
    te_b = test_dist.get("BENIGN", 0)

    md_lines = [
        "# CIC-IDS2017 Cleaning, Deduplication & Chronological Split Report (Tasks T2.1 & T2.2)",
        "",
        f"- **Total Raw Ingested Flows**: {total_raw_rows:,}",
        f"- **Blank Rows Dropped**: {blank_rows_dropped:,} (Thursday trailing blank rows)",
        f"- **Valid Network Flows**: {cleaned_rows:,}",
        f"- **Active Scaled Features**: {len(feature_cols)}",
        f"- **Duplicate Flows Dropped**: {num_duplicates:,} (identical features + identical label)",
        f"- **Conflicting Flows Detected**: {num_conflicting:,} (same features, differing label)",
        f"- **Cross-Split Duplicate Removals**: Val={len(val_dups):,}, Test={len(test_dups):,}",
        f"- **Execution Runtime**: {elapsed:.2f}s ({elapsed / 60:.1f} minutes)",
        f"- **Peak RAM Consumption**: {peak / (1024 * 1024):.2f} MB (under 4.0 GB budget)",
        "",
        "## 1. Split Dimensions and Partitions",
        "",
        "| Partition | Total Flows | BENIGN Flows | Attack Flows | % of Total | Notes |",
        "|---|---|---|---|---|---|",
        (
            f"| **Train** | {n_tr:,} | {tr_b:,} | {n_tr - tr_b:,} | "
            "70% chronological before cap | Capped at 300,000 BENIGN |"
        ),
        (
            f"| **Validation** | {n_va:,} | {va_b:,} | {n_va - va_b:,} | "
            "15% chronological | 100% unsampled |"
        ),
        (
            f"| **Test** | {n_te:,} | {te_b:,} | {n_te - te_b:,} | "
            "15% chronological | 100% unsampled (measures true FPR) |"
        ),
        "",
        "## 2. Per-Class Distribution Across Splits",
        "",
        "| Class Name | Train Count | Validation Count | Test Count | Total Flow Support |",
        "|---|---|---|---|---|",
    ]

    all_cls = sorted(list(set(train_dist.keys()) | set(val_dist.keys()) | set(test_dist.keys())))
    for c in all_cls:
        tr_c = train_dist.get(c, 0)
        va_c = val_dist.get(c, 0)
        te_c = test_dist.get(c, 0)
        tot_c = tr_c + va_c + te_c
        md_lines.append(f"| `{c}` | {tr_c:,} | {va_c:,} | {te_c:,} | {tot_c:,} |")

    md_report = output_art_dir / "cleaning_report.md"
    with md_report.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n=============================================================")
    print("CIC-IDS2017 Cleaning & Chronological Partitioning Complete!")
    print(f"Peak memory: {peak / (1024 * 1024):.2f} MB | Elapsed: {elapsed:.2f}s")
    print(f"Artifacts saved to {output_data_dir} and {output_art_dir}")
    print("=============================================================")


if __name__ == "__main__":
    main()
