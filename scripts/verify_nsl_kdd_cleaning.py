"""Run end-to-end NSL-KDD cleaning, preprocessing, and audit verification.

Saves the audit report to artifacts/nsl_kdd_cleaning_report.json and prints real numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

from ids.data.nsl_kdd import load_and_preprocess_nsl_kdd


def main() -> None:
    train_path = Path("data/nsl_kdd/KDDTrain+.txt")
    test_path = Path("data/nsl_kdd/KDDTest+.txt")
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("=== T1.1 NSL-KDD Loader and Cleaning Audit ===")
    print(f"Loading from: {train_path} and {test_path}")

    dataset = load_and_preprocess_nsl_kdd(
        train_path=train_path,
        test_path=test_path,
        scaler_type="standard",
        remove_cross_split_duplicates=True,
        save_preprocessor_path=artifacts_dir / "nsl_kdd_preprocessor.joblib",
        manifest_path=artifacts_dir / "manifest.json",
    )

    report = dataset.cleaning_report
    report_dict = report.to_dict()

    report_file = artifacts_dir / "nsl_kdd_cleaning_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    print("\n--- Cleaning Report Summary ---")
    print(f"Raw Train Rows:           {report.raw_train_rows}")
    print(f"Raw Test Rows:            {report.raw_test_rows}")
    print(f"Train File SHA-256:       {report.train_file_sha256}")
    print(f"Test File SHA-256:        {report.test_file_sha256}")
    print(f"Train Internal Duplicates:{report.internal_duplicates_train}")
    print(f"Test Internal Duplicates: {report.internal_duplicates_test}")
    print(f"Cross-split Duplicates:   {report.cross_split_duplicates_removed}")
    print(f"Final Train Rows:         {report.final_train_rows}")
    print(f"Final Test Rows:          {report.final_test_rows}")
    print(f"Dropped Columns:          {report.dropped_columns}")
    print(f"Processed Features Count: {len(dataset.feature_names)}")
    print(f"Train Class Distribution: {report.train_class_distribution}")
    print(f"Test Class Distribution:  {report.test_class_distribution}")
    print(f"Audit report saved:       {report_file}")
    print("\n=== T1.1 NSL-KDD Loader Audit SUCCESS ===")


if __name__ == "__main__":
    main()
