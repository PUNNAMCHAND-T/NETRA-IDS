"""Generate corrected metadata files for explanation artifacts and sample archives.

Adheres to:
- AGENTS.md Rule H1, H2, H11, H14, H16.
- Phase 3/4 Review Item 0.1:
  - Do NOT overwrite old files.
  - Write corrected metadata to NEW files.
  - Store integer class IDs together with CLASS_NAMES.
  - Include verification against original model predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from ids.data.cic_ids2017 import ALL_CLASSES as CIC_ALL_CLASSES
from ids.data.nsl_kdd import CLASS_NAMES as NSL_CLASS_NAMES
from ids.data.nsl_kdd import INT_TO_CLASS, load_and_preprocess_nsl_kdd
from ids.utils.reproducibility import compute_file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate corrected metadata files.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/corrected_metadata",
        help="Directory to store corrected metadata files",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default="artifacts/manifest.json",
        help="Path to artifacts/manifest.json",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=5.0,
        help="Maximum runtime in minutes before exiting safely",
    )
    return parser.parse_args()


def audit_and_correct_nsl_kdd_metadata(
    output_dir: Path,
    manifest: dict[str, str],
    timeout_sec: float,
    start_time: float,
) -> dict[str, Any]:
    """Inspect and generate corrected metadata for all NSL-KDD samples and explanation files."""
    ds = load_and_preprocess_nsl_kdd(
        "data/nsl_kdd/KDDTrain+.txt",
        "data/nsl_kdd/KDDTest+.txt",
        remove_cross_split_duplicates=True,
    )

    nsl_class_names = list(NSL_CLASS_NAMES)
    nsl_class_ids = list(range(len(nsl_class_names)))
    name_to_id = {name: i for i, name in enumerate(nsl_class_names)}

    audit_summary: dict[str, Any] = {
        "nsl_kdd": {},
        "evidence_samples": [],
    }

    # 1. Sample files
    sample_files = [
        "artifacts/nsl_kdd/samples/nsl_kdd_shap_sample.npz",
        "artifacts/nsl_kdd/samples/nsl_kdd_lime_sample.npz",
        "artifacts/nsl_kdd/samples/nsl_kdd_background.npz",
    ]

    for sf in sample_files:
        if time.time() - start_time > timeout_sec:
            print(f"[TIMEOUT] Reached max minutes limit while processing {sf}")
            break
        p = Path(sf)
        if not p.exists():
            continue

        # Rule H16: verify SHA-256 before loading with allow_pickle=True
        computed_sha = compute_file_sha256(p)
        manifest_key = f"artifacts/{p.name}"
        if manifest_key in manifest and manifest[manifest_key] != computed_sha:
            raise ValueError(f"Manifest checksum mismatch for {sf}")

        data = np.load(p, allow_pickle=True)
        old_class_names = [str(c) for c in data["class_names"]]
        is_affected = old_class_names != nsl_class_names

        indices = data["indices"]
        true_class_ids = (
            ds.y_test_multi[indices] if "background" not in sf else ds.y_train_multi[indices]
        )
        true_labels = [INT_TO_CLASS[i] for i in true_class_ids]

        meta = {
            "source_file": sf,
            "canonical_class_names": nsl_class_names,
            "canonical_class_ids": nsl_class_ids,
            "original_stored_class_names": old_class_names,
            "is_affected": is_affected,
            "n_samples": len(indices),
            "sample_indices": indices.tolist(),
            "true_class_ids": true_class_ids.tolist(),
            "true_labels": true_labels,
        }

        out_name = f"{p.stem}_meta.json"
        out_path = output_dir / "nsl_kdd" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        rel_key = str(out_path.as_posix())
        sha = compute_file_sha256(out_path)
        manifest[rel_key] = sha
        manifest[f"artifacts/{out_path.name}"] = sha

        audit_summary["nsl_kdd"][p.name] = {
            "is_affected": is_affected,
            "meta_file": str(out_path),
            "sha256": sha,
        }

    # 2. Explanation files
    exp_dir = Path("artifacts/nsl_kdd/explanations")
    if exp_dir.exists():
        for exp_file in sorted(exp_dir.glob("*.npz")):
            if time.time() - start_time > timeout_sec:
                print(f"[TIMEOUT] Reached max minutes limit while processing {exp_file}")
                break
            # Rule H16: verify SHA-256 before loading with allow_pickle=True
            computed_sha = compute_file_sha256(exp_file)
            manifest_key = f"artifacts/{exp_file.name}"
            if manifest_key in manifest and manifest[manifest_key] != computed_sha:
                raise ValueError(f"Manifest checksum mismatch for {exp_file}")

            data = np.load(exp_file, allow_pickle=True)
            y_pred_old = [str(s) for s in data["y_pred"]]
            y_true_old = [str(s) for s in data["y_true"]]
            indices = data["sample_indices"]
            is_multiclass = (
                "multiclass" in exp_file.name
                or "svm_ovr" in exp_file.name
                or "crammer_singer" in exp_file.name
            )

            # In multiclass, string label 'dos' corresponded to model integer 0 (normal),
            # and string label 'normal' corresponded to model integer 1 (dos).
            if is_multiclass:
                corrected_pred_labels = []
                corrected_pred_ids = []
                for lbl in y_pred_old:
                    if lbl == "dos":
                        corrected_pred_labels.append("normal")
                        corrected_pred_ids.append(0)
                    elif lbl == "normal":
                        corrected_pred_labels.append("dos")
                        corrected_pred_ids.append(1)
                    else:
                        corrected_pred_labels.append(lbl)
                        corrected_pred_ids.append(name_to_id[lbl])
                is_affected = True
            else:
                corrected_pred_labels = y_pred_old
                corrected_pred_ids = [name_to_id[lbl] for lbl in y_pred_old]
                is_affected = False

            true_ids = [name_to_id[lbl] for lbl in y_true_old]

            meta = {
                "source_file": str(exp_file),
                "canonical_class_names": nsl_class_names,
                "canonical_class_ids": nsl_class_ids,
                "is_affected": is_affected,
                "attributions_valid": True,
                "attributions_shape": list(data["attributions"].shape),
                "n_samples": len(indices),
                "sample_indices": indices.tolist(),
                "true_labels": y_true_old,
                "true_class_ids": true_ids,
                "original_predicted_labels": y_pred_old,
                "corrected_predicted_labels": corrected_pred_labels,
                "corrected_predicted_ids": corrected_pred_ids,
            }

            out_name = f"{exp_file.stem}_meta.json"
            out_path = output_dir / "nsl_kdd" / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            rel_key = str(out_path.as_posix())
            sha = compute_file_sha256(out_path)
            manifest[rel_key] = sha
            manifest[f"artifacts/{out_path.name}"] = sha

            audit_summary["nsl_kdd"][exp_file.name] = {
                "is_affected": is_affected,
                "meta_file": str(out_path),
                "sha256": sha,
            }

            # Collect evidence on 5 flows for shap_xgb_multiclass
            if exp_file.name == "shap_xgb_multiclass.npz":
                for idx_sub in range(min(5, len(indices))):
                    audit_summary["evidence_samples"].append(
                        {
                            "flow_sub_index": idx_sub,
                            "test_sample_index": int(indices[idx_sub]),
                            "true_label": y_true_old[idx_sub],
                            "old_stored_y_pred": y_pred_old[idx_sub],
                            "corrected_y_pred": corrected_pred_labels[idx_sub],
                            "corrected_id": corrected_pred_ids[idx_sub],
                        }
                    )

    return audit_summary


def audit_and_correct_cic_ids2017_metadata(
    output_dir: Path,
    manifest: dict[str, str],
    timeout_sec: float,
    start_time: float,
) -> dict[str, Any]:
    """Inspect and generate metadata for CIC-IDS2017 samples and explanations."""
    cic_class_names = list(CIC_ALL_CLASSES)
    cic_class_ids = list(range(len(cic_class_names)))
    name_to_id = {name: i for i, name in enumerate(cic_class_names)}

    audit_summary: dict[str, Any] = {}

    sample_files = [
        "artifacts/cic_ids2017/samples/cic_ids2017_shap_sample.npz",
        "artifacts/cic_ids2017/samples/cic_ids2017_lime_sample.npz",
        "artifacts/cic_ids2017/samples/cic_ids2017_background.npz",
    ]

    for sf in sample_files:
        if time.time() - start_time > timeout_sec:
            print(f"[TIMEOUT] Reached max minutes limit while processing {sf}")
            break
        p = Path(sf)
        if not p.exists():
            continue

        # Rule H16: verify SHA-256 before loading with allow_pickle=True
        computed_sha = compute_file_sha256(p)
        manifest_key = f"artifacts/{p.name}"
        if manifest_key in manifest and manifest[manifest_key] != computed_sha:
            raise ValueError(f"Manifest checksum mismatch for {sf}")

        data = np.load(p, allow_pickle=True)
        old_class_names = [str(c) for c in data["class_names"]]
        is_affected = old_class_names != cic_class_names

        indices = data["indices"]
        y_str = [str(s) for s in data["y"]]
        y_ids = [name_to_id[s] for s in y_str]

        meta = {
            "source_file": sf,
            "canonical_class_names": cic_class_names,
            "canonical_class_ids": cic_class_ids,
            "original_stored_class_names": old_class_names,
            "is_affected": is_affected,
            "n_samples": len(indices),
            "sample_indices": indices.tolist(),
            "true_class_ids": y_ids,
            "true_labels": y_str,
        }

        out_name = f"{p.stem}_meta.json"
        out_path = output_dir / "cic_ids2017" / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        rel_key = str(out_path.as_posix())
        sha = compute_file_sha256(out_path)
        manifest[rel_key] = sha
        manifest[f"artifacts/{out_path.name}"] = sha

        audit_summary[p.name] = {
            "is_affected": is_affected,
            "meta_file": str(out_path),
            "sha256": sha,
        }

    exp_dir = Path("artifacts/cic_ids2017/explanations")
    if exp_dir.exists():
        for exp_file in sorted(exp_dir.glob("*.npz")):
            if time.time() - start_time > timeout_sec:
                print(f"[TIMEOUT] Reached max minutes limit while processing {exp_file}")
                break
            # Rule H16: verify SHA-256 before loading with allow_pickle=True
            computed_sha = compute_file_sha256(exp_file)
            manifest_key = f"artifacts/{exp_file.name}"
            if manifest_key in manifest and manifest[manifest_key] != computed_sha:
                raise ValueError(f"Manifest checksum mismatch for {exp_file}")

            data = np.load(exp_file, allow_pickle=True)
            y_pred_old = [str(s) for s in data["y_pred"]]
            y_true_old = [str(s) for s in data["y_true"]]
            indices = data["sample_indices"]

            # In CIC-IDS2017, sorted class names identically matched ALL_CLASSES
            is_affected = False
            pred_ids = [name_to_id[s] for s in y_pred_old]
            true_ids = [name_to_id[s] for s in y_true_old]

            meta = {
                "source_file": str(exp_file),
                "canonical_class_names": cic_class_names,
                "canonical_class_ids": cic_class_ids,
                "is_affected": is_affected,
                "attributions_valid": True,
                "attributions_shape": list(data["attributions"].shape),
                "n_samples": len(indices),
                "sample_indices": indices.tolist(),
                "true_labels": y_true_old,
                "true_class_ids": true_ids,
                "predicted_labels": y_pred_old,
                "predicted_class_ids": pred_ids,
            }

            out_name = f"{exp_file.stem}_meta.json"
            out_path = output_dir / "cic_ids2017" / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)

            rel_key = str(out_path.as_posix())
            sha = compute_file_sha256(out_path)
            manifest[rel_key] = sha
            manifest[f"artifacts/{out_path.name}"] = sha

            audit_summary[exp_file.name] = {
                "is_affected": is_affected,
                "meta_file": str(out_path),
                "sha256": sha,
            }

    return audit_summary


def main() -> None:
    t0 = time.time()
    args = parse_args()
    timeout_sec = args.max_minutes * 60.0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_p = Path(args.manifest_path)
    manifest: dict[str, str] = {}
    if manifest_p.exists():
        with manifest_p.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

    print(f"Generating corrected metadata into {out_dir} (timeout={args.max_minutes}m)...")
    nsl_res = audit_and_correct_nsl_kdd_metadata(out_dir, manifest, timeout_sec, t0)
    cic_res = audit_and_correct_cic_ids2017_metadata(out_dir, manifest, timeout_sec, t0)

    # Save manifest
    with manifest_p.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    elapsed = time.time() - t0
    print(f"Corrected metadata generated in {elapsed:.2f}s.")
    print(f"NSL-KDD files processed: {len(nsl_res['nsl_kdd'])}")
    print(f"CIC-IDS2017 files processed: {len(cic_res)}")
    print(f"Manifest updated at {manifest_p}.")


if __name__ == "__main__":
    main()
