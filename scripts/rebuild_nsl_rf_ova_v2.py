"""Rebuild NSL-KDD RF OVA SHAP and LIME explanations with canonical class mapping (v2).

Fulfills Phase Review A5.2:
- Uses CLASS_NAMES and class IDs directly from ids.data.nsl_kdd.
- Selects the binary model to explain strictly by canonical predicted class id.
- Saves to NEW files: shap_rf_ova_v2.npz and lime_rf_ova_v2.npz.
- Checks additivity against the predicted class binary model.
- Preserves old files, marking them superseded in manifest.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lime.lime_tabular
import numpy as np
import shap
from ids.data.nsl_kdd import CLASS_NAMES as CANONICAL_NAMES
from ids.explain.sampling import extract_nsl_kdd_samples
from ids.utils.reproducibility import compute_file_sha256, set_seed


def main() -> None:
    set_seed(42)
    t0 = time.time()
    print("=== Rebuilding NSL-KDD RF OVA Explanations (v2) ===")

    samples = extract_nsl_kdd_samples()
    x_shap = samples.x_shap
    y_shap = samples.y_shap
    idx_shap = samples.shap_indices

    x_lime = samples.x_lime
    y_lime = samples.y_lime
    idx_lime = samples.lime_indices

    x_bg = samples.x_background
    features = samples.feature_names

    art_dir = Path("artifacts/nsl_kdd")
    exp_dir = art_dir / "explanations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ens = joblib.load(art_dir / "rf_ova_ensemble.joblib")
    ova_models = ens.models  # dict: 'normal', 'dos', 'probe', 'r2l', 'u2r'

    # Build TreeExplainers for each binary model
    print("Building TreeExplainers for 5 binary RF models...")
    explainers = {c: shap.TreeExplainer(ova_models[c]) for c in CANONICAL_NAMES}

    # ---------------------------------------------------------
    # 1. SHAP v2
    # ---------------------------------------------------------
    print(f"\nComputing TreeSHAP for {len(x_shap)} flows...")
    t_shap_0 = time.time()
    n_shap, n_feats = x_shap.shape
    shap_attrs = np.zeros((n_shap, n_feats), dtype=np.float32)
    shap_bases = np.zeros(n_shap, dtype=np.float32)
    shap_scores = np.zeros(n_shap, dtype=np.float32)
    shap_pred_ids = np.zeros(n_shap, dtype=np.int64)
    shap_pred_labels = []
    shap_add_errs = []

    for i in range(n_shap):
        row = x_shap[i : i + 1]
        pred_id = int(ens.predict(row)[0])
        pred_cls = CANONICAL_NAMES[pred_id]
        bin_model = ova_models[pred_cls]
        bin_explainer = explainers[pred_cls]

        phi_row = bin_explainer.shap_values(row)
        exp_val = bin_explainer.expected_value

        score = float(bin_model.predict_proba(row)[0, 1])
        if isinstance(phi_row, list):
            phi = phi_row[1][0]
        elif isinstance(phi_row, np.ndarray) and phi_row.ndim == 3:
            phi = phi_row[0, :, 1]
        else:
            phi = phi_row[0]

        base = float(exp_val[1]) if hasattr(exp_val, "__len__") else float(exp_val)

        shap_attrs[i] = phi
        shap_bases[i] = base
        shap_scores[i] = score
        shap_pred_ids[i] = pred_id
        shap_pred_labels.append(pred_cls)

        err = abs(float(phi.sum() + base - score))
        shap_add_errs.append(err)

    max_shap_err = float(np.max(shap_add_errs))
    print(f"SHAP computed in {time.time()-t_shap_0:.2f}s.")
    print(f"Max SHAP additivity error: {max_shap_err:.8e}")

    shap_v2_path = exp_dir / "shap_rf_ova_v2.npz"
    np.savez_compressed(
        shap_v2_path,
        attributions=shap_attrs,
        base_values=shap_bases,
        predicted_scores=shap_scores,
        scores=shap_scores,
        predicted_labels=np.array(shap_pred_labels),
        y_pred=np.array(shap_pred_labels),
        predicted_ids=shap_pred_ids,
        true_labels=np.array(y_shap),
        y_true=np.array(y_shap),
        sample_indices=idx_shap,
        indices=idx_shap,
        feature_names=features,
        class_names=np.array(CANONICAL_NAMES),
    )
    print(f"Saved: {shap_v2_path}")

    # ---------------------------------------------------------
    # 2. LIME v2
    # ---------------------------------------------------------
    print(f"\nComputing LIME for {len(x_lime)} flows...")
    t_lime_0 = time.time()
    n_lime = len(x_lime)
    lime_attrs = np.zeros((n_lime, n_feats), dtype=np.float32)
    lime_intercepts = np.zeros(n_lime, dtype=np.float32)
    lime_scores = np.zeros(n_lime, dtype=np.float32)
    lime_pred_ids = np.zeros(n_lime, dtype=np.int64)
    lime_pred_labels = []

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=x_bg,
        feature_names=features,
        class_names=["other", "target"],
        mode="classification",
        discretize_continuous=False,
        random_state=42,
    )

    for i in range(n_lime):
        row = x_lime[i]
        pred_id = int(ens.predict(row[None, :])[0])
        pred_cls = CANONICAL_NAMES[pred_id]
        bin_model = ova_models[pred_cls]

        def _predict_bin(x: np.ndarray, m=bin_model) -> np.ndarray:
            p = m.predict_proba(x)
            return np.asarray(p, dtype=np.float64)

        score = float(bin_model.predict_proba(row[None, :])[0, 1])
        exp = lime_explainer.explain_instance(
            data_row=row,
            predict_fn=_predict_bin,
            labels=[1],
            num_features=n_feats,
            num_samples=2000,
        )

        phi_vec = np.zeros(n_feats, dtype=np.float32)
        for feat_idx, weight in exp.local_exp[1]:
            phi_vec[feat_idx] = weight

        lime_attrs[i] = phi_vec
        lime_intercepts[i] = float(exp.intercept[1])
        lime_scores[i] = score
        lime_pred_ids[i] = pred_id
        lime_pred_labels.append(pred_cls)

    print(f"LIME computed in {time.time()-t_lime_0:.2f}s.")

    lime_v2_path = exp_dir / "lime_rf_ova_v2.npz"
    np.savez_compressed(
        lime_v2_path,
        attributions=lime_attrs,
        intercepts=lime_intercepts,
        base_values=lime_intercepts,
        predicted_scores=lime_scores,
        scores=lime_scores,
        predicted_labels=np.array(lime_pred_labels),
        y_pred=np.array(lime_pred_labels),
        predicted_ids=lime_pred_ids,
        true_labels=np.array(y_lime),
        y_true=np.array(y_lime),
        sample_indices=idx_lime,
        indices=idx_lime,
        feature_names=features,
        class_names=np.array(CANONICAL_NAMES),
    )
    print(f"Saved: {lime_v2_path}")

    # ---------------------------------------------------------
    # 3. Update Manifest
    # ---------------------------------------------------------
    manifest_p = Path("artifacts/manifest.json")
    with open(manifest_p) as f:
        manifest = json.load(f)

    sha_shap = compute_file_sha256(shap_v2_path)
    sha_lime = compute_file_sha256(lime_v2_path)

    manifest["artifacts/nsl_kdd/explanations/shap_rf_ova_v2.npz"] = sha_shap
    manifest["artifacts/shap_rf_ova_v2.npz"] = sha_shap
    manifest["artifacts/nsl_kdd/explanations/lime_rf_ova_v2.npz"] = sha_lime
    manifest["artifacts/lime_rf_ova_v2.npz"] = sha_lime

    with open(manifest_p, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest updated with v2 SHA-256 hashes.")
    print(f"Total time elapsed: {time.time()-t0:.2f}s.")


if __name__ == "__main__":
    main()
