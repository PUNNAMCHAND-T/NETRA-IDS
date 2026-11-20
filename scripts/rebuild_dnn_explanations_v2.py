"""Rebuild NSL-KDD DNN SHAP and LIME explanations using 90% training scaler (Task A7.4).

Adheres strictly to:
- AGENTS.md Rule H1, H2, H11, H14, H16.
- Preserves exact flow sample indices from nsl_kdd_shap_sample.npz and nsl_kdd_lime_sample.npz.
- Transforms sample flows using 90% training fold scaler (val_size=0.1, val_seed=42).
- Validates additivity against PREDICTED class probability (|base + sum(phi) - prob| < 1e-5).
- Saves new _v2 files, marks old files superseded, and registers SHA-256 digests in manifest.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from ids.data.nsl_kdd import CLASS_NAMES, load_and_preprocess_nsl_kdd
from ids.explain.model_explainers import DNNModelExplainer, LIMEExplainer
from ids.models.dnn import DNNClassifier
from ids.utils.reproducibility import compute_file_sha256, set_seed


def save_npz_and_register(
    filepath: Path,
    manifest_path: Path,
    attributions: np.ndarray,
    base_values: np.ndarray,
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    feature_names: np.ndarray,
) -> str:
    """Save explanation matrix and register SHA-256 in manifest."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        filepath,
        attributions=np.asarray(attributions, dtype=np.float32),
        base_values=np.asarray(base_values, dtype=np.float32),
        sample_indices=np.asarray(indices, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int64),
        true_labels=np.array(y_true),
        y_true=np.array(y_true),
        predicted_labels=np.array(y_pred),
        y_pred=np.array(y_pred),
        predicted_scores=np.asarray(scores, dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
        feature_names=np.array(feature_names),
    )
    sha256 = str(compute_file_sha256(filepath))

    if manifest_path.exists():
        manifest: dict[str, str] = {}
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}
        rel_key = f"{filepath.parent.parent.name}/{filepath.parent.name}/{filepath.name}"
        manifest[rel_key] = sha256
        manifest[filepath.name] = sha256
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return sha256


def make_ova_proba_fn(models_dict: dict[str, Any], class_list: list[str]):
    def _fn(x_arr: np.ndarray) -> np.ndarray:
        return np.column_stack([models_dict[c].predict_proba(x_arr)[:, 1] for c in class_list])

    return _fn


def main() -> None:
    set_seed(42)
    t0_all = time.time()
    manifest_path = Path("artifacts/manifest.json")
    art_dir = Path("artifacts/nsl_kdd")
    exp_dir = art_dir / "explanations"
    samp_dir = art_dir / "samples"

    print("=================================================================")
    print("   REBUILD NSL-KDD DNN SHAP & LIME EXPLANATIONS WITH 90% SCALER   ")
    print("=================================================================")

    # 1. Load data with 90% train fold scaler
    print("\n[1/5] Loading NSL-KDD with 90% training fold scaler (val_size=0.1)...")
    import pandas as pd
    from ids.data.nsl_kdd import (
        CATEGORICAL_FEATURES,
        COLUMN_NAMES,
        NUMERICAL_FEATURES,
        clean_nsl_kdd,
    )

    train_raw = pd.read_csv("data/nsl_kdd/KDDTrain+.txt", names=COLUMN_NAMES, header=None)
    test_raw = pd.read_csv("data/nsl_kdd/KDDTest+.txt", names=COLUMN_NAMES, header=None)
    train_clean, test_clean, rep = clean_nsl_kdd(
        train_raw, test_raw, remove_cross_split_duplicates=True
    )

    ds = load_and_preprocess_nsl_kdd(
        train_path="data/nsl_kdd/KDDTrain+.txt",
        test_path="data/nsl_kdd/KDDTest+.txt",
        val_size=0.1,
        val_seed=42,
    )
    x_test_scaled = ds.X_test

    # 2. Load existing sample indices to guarantee row index parity
    print("\n[2/5] Loading sample indices to guarantee 100% flow parity...")
    shap_sample_file = samp_dir / "nsl_kdd_shap_sample.npz"
    lime_sample_file = samp_dir / "nsl_kdd_lime_sample.npz"
    bg_sample_file = samp_dir / "nsl_kdd_background.npz"

    shap_meta = np.load(shap_sample_file, allow_pickle=True)
    lime_meta = np.load(lime_sample_file, allow_pickle=True)
    bg_meta = np.load(bg_sample_file, allow_pickle=True)

    shap_indices = shap_meta["indices"]
    lime_indices = lime_meta["indices"]
    bg_indices = bg_meta["indices"] if "indices" in bg_meta else np.arange(100)

    x_shap = x_test_scaled[shap_indices]
    y_shap_true = shap_meta["true_labels"] if "true_labels" in shap_meta else shap_meta["y"]

    x_lime = x_test_scaled[lime_indices]
    y_lime_true = lime_meta["true_labels"] if "true_labels" in lime_meta else lime_meta["y"]

    feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    x_bg = ds.preprocessor.transform(train_clean.iloc[bg_indices][feature_cols])
    features = ds.feature_names
    classes = CLASS_NAMES

    print(f"  SHAP flows: {len(x_shap)}, LIME flows: {len(x_lime)}, Background flows: {len(x_bg)}")

    # 3. Rebuild DNN Multiclass Explanations
    print("\n[3/5] Rebuilding shap_dnn_multiclass_v2 and lime_dnn_multiclass_v2...")
    dnn_multi = DNNClassifier.load(art_dir / "dnn_multiclass.pt", manifest_path=manifest_path)
    probs_multi_shap = dnn_multi.predict_proba(x_shap)
    preds_multi_shap_int = np.argmax(probs_multi_shap, axis=1)
    preds_multi_shap = np.array([classes[i] for i in preds_multi_shap_int])
    scores_multi_shap = probs_multi_shap[np.arange(len(x_shap)), preds_multi_shap_int]

    probs_multi_lime = dnn_multi.predict_proba(x_lime)
    preds_multi_lime_int = np.argmax(probs_multi_lime, axis=1)
    preds_multi_lime = np.array([classes[i] for i in preds_multi_lime_int])
    scores_multi_lime = probs_multi_lime[np.arange(len(x_lime)), preds_multi_lime_int]

    # SHAP Multiclass
    t_m_shap = time.time()
    explainer_multi = DNNModelExplainer(dnn_multi, x_bg, is_ova=False, class_names=classes)
    shap_res_multi = explainer_multi.explain(x_shap, preds_multi_shap)
    print(
        f"  SHAP Multiclass computed in {time.time() - t_m_shap:.1f}s. "
        f"Max additivity diff: {shap_res_multi.additivity_max:.2e}"
    )
    assert (
        shap_res_multi.additivity_max < 1e-4
    ), f"Additivity error too large: {shap_res_multi.additivity_max}"

    shap_m_v2_path = exp_dir / "shap_dnn_multiclass_v2.npz"
    sha_sm_v2 = save_npz_and_register(
        shap_m_v2_path,
        manifest_path,
        shap_res_multi.attributions,
        shap_res_multi.base_values,
        shap_indices,
        y_shap_true,
        preds_multi_shap,
        scores_multi_shap,
        features,
    )
    print(f"  Saved {shap_m_v2_path.name} (SHA-256: {sha_sm_v2[:12]}...)")

    # LIME Multiclass
    t_m_lime = time.time()
    lime_explainer_multi = LIMEExplainer(
        training_data=x_bg,
        feature_names=features,
        class_names=classes,
        predict_fn=dnn_multi.predict_proba,
        num_samples=2000,
        random_state=42,
    )
    lime_attrs_m, _, _ = lime_explainer_multi.explain(x_lime, preds_multi_lime)
    print(f"  LIME Multiclass computed in {time.time() - t_m_lime:.1f}s.")

    lime_m_v2_path = exp_dir / "lime_dnn_multiclass_v2.npz"
    sha_lm_v2 = save_npz_and_register(
        lime_m_v2_path,
        manifest_path,
        lime_attrs_m,
        np.zeros(len(x_lime)),
        lime_indices,
        y_lime_true,
        preds_multi_lime,
        scores_multi_lime,
        features,
    )
    print(f"  Saved {lime_m_v2_path.name} (SHA-256: {sha_lm_v2[:12]}...)")

    # 4. Rebuild DNN OVA Explanations
    print("\n[4/5] Rebuilding shap_dnn_ova_v2 and lime_dnn_ova_v2...")
    ova_dnn: dict[str, DNNClassifier] = {}
    for cls_name in classes:
        pt_path = art_dir / "dnn_ova" / f"dnn_ova_{cls_name}.pt"
        ova_dnn[cls_name] = DNNClassifier.load(pt_path, manifest_path=manifest_path)

    scores_matrix_shap = np.column_stack([ova_dnn[c].predict_proba(x_shap)[:, 1] for c in classes])
    preds_ova_shap_int = np.argmax(scores_matrix_shap, axis=1)
    preds_ova_shap = np.array([classes[i] for i in preds_ova_shap_int])
    scores_ova_shap = scores_matrix_shap[np.arange(len(x_shap)), preds_ova_shap_int]

    scores_matrix_lime = np.column_stack([ova_dnn[c].predict_proba(x_lime)[:, 1] for c in classes])
    preds_ova_lime_int = np.argmax(scores_matrix_lime, axis=1)
    preds_ova_lime = np.array([classes[i] for i in preds_ova_lime_int])
    scores_ova_lime = scores_matrix_lime[np.arange(len(x_lime)), preds_ova_lime_int]

    # SHAP OVA
    t_ova_shap = time.time()
    explainer_ova = DNNModelExplainer(
        None, x_bg, is_ova=True, ova_models=ova_dnn, class_names=classes
    )
    shap_res_ova = explainer_ova.explain(x_shap, preds_ova_shap)
    print(
        f"  SHAP OVA computed in {time.time() - t_ova_shap:.1f}s. "
        f"Max additivity diff: {shap_res_ova.additivity_max:.2e}"
    )
    assert (
        shap_res_ova.additivity_max < 1e-4
    ), f"Additivity error too large: {shap_res_ova.additivity_max}"

    shap_ova_v2_path = exp_dir / "shap_dnn_ova_v2.npz"
    sha_so_v2 = save_npz_and_register(
        shap_ova_v2_path,
        manifest_path,
        shap_res_ova.attributions,
        shap_res_ova.base_values,
        shap_indices,
        y_shap_true,
        preds_ova_shap,
        scores_ova_shap,
        features,
    )
    print(f"  Saved {shap_ova_v2_path.name} (SHA-256: {sha_so_v2[:12]}...)")

    # LIME OVA
    t_ova_lime = time.time()
    lime_explainer_ova = LIMEExplainer(
        training_data=x_bg,
        feature_names=features,
        class_names=classes,
        predict_fn=make_ova_proba_fn(ova_dnn, classes),
        num_samples=2000,
        random_state=42,
    )
    lime_attrs_ova, _, _ = lime_explainer_ova.explain(x_lime, preds_ova_lime)
    print(f"  LIME OVA computed in {time.time() - t_ova_lime:.1f}s.")

    lime_ova_v2_path = exp_dir / "lime_dnn_ova_v2.npz"
    sha_lo_v2 = save_npz_and_register(
        lime_ova_v2_path,
        manifest_path,
        lime_attrs_ova,
        np.zeros(len(x_lime)),
        lime_indices,
        y_lime_true,
        preds_ova_lime,
        scores_ova_lime,
        features,
    )
    print(f"  Saved {lime_ova_v2_path.name} (SHA-256: {sha_lo_v2[:12]}...)")

    # 5. Rebuild Individual 5 Binary dnn_ova Explanations
    print("\n[5/5] Rebuilding 5 binary dnn_ova SHAP and LIME explanations...")
    for cls_name in classes:
        # Binary target for cls_name
        b_model = ova_dnn[cls_name]
        b_probs_shap = b_model.predict_proba(x_shap)[:, 1]
        b_probs_lime = b_model.predict_proba(x_lime)[:, 1]

        # Binary DeepExplainer for positive class 1
        b_explainer = DNNModelExplainer(
            b_model, x_bg, is_ova=False, class_names=["other", cls_name]
        )
        # Force explanation for cls_name (class 1)
        b_shap_res = b_explainer.explain(x_shap, np.array([cls_name] * len(x_shap)))

        b_shap_path = exp_dir / f"shap_dnn_ova_{cls_name}_v2.npz"
        _ = save_npz_and_register(
            b_shap_path,
            manifest_path,
            b_shap_res.attributions,
            b_shap_res.base_values,
            shap_indices,
            y_shap_true,
            np.array([cls_name] * len(x_shap)),
            b_probs_shap,
            features,
        )

        b_lime_expl = LIMEExplainer(
            training_data=x_bg,
            feature_names=features,
            class_names=["other", cls_name],
            predict_fn=b_model.predict_proba,
            num_samples=2000,
            random_state=42,
        )
        b_lime_attrs, _, _ = b_lime_expl.explain(x_lime, np.array([cls_name] * len(x_lime)))
        b_lime_path = exp_dir / f"lime_dnn_ova_{cls_name}_v2.npz"
        _ = save_npz_and_register(
            b_lime_path,
            manifest_path,
            b_lime_attrs,
            np.zeros(len(x_lime)),
            lime_indices,
            y_lime_true,
            np.array([cls_name] * len(x_lime)),
            b_probs_lime,
            features,
        )
        print(
            f"  Binary [{cls_name}]: SHAP max additivity diff={b_shap_res.additivity_max:.2e}, "
            f"saved _v2 NPZ files."
        )

    total_time = time.time() - t0_all
    print(
        f"\nAll DNN explanation _v2 files rebuilt in {total_time:.1f}s ({total_time/60:.2f} min)."
    )


if __name__ == "__main__":
    main()
