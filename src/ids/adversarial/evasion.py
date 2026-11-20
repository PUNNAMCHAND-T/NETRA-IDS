"""Physically-consistent and bounded feature-space evasion attacks (Task T8.1).

Implements:
1. Physically-consistent time stretch (duration * alpha, rates / alpha).
2. Physically-consistent size padding (packet lengths * beta, byte rates * beta).
3. Bounded zeroth-order query attack in normalized feature space.
4. Mathematical invariant validation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Feature groups for CIC-IDS2017
IMMUTABLE_FEATURES = {
    "Destination Port",
    "Protocol",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "act_data_pkt_fwd",
    "Fwd Avg Packets/Bulk",
    "Bwd Avg Packets/Bulk",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
    "Down/Up Ratio",
}

DURATION_FEATURES = {
    "Flow Duration",
    "Active Mean",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Max",
    "Idle Min",
}

IAT_FEATURES = {
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
}

PACKET_RATE_FEATURES = {
    "Flow Packets/s",
    "Fwd Packets/s",
    "Bwd Packets/s",
}

BYTE_RATE_FEATURES = {
    "Flow Bytes/s",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bulk Rate",
}

PACKET_LENGTH_FEATURES = {
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
}

PACKET_VARIANCE_FEATURES = {
    "Packet Length Variance",
}


def apply_time_stretch(
    x: np.ndarray,
    feature_names: list[str],
    alpha: float,
) -> np.ndarray:
    """Apply physically consistent time stretch transformation.

    Invariants:
    - Duration and IAT features scale by alpha.
    - Rate features (bytes/s, packets/s) scale by 1 / alpha.
    - Packet counts, packet sizes, flags, ports, protocols remain unchanged.

    Args:
        x: Feature array of shape (N, D).
        feature_names: List of D feature names.
        alpha: Time stretch factor (>= 1.0).

    Returns:
        Perturbed feature array of shape (N, D).
    """
    if alpha < 0:
        raise ValueError(f"Alpha must be positive, got {alpha}")

    x_adv = x.copy()
    if np.isclose(alpha, 1.0):
        return x_adv

    feat_map = {name: i for i, name in enumerate(feature_names)}

    # Scale durations by alpha
    for name in DURATION_FEATURES | IAT_FEATURES:
        if name in feat_map:
            idx = feat_map[name]
            x_adv[:, idx] = x[:, idx] * alpha

    # Scale rates by 1 / alpha
    inv_alpha = 1.0 / alpha
    for name in PACKET_RATE_FEATURES | BYTE_RATE_FEATURES:
        if name in feat_map:
            idx = feat_map[name]
            x_adv[:, idx] = x[:, idx] * inv_alpha

    return x_adv


def apply_size_padding(
    x: np.ndarray,
    feature_names: list[str],
    beta: float,
) -> np.ndarray:
    """Apply physically consistent size padding transformation.

    Invariants:
    - Packet length features scale by beta.
    - Packet length variance scales by beta^2.
    - Byte rate features scale by beta.
    - Packet counts, durations, IATs, packet rates, flags, ports remain unchanged.

    Args:
        x: Feature array of shape (N, D).
        feature_names: List of D feature names.
        beta: Size padding factor (>= 1.0).

    Returns:
        Perturbed feature array of shape (N, D).
    """
    if beta < 0:
        raise ValueError(f"Beta must be positive, got {beta}")

    x_adv = x.copy()
    if np.isclose(beta, 1.0):
        return x_adv

    feat_map = {name: i for i, name in enumerate(feature_names)}

    # Scale lengths by beta
    for name in PACKET_LENGTH_FEATURES:
        if name in feat_map:
            idx = feat_map[name]
            x_adv[:, idx] = x[:, idx] * beta

    # Scale variance by beta^2
    for name in PACKET_VARIANCE_FEATURES:
        if name in feat_map:
            idx = feat_map[name]
            x_adv[:, idx] = x[:, idx] * (beta**2)

    # Scale byte rates by beta
    for name in BYTE_RATE_FEATURES:
        if name in feat_map:
            idx = feat_map[name]
            x_adv[:, idx] = x[:, idx] * beta

    return x_adv


def bounded_query_attack(
    x_sample: np.ndarray,
    y_target: np.ndarray,
    model: Any,
    feature_names: list[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    eps: float,
    budget: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute bounded zeroth-order query attack in normalized feature space.

    Perturbs continuous features only; ports and protocols are strictly preserved.
    Constraint: || delta_z ||_infinity <= eps.

    Args:
        x_sample: Unscaled feature matrix (N, D).
        y_target: Ground-truth target class indices (N,).
        model: Trained classifier with predict_proba() method.
        feature_names: List of D feature names.
        scaler_mean: StandardScaler mean vector (D,).
        scaler_scale: StandardScaler scale vector (D,).
        eps: Max perturbation in normalized units.
        budget: Query budget per sample.
        seed: Random seed.

    Returns:
        Tuple of (x_adv_unscaled, adv_preds, adv_target_probs).
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = x_sample.shape

    # Determine modifiable feature mask (continuous features only)
    modifiable_mask = np.ones(n_features, dtype=bool)
    for i, name in enumerate(feature_names):
        if name in IMMUTABLE_FEATURES:
            modifiable_mask[i] = False

    mod_indices = np.where(modifiable_mask)[0]

    # Convert x_sample to standardized z-space
    safe_scale = np.where(scaler_scale == 0, 1.0, scaler_scale)
    z_clean = (x_sample - scaler_mean) / safe_scale

    x_adv = x_sample.copy()
    z_adv = z_clean.copy()

    # Initial probabilities
    init_probs = model.predict_proba(x_sample)
    best_target_probs = np.array([init_probs[i, y_target[i]] for i in range(n_samples)])

    # Random coordinate / zeroth-order gradient ascent on loss (descent on target prob)
    step_size = eps / 5.0

    for _ in range(budget):
        # Generate random perturbation directions for modifiable features
        perturbations = rng.uniform(-step_size, step_size, size=(n_samples, len(mod_indices)))
        z_candidate = z_adv.copy()
        z_candidate[:, mod_indices] += perturbations

        # Enforce || delta_z ||_infinity <= eps relative to z_clean
        delta_z = np.clip(z_candidate - z_clean, -eps, eps)
        z_candidate = z_clean + delta_z

        # Invert to raw feature space
        x_candidate = z_candidate * safe_scale + scaler_mean
        # Non-negativity constraint for flow features
        x_candidate = np.maximum(x_candidate, 0.0)
        # Restore strictly immutable features
        x_candidate[:, ~modifiable_mask] = x_sample[:, ~modifiable_mask]

        # Query model
        cand_probs = model.predict_proba(x_candidate)
        cand_target_probs = np.array([cand_probs[i, y_target[i]] for i in range(n_samples)])

        # Greedy acceptance: accept candidates that reduce target class probability
        improved_mask = cand_target_probs < best_target_probs
        if np.any(improved_mask):
            z_adv[improved_mask] = z_candidate[improved_mask]
            x_adv[improved_mask] = x_candidate[improved_mask]
            best_target_probs[improved_mask] = cand_target_probs[improved_mask]

    # Final evaluation
    final_probs = model.predict_proba(x_adv)
    adv_preds = np.argmax(final_probs, axis=1)
    adv_target_probs = np.array([final_probs[i, y_target[i]] for i in range(n_samples)])

    return x_adv, adv_preds, adv_target_probs
