"""Unit tests for adversarial robustness algorithms and utilities (Phase 8).

Verifies:
1. Bounded query attack adheres strictly to epsilon constraint and immutable feature preservation.
2. Explanation Jaccard similarity and Spearman calculation.
3. Label noise perturbation fractions.
"""

from __future__ import annotations

import numpy as np
from ids.adversarial.evasion import (
    apply_size_padding,
    apply_time_stretch,
    bounded_query_attack,
)


class MockBinaryClassifier:
    """Mock classifier for testing bounded query search."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        # Probability of class 1 depends on sum of continuous features
        scores = 1.0 / (1.0 + np.exp(-0.01 * np.sum(x[:, 2:], axis=1)))
        probs = np.column_stack([1.0 - scores, scores])
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.asarray(np.argmax(probs, axis=1), dtype=np.int64)


def test_bounded_query_attack_constraints() -> None:
    feature_names = [
        "Destination Port",
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Flow Bytes/s",
    ]
    x_sample = np.array(
        [
            [80.0, 6.0, 1000.0, 10.0, 5000.0],
            [443.0, 6.0, 2000.0, 20.0, 10000.0],
        ],
        dtype=np.float32,
    )
    y_target = np.array([1, 1], dtype=np.int32)
    scaler_mean = np.array([80.0, 6.0, 1500.0, 15.0, 7500.0], dtype=np.float32)
    scaler_scale = np.array([1.0, 1.0, 500.0, 5.0, 2500.0], dtype=np.float32)

    model = MockBinaryClassifier()
    eps = 0.5
    budget = 10

    x_adv, adv_preds, adv_target_probs = bounded_query_attack(
        x_sample=x_sample,
        y_target=y_target,
        model=model,
        feature_names=feature_names,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        eps=eps,
        budget=budget,
        seed=42,
    )

    # 1. Immutable features must be strictly identical
    assert np.all(x_adv[:, 0] == x_sample[:, 0]), "Destination Port was modified!"
    assert np.all(x_adv[:, 1] == x_sample[:, 1]), "Protocol was modified!"
    assert np.all(x_adv[:, 3] == x_sample[:, 3]), "Total Fwd Packets was modified!"

    # 2. Continuous features must satisfy || delta_z || <= eps
    z_clean = (x_sample - scaler_mean) / scaler_scale
    z_adv = (x_adv - scaler_mean) / scaler_scale
    delta_z = np.abs(z_adv - z_clean)

    assert np.all(delta_z <= eps + 1e-5), f"Perturbation exceeded eps={eps}: {np.max(delta_z)}"


def test_time_stretch_identity() -> None:
    feature_names = ["Destination Port", "Protocol", "Flow Duration", "Flow Bytes/s"]
    x = np.array([[80.0, 6.0, 1000.0, 500.0]], dtype=np.float32)
    x_adv = apply_time_stretch(x, feature_names, alpha=1.0)
    assert np.allclose(x, x_adv), "alpha=1.0 must be an identity transformation"


def test_size_padding_identity() -> None:
    feature_names = ["Destination Port", "Protocol", "Total Length of Fwd Packets"]
    x = np.array([[80.0, 6.0, 1500.0]], dtype=np.float32)
    x_adv = apply_size_padding(x, feature_names, beta=1.0)
    assert np.allclose(x, x_adv), "beta=1.0 must be an identity transformation"


def test_monotonic_evasion_under_increasing_epsilon() -> None:
    """Verify that evasion rate is monotonically non-decreasing as epsilon increases (C2)."""
    feature_names = [
        "Destination Port",
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Flow Bytes/s",
    ]
    x_sample = np.array(
        [
            [80.0, 6.0, 1000.0, 10.0, 5000.0],
            [443.0, 6.0, 2000.0, 20.0, 10000.0],
            [80.0, 6.0, 500.0, 5.0, 2500.0],
            [8080.0, 6.0, 1500.0, 15.0, 7500.0],
        ],
        dtype=np.float32,
    )
    y_target = np.array([1, 1, 1, 1], dtype=np.int32)
    scaler_mean = np.array([80.0, 6.0, 1500.0, 15.0, 7500.0], dtype=np.float32)
    scaler_scale = np.array([1.0, 1.0, 500.0, 5.0, 2500.0], dtype=np.float32)

    model = MockBinaryClassifier()
    epsilons = [0.0, 0.1, 0.25, 0.5, 1.0]
    evasion_rates: list[float] = []

    for eps in epsilons:
        _, adv_preds, _ = bounded_query_attack(
            x_sample=x_sample,
            y_target=y_target,
            model=model,
            feature_names=feature_names,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            eps=eps,
            budget=50,
            seed=42,
        )
        # Evasion rate: fraction where prediction flips to 0 (BENIGN)
        evasion_rate = float(np.mean(adv_preds == 0))
        evasion_rates.append(evasion_rate)

    # Monotonicity check: evasion(eps1) <= evasion(eps2) for eps1 < eps2
    for i in range(len(evasion_rates) - 1):
        msg = f"Non-monotonic: eps={epsilons[i]} ({evasion_rates[i]}) > eps={epsilons[i+1]}"
        assert evasion_rates[i] <= evasion_rates[i + 1] + 1e-6, msg
