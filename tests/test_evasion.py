"""Unit tests for physically-consistent evasion transformations (Task T8.1).

Verifies mathematical invariants:
1. Duration and IAT features scale by alpha; rates scale by 1 / alpha.
2. Packet lengths scale by beta; packet variance scales by beta^2; byte rates scale by beta.
3. Ports, protocols, flags, and packet counts remain strictly invariant.
"""

from __future__ import annotations

import numpy as np
import pytest
from ids.adversarial.evasion import (
    BYTE_RATE_FEATURES,
    DURATION_FEATURES,
    IAT_FEATURES,
    IMMUTABLE_FEATURES,
    PACKET_LENGTH_FEATURES,
    PACKET_RATE_FEATURES,
    PACKET_VARIANCE_FEATURES,
    apply_size_padding,
    apply_time_stretch,
)


@pytest.fixture
def toy_flow() -> tuple[np.ndarray, list[str]]:
    """Create a toy flow feature vector with known positive values."""
    feature_names = [
        "Destination Port",
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Fwd Packet Length Mean",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Packet Length Variance",
        "FIN Flag Count",
        "SYN Flag Count",
    ]
    # Positive values
    values = np.array(
        [
            [
                80.0,  # Destination Port
                6.0,  # Protocol (TCP)
                1000.0,  # Flow Duration
                10.0,  # Total Fwd Packets
                8.0,  # Total Backward Packets
                500.0,  # Total Length of Fwd Packets
                50.0,  # Fwd Packet Length Mean
                5000.0,  # Flow Bytes/s
                18.0,  # Flow Packets/s
                100.0,  # Flow IAT Mean
                25.0,  # Packet Length Variance
                0.0,  # FIN Flag Count
                1.0,  # SYN Flag Count
            ]
        ],
        dtype=np.float32,
    )
    return values, feature_names


def test_time_stretch_invariants(toy_flow: tuple[np.ndarray, list[str]]) -> None:
    x, feat_names = toy_flow
    alphas = [1.0, 1.25, 1.5, 2.0, 4.0, 8.0]

    for alpha in alphas:
        x_adv = apply_time_stretch(x, feat_names, alpha)

        for i, name in enumerate(feat_names):
            orig_val = x[0, i]
            adv_val = x_adv[0, i]

            if name in DURATION_FEATURES | IAT_FEATURES:
                assert np.isclose(adv_val, orig_val * alpha), f"{name} should scale by {alpha}"
            elif name in PACKET_RATE_FEATURES | BYTE_RATE_FEATURES:
                assert np.isclose(adv_val, orig_val / alpha), f"{name} should scale by 1/{alpha}"
            elif name in IMMUTABLE_FEATURES or name in PACKET_LENGTH_FEATURES:
                assert np.isclose(
                    adv_val, orig_val
                ), f"{name} must remain unchanged under time stretch"


def test_size_padding_invariants(toy_flow: tuple[np.ndarray, list[str]]) -> None:
    x, feat_names = toy_flow
    betas = [1.0, 1.1, 1.25, 1.5, 2.0]

    for beta in betas:
        x_adv = apply_size_padding(x, feat_names, beta)

        for i, name in enumerate(feat_names):
            orig_val = x[0, i]
            adv_val = x_adv[0, i]

            if name in PACKET_LENGTH_FEATURES:
                assert np.isclose(adv_val, orig_val * beta), f"{name} should scale by {beta}"
            elif name in PACKET_VARIANCE_FEATURES:
                assert np.isclose(adv_val, orig_val * (beta**2)), f"{name} should scale by {beta}^2"
            elif name in BYTE_RATE_FEATURES:
                assert np.isclose(adv_val, orig_val * beta), f"{name} should scale by {beta}"
            elif name in IMMUTABLE_FEATURES or name in DURATION_FEATURES | IAT_FEATURES:
                assert np.isclose(
                    adv_val, orig_val
                ), f"{name} must remain unchanged under size padding"


def test_invalid_factors(toy_flow: tuple[np.ndarray, list[str]]) -> None:
    x, feat_names = toy_flow
    with pytest.raises(ValueError, match="Alpha must be positive"):
        apply_time_stretch(x, feat_names, -1.0)

    with pytest.raises(ValueError, match="Beta must be positive"):
        apply_size_padding(x, feat_names, -2.0)
