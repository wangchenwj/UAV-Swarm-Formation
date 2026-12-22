"""Multicast screening thresholds and the uplink sum-rate bound."""

import numpy as np

from .channel_model import P, S, TAU_MC


def control_gain(D0):
    """Convert the common frame rate to a required worst-user beam gain."""
    return (2 ** (D0 / TAU_MC) - 1) / P


def spectral_a(K, D0):
    """Return the necessary threshold on the largest Gram eigenvalue."""
    return K * (2 ** (D0 / TAU_MC) - 1) / P


def uplink_sum_rate_bound(K, D0):
    """Return the spectral sum-rate bound before uplink slot weighting."""
    concentration = max(1, spectral_a(K, D0))
    return np.log2(1 + S * concentration) + (K - 1) * np.log2(
        1 + S * (K - concentration) / (K - 1)
    )
