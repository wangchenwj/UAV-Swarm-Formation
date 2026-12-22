"""Rank-one multicast beams from a deterministic phase codebook."""

import itertools
from functools import lru_cache

import numpy as np
from scipy.stats import qmc


@lru_cache(None)
def phase_codebook(K, nphase=4):
    """Deterministic budget-capped QPSK codebook; no exponential growth.
    All sign sequences used when they fit, then Sobol QPSK patterns.
    Exhaustive only when total 4^(K-1) <= MAX_PHASE_BEAMS.
    """
    MAX_PHASE_BEAMS = 128
    nall = nphase ** (K - 1)
    phases = np.exp(2j * np.pi * np.arange(nphase) / nphase)
    if nall <= MAX_PHASE_BEAMS:
        return np.asarray(
            [(1.0,) + t for t in itertools.product(phases, repeat=K - 1)], dtype=complex
        ).T
    patterns = []
    seen = set()

    def add(t):
        key = tuple(t)
        if key not in seen:
            seen.add(key)
            patterns.append((1.0,) + tuple(phases[i] for i in t))

    # Cover all real signed phase sequences for modest K.
    if 2 ** (K - 1) <= MAX_PHASE_BEAMS:
        for signs in itertools.product((0, 2), repeat=K - 1):
            add(signs)
    # Continue with a fixed-size low-discrepancy QPSK bank.
    z = qmc.Sobol(d=K - 1, scramble=True, seed=20261008 + 7 * K).random_base2(m=11)
    for row in z:
        add(tuple(np.minimum((row * nphase).astype(int), nphase - 1)))
        if len(patterns) >= MAX_PHASE_BEAMS:
            break
    return np.asarray(patterns[:MAX_PHASE_BEAMS], dtype=complex).T


def mc_gain_from_phase(G, b):
    gb = G @ b
    denom = np.real(np.vdot(b, gb))
    if denom <= 1e-12:
        return -np.inf
    return np.abs(gb) ** 2 / denom


def best_beam(G, nphase=4):
    K = len(G)
    B = phase_codebook(K, nphase)
    GB = G @ B
    den = np.maximum(np.real(np.sum(B.conj() * GB, axis=0)), 1e-14)
    gains = np.abs(GB) ** 2 / den[None, :]
    min_gains = gains.min(axis=0)
    index = int(np.argmax(min_gains))
    return float(min_gains[index]), np.asarray(B[:, index]), int(B.shape[1])
