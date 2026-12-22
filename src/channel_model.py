"""Uniform linear array channels, formation geometry, and uplink MAC rates."""

import itertools
from functools import lru_cache

import numpy as np

M, S, P = 8, 2.0, 40.0
TAU_UL, TAU_MC, TAU_UNI = 0.5, 0.15, 0.35
MIN_GAP = 0.055
FREQ_SPAN = 1.0
N = np.arange(M) - (M - 1) / 2


def H_of_u(u):
    """Build the unit-norm ULA channel matrix with one column per UAV."""
    return np.exp(1j * np.pi * N[:, None] * np.asarray(u)[None, :]) / np.sqrt(M)


def u_from_gaps(g):
    """Convert adjacent gaps to centered spatial frequencies."""
    x = np.r_[0, np.cumsum(g)]
    return x - 0.5 * (x[0] + x[-1])


def gap_from_u(u):
    return np.diff(u)


def gram(u):
    H = H_of_u(u)
    return H.conj().T @ H


@lru_cache(None)
def subset_indices(K):
    return [
        np.array(t)
        for j in range(1, K + 1)
        for t in itertools.combinations(range(K), j)
    ]


def ul_subsets_from_gram(G):
    """Compute the per-user frame rate bound for every nonempty MAC subset."""
    k = G.shape[0]
    out = []
    for ids in subset_indices(k):
        m = len(ids)
        A = np.eye(m) + S * G[np.ix_(ids, ids)]
        log = np.linalg.slogdet(A)[1]
        out.append(TAU_UL * log / (m * np.log(2)))
    return np.asarray(out)
