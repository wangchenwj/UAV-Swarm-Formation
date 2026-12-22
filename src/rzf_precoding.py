"""Regularized zero-forcing directions and fair power allocation."""

import numpy as np

from .channel_model import P, TAU_UNI

REG_BANK = (0.0, 0.02, 0.08, 0.2, 0.5, 1.0, 3.0, 20.0, 1000.0)


def rzf_mmf_from_gram(G, return_beams=False):
    """Achievable power-optimized linear SDMA for a finite regularized-ZF bank.
    For any chosen directions solve common SINR by a Perron eigenproblem, producing
    an explicit feasible downlink precoder, not a claim of global SDMA optimality.
    """
    K = G.shape[0]
    best = (-np.inf, None, None, None, None)
    for reg in REG_BANK:
        # normalized effective user-gain matrix, avoiding MxM inverses
        B = np.linalg.solve(G + max(reg, 1e-12) * np.eye(K), np.eye(K))
        norms = np.real(np.sum(B.conj() * (G @ B), axis=0))
        if np.any(norms <= 1e-13):
            continue
        W = B / np.sqrt(norms)[None, :]
        cross = np.abs(G @ W) ** 2
        desired = np.diag(cross)
        if np.min(desired) < 1e-12:
            continue
        F = cross / desired[:, None]
        np.fill_diagonal(F, 0.0)
        n = 1 / desired
        A = np.zeros((K + 1, K + 1))
        A[:K, :K] = F
        A[:K, -1] = n
        A[-1, :K] = F.sum(axis=0) / P
        A[-1, -1] = n.sum() / P
        eigval, eigvec = np.linalg.eig(A)
        idx = int(np.argmax(eigval.real))
        lamb = float(eigval[idx].real)
        if lamb <= 0:
            continue
        gamma = 1 / lamb
        # Reconstruct positive powers from SINR equations; the Perron eigenvector
        # itself is nonunique when interference matrix is reducible (e.g. G=I).
        try:
            powers = np.linalg.solve(np.eye(K) - gamma * F, gamma * n)
        except np.linalg.LinAlgError:
            continue
        if np.min(powers) < -1e-6:
            continue
        powers = np.maximum(powers, 0.0)
        powers *= P / powers.sum()
        actual = (
            np.diag(cross) * powers / (1 + cross @ powers - np.diag(cross) * powers)
        )
        rate = TAU_UNI * np.log2(1 + np.min(actual))
        if rate > best[0]:
            best = (float(rate), float(reg), W, powers, cross)
    if not np.isfinite(best[0]):
        raise RuntimeError('No feasible RZF beam')
    if return_beams:
        return best
    return best[0], best[1]


def zf_from_gram(G):
    eig = np.linalg.eigvalsh(G)
    if eig[0] < 1e-10:
        return 0.0
    v = np.sum(1 / eig)
    return TAU_UNI * np.log2(1 + P / v)
