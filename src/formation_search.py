"""Screen, refine, and audit formations under the common-update constraint."""

import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from .channel_model import (
    FREQ_SPAN,
    M,
    MIN_GAP,
    P,
    TAU_MC,
    TAU_UNI,
    H_of_u,
    gram,
    u_from_gaps,
    ul_subsets_from_gram,
)
from .multicast_beamforming import best_beam, mc_gain_from_phase
from .rzf_precoding import rzf_mmf_from_gram, zf_from_gram
from .spectral_bound import control_gain, spectral_a

# Feasibility margin applied during local refinement.
MC_MARGIN_BPS = 1e-6


def new_stats():
    return {
        s: 0
        for s in [
            'gram',
            'eigen',
            'reject_spectrum',
            'phase_beam_checks',
            'construct_calls',
            'unresolved_beam',
            'ul_evals',
            'zf_evals',
            'local_evals',
            'local_iters',
            'local_success',
            'local_attempt',
            'primal_checks',
            'sdma_calls',
            'sdma_iters',
            'rzf_calls',
        ]
    }


def sobol_formations(K, n, seed):
    z = qmc.Sobol(d=K, scramble=True, seed=seed).random_base2(
        m=int(np.ceil(np.log2(n)))
    )[:n]
    for zz in z:
        avail = FREQ_SPAN - (K - 1) * MIN_GAP
        frac = zz[: K - 1] / max(zz[: K - 1].sum(), 1e-14)
        g = MIN_GAP + avail * zz[-1] * frac
        yield u_from_gaps(g)


def structured_formations(K):
    # orthogonal-like, uniformly compressed, and alternating two-cluster gaps
    orth = 2 / M
    for interval in [
        MIN_GAP,
        0.075,
        0.10,
        0.13,
        0.16,
        0.20,
        0.23,
        orth,
        0.28,
        1 / (K - 1),
    ]:
        if interval * (K - 1) <= FREQ_SPAN:
            yield u_from_gaps(np.full(K - 1, interval))
    for gap0 in [0.075, 0.10, 0.13, 0.16, 0.19, 0.22]:
        for gap1 in [0.075, 0.12, 0.16, 0.20, 0.24, 0.30, 0.40]:
            gaps = np.full(K - 1, gap0)
            gaps[np.arange(K - 1) % 2 == 1] = gap1
            if gaps.sum() <= FREQ_SPAN:
                yield u_from_gaps(gaps)
    # staggered / edge clusters, no Gate-1 witness injected
    for j in range(K - 1):
        for tiny in [0.055, 0.08, 0.13, 0.17]:
            for large in [0.16, 0.23, 0.30]:
                gaps = np.full(K - 1, large)
                gaps[j] = tiny
                if gaps.sum() <= FREQ_SPAN:
                    yield u_from_gaps(gaps)


def cheap_eval(u, D0, nphase=4, spectral=True, stats=None):
    """Screen a formation and score it using the constructed multicast and RZF beams."""
    K = len(u)
    G = gram(u)
    if stats is not None:
        stats['gram'] += 1
    if spectral:
        lam = float(np.linalg.eigvalsh(G)[-1])
        if stats is not None:
            stats['eigen'] += 1
        if lam + 1e-12 < spectral_a(K, D0):
            if stats is not None:
                stats['reject_spectrum'] += 1
            return None
    gain, b, beam_count = best_beam(G, nphase)
    if stats is not None:
        stats['phase_beam_checks'] += beam_count
        stats['construct_calls'] += 1
    if gain + 1e-12 < control_gain(D0):
        if stats is not None:
            stats['unresolved_beam'] += 1
        return None
    sub = ul_subsets_from_gram(G)
    dl_zf = zf_from_gram(G)
    dl, reg = rzf_mmf_from_gram(G)
    if stats is not None:
        stats['ul_evals'] += 1
        stats['zf_evals'] += 1
        stats['rzf_calls'] += 1
    uval = float(np.min(sub))
    joint = min(uval, dl)
    return dict(
        K=K,
        u=list(map(float, u)),
        gaps=list(map(float, np.diff(u))),
        score=joint,
        ul=uval,
        dl_zf=dl_zf,
        dl_rzf_frame=dl,
        rzf_reg=reg,
        mc_gain=gain,
        mc_frame=TAU_MC * np.log2(1 + P * gain),
        beam_phases=[[float(z.real), float(z.imag)] for z in b],
        beam_complex=b,
    )


def polish(start, D0, maxiter=100, stats=None):
    """Refine the formation with its initial multicast phase vector fixed."""
    u = np.asarray(start['u'])
    K = len(u)
    b = np.asarray(start['beam_complex'])
    if stats is not None:
        stats['local_attempt'] += 1
    memo = {'key': None, 'val': None}

    def constraint_slacks(x):
        key = tuple(x)
        if key == memo['key']:
            return memo['val']
        gaps = x[: K - 1]
        G = gram(u_from_gaps(gaps))
        sub = ul_subsets_from_gram(G)
        dl, _ = rzf_mmf_from_gram(G)
        if stats is not None:
            stats['rzf_calls'] += 1
        mc = mc_gain_from_phase(G, b)
        # The final coordinate is the target fair rate. Each slack must be nonnegative.
        slacks = np.r_[
            sub - x[-1],
            dl - x[-1],
            mc - control_gain(D0 + MC_MARGIN_BPS),
            1 - np.sum(gaps),
        ]
        if stats is not None:
            stats['local_evals'] += 1
        memo.update(key=key, val=slacks)
        return slacks

    def objective(x):
        return -x[-1]

    x0 = np.r_[np.diff(u), start['score']]
    constraint = {'type': 'ineq', 'fun': constraint_slacks}
    result = minimize(
        objective,
        x0,
        method='SLSQP',
        bounds=[(MIN_GAP, 1)] * (K - 1) + [(0.0, 2.5)],
        constraints=[constraint],
        options={'maxiter': maxiter, 'ftol': 1e-9, 'disp': False},
    )
    if stats is not None:
        stats['local_iters'] += int(result.nit)
    # Recompute using the exact preserved beam and explicit formulas.
    final_gaps = np.asarray(result.x[: K - 1])
    final_u = u_from_gaps(final_gaps)
    if np.min(final_gaps) < MIN_GAP - 1e-7 or np.sum(final_gaps) > 1 + 1e-7:
        return start, {'success': False, 'reason': 'geometry', 'nit': result.nit}
    G = gram(final_u)
    mc_vec = mc_gain_from_phase(G, b)
    worst_mc_gain = float(mc_vec.min())
    if worst_mc_gain < control_gain(D0) - 1e-8:
        return start, {'success': False, 'reason': 'multicast', 'nit': result.nit}
    ul = float(ul_subsets_from_gram(G).min())
    dl, reg = rzf_mmf_from_gram(G)
    dl_zf = zf_from_gram(G)
    joint_rate = min(ul, dl)
    if joint_rate < start['score'] - 1e-8:
        return start, {'success': False, 'reason': 'no_improvement', 'nit': result.nit}
    if stats is not None:
        stats['local_success'] += 1
    out = dict(
        K=K,
        u=final_u.tolist(),
        gaps=final_gaps.tolist(),
        score=joint_rate,
        ul=ul,
        dl_zf=dl_zf,
        dl_rzf_frame=dl,
        rzf_reg=reg,
        mc_gain=worst_mc_gain,
        mc_frame=TAU_MC * np.log2(1 + P * worst_mc_gain),
        beam_phases=[[float(z.real), float(z.imag)] for z in b],
        beam_complex=b,
    )
    return out, {
        'success': bool(result.success),
        'reason': str(result.message),
        'nit': int(result.nit),
    }


def evaluate_pool(K, D0, n, seed, nphase, spectral=True):
    stats = new_stats()
    t0 = time.perf_counter()
    pool = []
    source_counts = {'sobol': 0, 'structured': 0}
    for name, candidates in [
        ('sobol', sobol_formations(K, n, seed)),
        ('structured', structured_formations(K)),
    ]:
        for u in candidates:
            r = cheap_eval(u, D0, nphase, spectral, stats)
            source_counts[name] += 1
            if r:
                r['source'] = name
                pool.append(r)
    stats['elapsed'] = time.perf_counter() - t0
    return sorted(pool, key=lambda x: -x['score']), stats, source_counts


def restricted_beam_audit(entry, D0, tol=1e-8):
    """Verify geometry, rates, and power from the explicit beam vectors."""
    u = np.asarray(entry['u'])
    K = len(u)
    H = H_of_u(u)
    G = H.conj().T @ H
    b = np.array([z[0] + 1j * z[1] for z in entry['beam_phases']])
    v = H @ b
    v = v / np.linalg.norm(v)
    g = np.abs(H.conj().T @ v) ** 2
    # Explicit primal precoder from finite-bank RZF & Perron power allocation.
    dl_ref, reg, W, powers, Z = rzf_mmf_from_gram(G, return_beams=True)
    beams = H @ W * np.sqrt(powers)[None, :]
    Y = H.conj().T @ beams
    gpriv = np.abs(np.diag(Y)) ** 2 / (
        1 + np.sum(np.abs(Y) ** 2, axis=1) - np.abs(np.diag(Y)) ** 2
    )
    assert abs(np.sum(np.abs(beams) ** 2) - P) < 1e-5
    assert abs(TAU_UNI * np.log2(1 + np.min(gpriv)) - dl_ref) < 1e-5
    ul = ul_subsets_from_gram(G).min() * 1.0
    mc = TAU_MC * np.log2(1 + P * g.min())
    dl = TAU_UNI * np.log2(1 + gpriv.min())
    obj = min(ul, dl)
    assert np.min(np.diff(u)) >= MIN_GAP - tol and (u.max() - u.min()) <= 1 + tol
    assert mc >= D0 - tol and np.abs(obj - entry['score']) < 2e-7
    return {
        'min_gap': float(np.min(np.diff(u))),
        'span': float(np.ptp(u)),
        'mc_frame': float(mc),
        'mc_margin': float(mc - D0),
        'ul_frame': float(ul),
        'dl_rzf_frame': float(dl),
        'joint': float(obj),
        'sdma_total_power': float(np.sum(np.abs(beams) ** 2)),
        'sdma_sinr_spread': float(np.ptp(gpriv)),
    }


def clean(entry):
    if entry is None:
        return None
    return {k: v for k, v in entry.items() if k != 'beam_complex'}
