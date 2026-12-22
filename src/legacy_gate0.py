"""Gate0 reproducible K-UAV TDD LoS MAC + separate DL multicast and ZF unicast subslots.
Pure numpy/scipy; 1D equispaced-spatial-frequency formation family, plus certified multicast upper bounds.
No RSMA.  Equidistant users => normalized channel norm = 1.
"""

from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

M = 8
P_UL = 2.0
P_DL = 40.0
ALPHA = 0.5
BETA = 0.3
R = 100.0
N = np.arange(M) - (M - 1) / 2


def H_of_u(u):
    return np.exp(1j * np.pi * N[:, None] * np.asarray(u)[None, :]) / np.sqrt(M)


def ul_mac_symmetric(H, s=P_UL):
    K = H.shape[1]
    val = 1e9
    b = None
    for m in range(1, K + 1):
        for ix in combinations(range(K), m):
            T = H[:, ix]
            C = np.eye(m) + s * (T.conj().T @ T)
            sign, logdet = np.linalg.slogdet(C)
            cur = logdet / (np.log(2) * m)
            if cur < val:
                val = cur
                b = ix
    return val, b


def dl_zf_mmf(H, p=P_DL):
    G = H.conj().T @ H
    eigen = np.linalg.eigvalsh(G)
    if eigen[0] <= 1e-10:
        return 0.0
    return np.log2(1 + p / np.sum(1 / eigen))


def dl_sdma_mmf_duality(H, p=P_DL, tol=2e-10):
    """Optimal linear downlink SINR MMF under sum power via uplink-downlink SINR duality.
    Virtual uplink optimal MMSE receive filters and normalized standard interference fixed-point.
    Returns log2(1+SINR); check convergence explicitly.
    """
    K = H.shape[1]
    q = np.full(K, p / K, dtype=float)
    g = H.conj().T @ H
    err = 1.0
    for niter in range(2500):
        C = np.eye(K) + (
            q[:, None] * g
        )  # I + diag(q) G eigen equiv, but Sherman requires equivalent form below
        # h^H S^-1 h = diag(G (I+ diag(q) G)^-1), robust solve linear system
        # using I + Q^0.5 G Q^0.5 hermitian with q nonnegative
        sq = np.sqrt(q)
        V = np.eye(K) + sq[:, None] * g * sq[None, :]
        inv = np.linalg.solve(V, sq[:, None] * g * sq[None, :])
        diag = np.real(np.diag(inv)) / q
        F = 1 / diag - q
        F = np.maximum(F, 1e-12)
        q_new = p * F / F.sum()
        err = np.max(np.abs(q_new - q))
        q = q_new
        if err < tol:
            break
    if err >= tol:
        raise RuntimeError(f'DL MMF not converged err={err} q={q}')
    sq = np.sqrt(q)
    V = np.eye(K) + sq[:, None] * g * sq[None, :]
    inv = np.linalg.solve(V, sq[:, None] * g * sq[None, :])
    diag = np.real(np.diag(inv)) / q
    gains = diag / (1 - q * diag)
    sinr = q * gains
    assert np.max(sinr) - np.min(sinr) < 2e-7, (sinr, q)
    return float(np.log2(1 + sinr.min())), q, niter


def multicast_construct(H, do_refine=True):
    K = H.shape[1]
    Q = np.linalg.qr(H)[0][:, :K]
    T = H.conj().T @ Q
    # all +/- phase coherent combinations + leading-eigenvector as robust starts
    starts = []
    for signs in product([-1.0, 1.0], repeat=K - 1):
        b = np.array((1.0,) + signs)
        z = Q.conj().T @ (H @ b)
        if np.linalg.norm(z) > 1e-14:
            starts.append(z / np.linalg.norm(z))
    C = H @ H.conj().T
    eigv = np.linalg.eigh(C)[1][:, -1]
    starts.append(Q.conj().T @ eigv)

    def valz(z):
        v = z[:K] + 1j * z[K:]
        v = v / np.linalg.norm(v)
        return float(np.min(np.abs(T @ v) ** 2))

    best = max(starts, key=lambda z: valz(np.r_[z.real, z.imag]))
    lo = valz(np.r_[best.real, best.imag])
    if not do_refine:
        return lo, best, False
    for z0 in sorted(starts, key=lambda z: -valz(np.r_[z.real, z.imag]))[:3]:
        xx = np.r_[z0.real, z0.imag, lo]

        def consfun(x):
            z = x[:K] + 1j * x[K : 2 * K]
            return np.abs(T @ z) ** 2 - x[-1]

        def normeq(x):
            return np.sum(x[: 2 * K] ** 2) - 1

        res = minimize(
            lambda x: -x[-1],
            xx,
            method='SLSQP',
            bounds=[(None, None)] * (2 * K) + [(0.0, 1.0)],
            constraints=[
                {'type': 'ineq', 'fun': consfun},
                {'type': 'eq', 'fun': normeq},
            ],
            options={'maxiter': 180, 'ftol': 2e-10},
        )
        z = res.x[:K] + 1j * res.x[K : 2 * K]
        if np.linalg.norm(z) > 1e-10:
            cur = valz(np.r_[z.real, z.imag])
            if cur > lo:
                best = z / np.linalg.norm(z)
                lo = cur
    return lo, best, True


def multicast_sdp_dual_upper(H):
    K = H.shape[1]
    G = H.conj().T @ H

    # lambda_max(H diag(lambda) H^H): bounds max-min single beam; SDP dual
    def fun(lam):
        C = H @ (lam[:, None] * H.conj().T)
        eigval, eigvec = np.linalg.eigh(C)
        v = eigvec[:, -1]
        grad = np.abs(H.conj().T @ v) ** 2
        return eigval[-1], grad

    eq = {'type': 'eq', 'fun': lambda a: np.sum(a) - 1, 'jac': lambda a: np.ones(K)}
    sol = minimize(
        fun,
        np.ones(K) / K,
        jac=True,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * K,
        constraints=[eq],
        options={'maxiter': 150, 'ftol': 5e-12},
    )
    upper = fun(sol.x)[0]
    return float(upper), sol.success


def calc(K, delta, refine=True, upper=True):
    u = np.linspace(-(K - 1) / 2, (K - 1) / 2, K) * delta
    H = H_of_u(u)
    ul, act = ul_mac_symmetric(H)
    priv = dl_zf_mmf(H)
    priv_mm, ul_q, n_iter = dl_sdma_mmf_duality(H)
    mc, z, ran = multicast_construct(H, refine)
    ub, success = multicast_sdp_dual_upper(H) if upper else (np.nan, False)
    return {
        'K': K,
        'delta': delta,
        'u_span': np.ptp(u),
        'ul': ALPHA * ul,
        'dl': (1 - ALPHA) * (1 - BETA) * priv,
        'joint': min(ALPHA * ul, (1 - ALPHA) * (1 - BETA) * priv),
        'dl_opt': (1 - ALPHA) * (1 - BETA) * priv_mm,
        'joint_opt': min(ALPHA * ul, (1 - ALPHA) * (1 - BETA) * priv_mm),
        'mmf_fixedpoint_iter': n_iter,
        'mc': (1 - ALPHA) * BETA * np.log2(1 + P_DL * mc),
        'mc_ub': (1 - ALPHA) * BETA * np.log2(1 + P_DL * ub),
        'mc_gain': mc,
        'mc_sdp_ub_gain': ub,
        'sdp_gap': ub - mc,
        'ul_bottleneck_subset': str(act),
        'upper_success': success,
        'u': u,
    }


if __name__ == '__main__':
    import pandas as pd

    cases = [
        ('A_K3_wide', 3, 0.055, 0.25),
        ('B_K4_wide', 4, 0.055, 0.25),
        ('C_K4_compact', 4, 0.055, 0.13),
    ]
    results = []
    for name, K, a, b in cases:
        print(f'Case {name}...', flush=True)
        grid = np.linspace(a, b, 61)
        for j, d in enumerate(grid):
            r = calc(K, d, True, True)
            r['case'] = name
            results.append({k: v for k, v in r.items() if k != 'u'})
            if j % 20 == 0:
                print(
                    ' step',
                    j,
                    'delta',
                    round(d, 5),
                    'MC',
                    round(r['mc'], 5),
                    'UB',
                    round(r['mc_ub'], 5),
                    'joint',
                    round(r['joint'], 5),
                    'gap',
                    round(r['sdp_gap'], 7),
                    flush=True,
                )
    data = pd.DataFrame(results)
    output = (
        Path(__file__).resolve().parents[1]
        / 'results/data/icc_k_uav_multicast_gate0_grid.csv'
    )
    data.to_csv(output, index=False)
    print('Grid summary:')
    for name, K, a, b in cases:
        df = data[data.case == name].copy()
        o = df.iloc[(df.delta - (0.25)).abs().argsort().iloc[0]] if b >= 0.25 else None
        print(
            name,
            'orth',
            None if o is None else (o.delta, o.joint, o.mc),
            'delta min',
            df.iloc[0][['delta', 'joint', 'mc', 'mc_ub']].to_dict(),
            'gap max',
            df.sdp_gap.max(),
            'mmf_iters_max',
            df.mmf_fixedpoint_iter.max(),
        )
        for requirement in [0.35, 0.45, 0.50, 0.54, 0.60, 0.65, 0.70, 0.75]:
            feasible = df[df.mc >= requirement - 1e-9]
            excl = df[df.mc_ub < requirement - 1e-9]
            if feasible.empty:
                print(
                    'req',
                    requirement,
                    'NO FEASIBLE FOUND',
                    'upper-infeas count',
                    len(excl),
                )
            else:
                x = feasible.loc[feasible.joint.idxmax()]
                print(
                    'req',
                    requirement,
                    'best delta',
                    round(x.delta, 5),
                    'ZFjoint',
                    round(x.joint, 5),
                    'OPTjoint',
                    round(x.joint_opt, 5),
                    'MC',
                    round(x.mc, 5),
                    'UB gap',
                    round(x.sdp_gap, 6),
                )
