"""Reproduce the five-seed nonuniform search at common load 0.60.

The outer budget counts Sobol formations. Each distinct local start receives
a separate SLSQP iteration budget.
"""

import json
from pathlib import Path

import numpy as np

from src import formation_search as search

D0 = 0.60


def solve(K, seed, budget=4096, local_starts=4):
    """Return the best verified formation found for one seed."""
    feasible = []
    for u in search.sobol_formations(K, budget, seed):
        candidate = search.cheap_eval(u, D0)
        if candidate is not None:
            feasible.append(candidate)
    feasible.sort(key=lambda candidate: -candidate['score'])
    if not feasible:
        return None

    starts = []
    for candidate in feasible:
        if all(
            np.max(np.abs(np.asarray(candidate['gaps']) - np.asarray(start['gaps'])))
            > 0.025
            for start in starts
        ):
            starts.append(candidate)
            if len(starts) >= local_starts:
                break

    refined = []
    for start in starts:
        solution, _ = search.polish(start, D0, maxiter=80)
        refined.append(solution)
    best = max(feasible[:1] + refined, key=lambda candidate: candidate['score'])
    audit = search.restricted_beam_audit(best, D0)
    assert audit['mc_frame'] >= D0 - 1e-8
    assert abs(audit['joint'] - best['score']) < 1e-7
    return dict(
        K=K,
        seed=seed,
        pool_budget=budget,
        feasible_count=len(feasible),
        best_F=best['score'],
        ul=best['ul'],
        dl=best['dl_rzf_frame'],
        mc=best['mc_frame'],
        u=best['u'],
    )


if __name__ == '__main__':
    rows = []
    for K in [3, 4, 5]:
        for seed_index in range(5):
            seed = 20271000 + K * 101 + seed_index * 17
            result = solve(K, seed)
            print(K, seed, result['best_F'] if result else 'unresolved', flush=True)
            rows.append(result)

    output = (
        Path(__file__).resolve().parents[1]
        / 'results'
        / 'data'
        / 'recomputed_matched_K345.json'
    )
    with output.open('w', encoding='utf-8') as stream:
        json.dump(rows, stream, indent=2)
