"""Sweep common-update loads using the five-seed search policy from Table I."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from src import channel_model as model
from src import formation_search as search
from src import spectral_bound as bounds

DATA_DIR = Path(__file__).resolve().parents[1] / 'results' / 'data'
FLEET_SIZES = (3, 4, 5)
COMMON_LOADS = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.65)
SEED_COUNT = 5
CANDIDATE_BUDGET = 4096
LOCAL_STARTS = 4
LOCAL_MAXITER = 80


def main():
    rows = []
    for K in FLEET_SIZES:
        for D0 in COMMON_LOADS:
            started_at = time.perf_counter()
            runs = []
            for seed_index in range(SEED_COUNT):
                seed = 20271000 + K * 101 + seed_index * 17
                pool = []
                stats = search.new_stats()
                for u in search.sobol_formations(K, CANDIDATE_BUDGET, seed):
                    candidate = search.cheap_eval(u, D0, stats=stats)
                    if candidate:
                        pool.append(candidate)
                pool = sorted(pool, key=lambda candidate: -candidate['score'])

                # Keep local starts separated in gap coordinates.
                starts = []
                for candidate in pool:
                    candidate_gaps = np.asarray(candidate['gaps'])
                    if all(
                        np.max(np.abs(candidate_gaps - np.asarray(start['gaps'])))
                        > 0.025
                        for start in starts
                    ):
                        starts.append(candidate)
                    if len(starts) >= LOCAL_STARTS:
                        break

                refined = []
                for start in starts:
                    solution, _ = search.polish(start, D0, maxiter=LOCAL_MAXITER)
                    refined.append(solution)
                best = (
                    max(pool[:1] + refined, key=lambda candidate: candidate['score'])
                    if pool
                    else None
                )
                audit = None
                if best is not None:
                    audit = search.restricted_beam_audit(best, D0)
                    assert audit['joint'] >= best['score'] - 1e-8
                    assert audit['mc_frame'] >= D0 - 1e-8
                runs.append(
                    dict(
                        seed=seed,
                        feasible_count=len(pool),
                        stats=stats,
                        best=search.clean(best),
                        audit=audit,
                    )
                )

            feasible = [run['best'] for run in runs if run['best'] is not None]
            best = (
                max(feasible, key=lambda candidate: candidate['score'])
                if feasible
                else None
            )
            scores = [candidate['score'] for candidate in feasible]

            # The joint bound is limited by both the uplink and the private downlink.
            uplink_bound = model.TAU_UL * bounds.uplink_sum_rate_bound(K, D0) / K
            downlink_bound = model.TAU_UNI * np.log2(1 + model.P / K)
            bound = min(uplink_bound, downlink_bound)

            row = dict(
                K=K,
                D0=D0,
                best_F=None if best is None else best['score'],
                mean_F=float(np.mean(scores)) if scores else None,
                std_F=float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
                min_F=min(scores) if scores else None,
                upper=bound,
                n_seeds=SEED_COUNT,
                feasible_seeds=len(scores),
                candidates=CANDIDATE_BUDGET,
                local_starts=LOCAL_STARTS,
                local_maxiter=LOCAL_MAXITER,
                feasible_count=sum(run['feasible_count'] for run in runs),
                rejected_spectral=sum(run['stats']['reject_spectrum'] for run in runs),
                beam_unresolved=sum(run['stats']['unresolved_beam'] for run in runs),
                time=time.perf_counter() - started_at,
                u=None if best is None else best['u'],
                runs=runs,
            )
            rows.append(row)
            print(
                f'K={K} D0={D0:.2f} F={row["best_F"]} '
                f'mean={row["mean_F"]} seconds={row["time"]:.1f}',
                flush=True,
            )

    (DATA_DIR / 'load_sweep_K345.json').write_text(
        json.dumps(rows, indent=2), encoding='utf-8'
    )
    with (DATA_DIR / 'load_sweep_K345.csv').open(
        'w', encoding='utf-8', newline=''
    ) as stream:
        columns = [key for key in rows[0] if key not in ('u', 'runs')]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in rows)


if __name__ == '__main__':
    main()
