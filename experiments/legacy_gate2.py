"""Run the earlier Gate-2 benchmark and its independent reference search."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.channel_model import MIN_GAP, TAU_UNI, H_of_u, u_from_gaps
from src.formation_search import (
    cheap_eval,
    clean,
    evaluate_pool,
    new_stats,
    polish,
    restricted_beam_audit,
)
from src.legacy_gate0 import dl_sdma_mmf_duality

OUT = Path(__file__).resolve().parents[1] / 'results' / 'data'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loads', type=str, default='0.54,0.60,0.65')
    parser.add_argument('--n', type=int, default=256)
    parser.add_argument('--reference-n', type=int, default=1024)
    parser.add_argument('--local', type=int, default=4)
    parser.add_argument('--ref-local', type=int, default=8)
    parser.add_argument('--maxiter', type=int, default=110)
    args = parser.parse_args()
    out = []
    flat = []
    for K in [3, 4, 6]:
        for D0 in [float(v) for v in args.loads.split(',')]:
            seed = 20261008 + K + int(round(D0 * 1000))
            print(f'K={K} D0={D0:.2f}: proposed pool...', flush=True)
            pool, stat, src = evaluate_pool(K, D0, args.n, seed, 4, True)
            no_pool, no_stat, _ = evaluate_pool(K, D0, args.n, seed, 4, False)
            # Non-spectral ablation checks exactly same Sobol + structured candidate stream.
            assert len(pool) == len(no_pool)
            assert (not pool and not no_pool) or (
                pool and no_pool and abs(pool[0]['score'] - no_pool[0]['score']) < 1e-9
            )
            if not pool:
                print('NO INITIAL FEASIBLE K=', K)
                continue
            before = pool[0]
            uplink_first = max(pool, key=lambda x: x['ul'])
            control_first = max(pool, key=lambda x: x['mc_gain'])
            pure_sobol = max(
                (v for v in pool if v['source'] == 'sobol'),
                key=lambda x: x['score'],
                default=None,
            )
            seen = set()
            seeds = []
            # Diverse top seeds, not all clones of same nearby region
            for v in pool:
                key = tuple(np.round(v['gaps'], 2))
                if key not in seen:
                    seeds.append(v)
                    seen.add(key)
                if len(seeds) >= args.local:
                    break
            ls = new_stats()
            t0 = time.perf_counter()
            refined = []
            logs = []
            for start in seeds:
                r, info = polish(start, D0, args.maxiter, ls)
                r['source'] = 'refined'
                refined.append(r)
                logs.append(info)
            local_time = time.perf_counter() - t0
            winner = max([before] + refined, key=lambda x: x['score'])
            print(
                ' K',
                K,
                'raw',
                round(before['score'], 6),
                'local',
                round(winner['score'], 6),
                'times',
                round(stat['elapsed'], 2),
                round(local_time, 2),
                's',
                flush=True,
            )
            # Independent reference pool: disjoint Sobol scramble, more candidates and longer polish.
            print(f'K={K} D0={D0:.2f}: independent reference pool...', flush=True)
            ref_pool, ref_stats, _ = evaluate_pool(
                K, D0, args.reference_n, seed + 10000, 4, True
            )
            # Include nonuniform Gate-1 strict witness only in reference (independent check)
            if K == 4:
                w = cheap_eval(np.array([-0.28, -0.116, 0.116, 0.28]), D0, 4, True)
                if w:
                    ref_pool.append(w)
            rseeds = []
            sseen = set()
            for v in sorted(ref_pool, key=lambda x: -x['score']):
                key = tuple(np.round(v['gaps'], 2))
                if key not in sseen:
                    rseeds.append(v)
                    sseen.add(key)
                if len(rseeds) >= args.ref_local:
                    break
            reference_local_stats = new_stats()
            tref = time.perf_counter()
            rref = []
            for st in rseeds:
                rr, info = polish(st, D0, args.maxiter, reference_local_stats)
                rref.append(rr)
            reference_time = time.perf_counter() - tref
            reference = max(ref_pool + rref, key=lambda x: x['score'])
            uniform_pool = []
            for delta in np.linspace(MIN_GAP, 1 / (K - 1), 401):
                q = cheap_eval(u_from_gaps(np.full(K - 1, delta)), D0, 4, True)
                if q:
                    uniform_pool.append(q)
            uniform = (
                max(uniform_pool, key=lambda x: x['score']) if uniform_pool else None
            )
            # exact-SDMA MMF optional reporting on final candidates, not used for selecting location
            for v in (
                before,
                winner,
                reference,
                uniform,
                control_first,
                uplink_first,
                pure_sobol,
            ):
                if v is None:
                    continue
                rate, q, it = dl_sdma_mmf_duality(H_of_u(v['u']))
                v['dl_sdma_frame'] = TAU_UNI * rate
                v['joint_sdma_frame'] = min(v['ul'], v['dl_sdma_frame'])
                v['sdma_iters'] = it
                v['audit'] = restricted_beam_audit(v, D0)
            # Tracking objective calls, qualitative rather than claiming precise runtime acceleration.
            record = {
                'K': K,
                'D0': D0,
                'scenario': 'M8_equal_range_S2_P40_UL0.5_MC0.15_uni0.35',
                'proposed': clean(winner),
                'pool_only': clean(before),
                'uplink_first': clean(uplink_first),
                'control_first': clean(control_first),
                'sobol_only': clean(pure_sobol),
                'uniform': clean(uniform),
                'reference_best_found': clean(reference),
                'proposed_pool_stats': stat,
                'no_spectral_pool_stats': no_stat,
                'source_counts': src,
                'proposed_local_stats': ls,
                'local_logs': logs,
                'local_elapsed': local_time,
                'reference_pool_stats': ref_stats,
                'reference_local_stats': reference_local_stats,
                'reference_local_elapsed': reference_time,
                'reference_pool_sample': args.reference_n,
                'proposed_pool_sample': args.n,
                'gap_to_reference_rzf': float(reference['score'] - winner['score']),
                'gap_to_reference_sdma_achievable': float(
                    reference['joint_sdma_frame'] - winner['joint_sdma_frame']
                ),
                'uniform_rzf_gap': (
                    float(winner['score'] - uniform['score']) if uniform else None
                ),
                'uniform_feasible_count': len(uniform_pool),
            }
            out.append(record)
            for label, v in [
                ('Proposed', winner),
                ('Sobol+structured', before),
                ('Uniform', uniform),
                ('Control-first', control_first),
                ('UL-first', uplink_first),
                ('Sobol-only', pure_sobol),
                ('Reference best-found', reference),
            ]:
                if v is None:
                    continue
                flat.append(
                    dict(
                        K=K,
                        D0=D0,
                        method=label,
                        F_RZF=v['score'],
                        F_SDMA_eval=v['joint_sdma_frame'],
                        UL=v['ul'],
                        DL_ZF=v['dl_zf'],
                        DL_RZF=v['dl_rzf_frame'],
                        DL_SDMA=v['dl_sdma_frame'],
                        MC=v['mc_frame'],
                        span=float(np.ptp(v['u'])),
                        min_gap=min(v['gaps']),
                        u=str(np.round(v['u'], 6).tolist()),
                    )
                )
            print(
                ' K',
                K,
                'D0',
                D0,
                'winner',
                np.round(winner['u'], 4),
                'RZF',
                round(winner['score'], 6),
                'SDMAeval',
                round(winner['joint_sdma_frame'], 6),
                'MC',
                round(winner['mc_frame'], 6),
                'REF',
                round(reference['score'], 6),
                'uniform',
                round(uniform['score'], 6) if uniform else None,
                flush=True,
            )
    (OUT / 'gate2_results.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float)
    )
    pd.DataFrame(flat).to_csv(OUT / 'gate2_summary.csv', index=False)
    print('ALL TESTS PASSED; wrote', OUT / 'gate2_results.json', flush=True)


if __name__ == '__main__':
    main()
