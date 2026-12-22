"""Fixed-payload radio-budget experiment; does not edit manuscript artifacts."""

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from src import channel_model as model
from src import formation_search as search
from src import spectral_bound as bounds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'communication_budget_K5'

K = 5
W = 1e6
COMMON_BITS = 6000
PRIVATE_BITS = 5000
BUDGETS_MS = (8, 10, 12, 15)
SEEDS = [20271000 + K * 101 + 17 * i for i in range(5)]
N = 4096
LOCAL_STARTS = 4
MAXITER = 80


def nonuniform_search(d0, seed):
    pool = []
    for u in search.sobol_formations(K, N, seed):
        value = search.cheap_eval(u, d0)
        if value is not None:
            pool.append(value)
    pool.sort(key=lambda value: -value['score'])
    starts = []
    for value in pool:
        if all(
            np.max(np.abs(np.asarray(value['gaps']) - np.asarray(s['gaps']))) > 0.025
            for s in starts
        ):
            starts.append(value)
            if len(starts) == LOCAL_STARTS:
                break
    candidates = pool[:1] + [search.polish(s, d0, maxiter=MAXITER)[0] for s in starts]
    return max(candidates, key=lambda value: value['score']) if candidates else None


def equal_gap_search(d0):
    # Match the total outer candidate count of the five nonuniform runs.
    deltas = np.linspace(model.MIN_GAP, model.FREQ_SPAN / (K - 1), N * len(SEEDS))
    pool = []
    for delta in deltas:
        value = search.cheap_eval(model.u_from_gaps(np.full(K - 1, delta)), d0)
        if value is not None:
            pool.append(value)
    pool.sort(key=lambda value: -value['score'])
    starts = []
    for value in pool:
        if all(abs(value['gaps'][0] - s['gaps'][0]) > 0.0025 for s in starts):
            starts.append(value)
            if len(starts) == LOCAL_STARTS:
                break
    candidates = pool[:1]
    for start in starts:
        delta = start['gaps'][0]

        def objective(x):
            value = search.cheap_eval(model.u_from_gaps(np.full(K - 1, x)), d0)
            return -value['score'] if value is not None else 1.0

        result = minimize_scalar(
            objective,
            method='bounded',
            bounds=(
                max(model.MIN_GAP, delta - 0.0025),
                min(model.FREQ_SPAN / (K - 1), delta + 0.0025),
            ),
            options={'xatol': 1e-13, 'maxiter': MAXITER},
        )
        refined = search.cheap_eval(model.u_from_gaps(np.full(K - 1, result.x)), d0)
        if refined is not None:
            candidates.append(refined)
    return max(candidates, key=lambda value: value['score']) if candidates else None


def audit_record(value, d0, seconds):
    if value is None:
        return {'best': None, 'audit': None, 'status': 'search_unresolved'}
    audit = search.restricted_beam_audit(value, d0)
    assert audit['mc_frame'] >= d0 - 1e-8
    record = {
        'best': search.clean(value),
        'audit': audit,
        'supported_private_kbit': W * seconds * audit['joint'] / 1000,
        'supported_common_kbit': W * seconds * audit['mc_frame'] / 1000,
        'uplink_private_kbit': W * seconds * audit['ul_frame'] / 1000,
        'downlink_private_kbit': W * seconds * audit['dl_rzf_frame'] / 1000,
    }
    record['all_payload_constraints_met'] = bool(
        record['supported_common_kbit'] >= COMMON_BITS / 1000 - 1e-7
        and record['uplink_private_kbit'] >= PRIVATE_BITS / 1000 - 1e-7
        and record['downlink_private_kbit'] >= PRIVATE_BITS / 1000 - 1e-7
    )
    record['status'] = 'verified_feasible_design'
    return record


def plot_results(summary):
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(7.2, 4.25))
    x = [r['budget_ms'] for r in summary]
    ax.plot(
        x,
        [
            (
                r['equal_gap_private_kbit']
                if r['equal_gap_private_kbit'] is not None
                else np.nan
            )
            for r in summary
        ],
        's-',
        color='#56738c',
        label='Equal spacing: best found',
    )
    ax.plot(
        x,
        [
            (
                r['nonuniform_best_private_kbit']
                if r['nonuniform_best_private_kbit'] is not None
                else np.nan
            )
            for r in summary
        ],
        'o-',
        color='#cf713b',
        label='Nonuniform: best of five seeds',
    )
    ax.fill_between(
        x,
        [
            (
                r['nonuniform_min_private_kbit']
                if r['nonuniform_min_private_kbit'] is not None
                else np.nan
            )
            for r in summary
        ],
        [
            (
                r['nonuniform_best_private_kbit']
                if r['nonuniform_best_private_kbit'] is not None
                else np.nan
            )
            for r in summary
        ],
        color='#cf713b',
        alpha=0.12,
        label='Nonuniform: seed range',
    )
    ax.plot(
        x,
        [r['private_upper_bound_kbit'] for r in summary],
        '^:',
        color='#8a8a8a',
        label='Analytical upper bound',
    )
    ax.axhline(
        PRIVATE_BITS / 1000, color='#766679', ls='--', label='Private demand: 5 kbit'
    )
    for row in summary:
        if row['private_upper_bound_kbit'] < PRIVATE_BITS / 1000:
            ax.annotate(
                'Upper bound\nbelow demand',
                xy=(row['budget_ms'], row['private_upper_bound_kbit']),
                xytext=(row['budget_ms'] + 0.15, 5.8),
                fontsize=8.5,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5},
                arrowprops={'arrowstyle': '->', 'color': '#888888', 'lw': 0.7},
            )
    ax.set(
        xlabel='Communication time budget (ms)',
        ylabel='Private payload / UAV / direction (kbit)',
        xticks=BUDGETS_MS,
        title='K = 5, bandwidth = 1 MHz, common update = 6 kbit',
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'payload_vs_budget.png', dpi=220)
    fig.savefig(OUT / 'payload_vs_budget.svg')
    plt.close(fig)


def main():
    details = []
    summary = []
    for budget_ms in BUDGETS_MS:
        start = time.perf_counter()
        seconds = budget_ms / 1000
        d0 = COMMON_BITS / (W * seconds)
        required_f = PRIVATE_BITS / (W * seconds)
        equal = audit_record(equal_gap_search(d0), d0, seconds)
        runs = []
        for seed in SEEDS:
            result = audit_record(nonuniform_search(d0, seed), d0, seconds)
            runs.append({'seed': seed, **result})
        verified = [r for r in runs if r['best'] is not None]
        best = (
            max(verified, key=lambda r: r['supported_private_kbit'])
            if verified
            else None
        )
        scores = [r['supported_private_kbit'] for r in verified]
        upper_f = min(
            model.TAU_UL / K * bounds.uplink_sum_rate_bound(K, d0),
            model.TAU_UNI * np.log2(1 + model.P / K),
        )
        row = {
            'budget_ms': budget_ms,
            'D0': d0,
            'required_private_F': required_f,
            'equal_gap_private_kbit': equal.get('supported_private_kbit'),
            'equal_gap_all_met': equal.get('all_payload_constraints_met', False),
            'nonuniform_best_private_kbit': (
                best['supported_private_kbit'] if best else None
            ),
            'nonuniform_mean_private_kbit': float(np.mean(scores)) if scores else None,
            'nonuniform_min_private_kbit': min(scores) if scores else None,
            'nonuniform_sd_private_kbit': (
                float(np.std(scores, ddof=1)) if len(scores) > 1 else None
            ),
            'nonuniform_seeds_all_met': sum(
                r.get('all_payload_constraints_met', False) for r in runs
            ),
            'nonuniform_resolved_seeds': len(verified),
            'private_upper_bound_kbit': W * seconds * upper_f / 1000,
            'orthogonal_common_limit_kbit': W
            * seconds
            * model.TAU_MC
            * np.log2(1 + model.P / K)
            / 1000,
            'elapsed_seconds': time.perf_counter() - start,
        }
        summary.append(row)
        details.append(
            {
                'budget_ms': budget_ms,
                'D0': d0,
                'equal_gap': equal,
                'nonuniform_runs': runs,
            }
        )
        print(json.dumps(row), flush=True)

    metadata = {
        'K': K,
        'M': model.M,
        'bandwidth_hz': W,
        'common_bits': COMMON_BITS,
        'private_bits_per_uav_per_direction': PRIVATE_BITS,
        'active_slot_uplink_snr': model.S,
        'active_slot_downlink_power_to_noise': model.P,
        'slot_fractions': [model.TAU_UL, model.TAU_MC, model.TAU_UNI],
        'minimum_gap': model.MIN_GAP,
        'nonuniform_seeds': SEEDS,
        'candidates_per_seed': N,
        'local_starts_per_seed': LOCAL_STARTS,
        'local_maxiter': MAXITER,
        'equal_gap_grid_points': N * len(SEEDS),
        'equal_gap_local_starts': LOCAL_STARTS,
        'interpretation': 'Ideal radio payload delivery with fixed active-slot powers and time fractions; no downstream task-success experiment.',
    }
    (OUT / 'results.json').write_text(
        json.dumps({'settings': metadata, 'runs': details}, indent=2), encoding='utf-8'
    )
    with (OUT / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    plot_results(summary)


if __name__ == '__main__':
    main()
