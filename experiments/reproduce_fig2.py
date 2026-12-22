"""Trace the first-seed formation search and reproduce Figure 2."""

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src import channel_model as model
from src import formation_search as search
from src import multicast_beamforming as multicast
from src import rzf_precoding as precoding
from src import spectral_bound as bounds

D0 = 0.60
BUDGET = 4096
LOCAL_STARTS = 4
MAXITER = 80
SEEDS = {3: 20271303, 4: 20271404, 5: 20271505}  # representative fixed seeds


def best_feasible_trace(K, seed):
    rows = []
    best = -1e100
    count = 0
    pool = []
    # outer scan
    for u in search.sobol_formations(K, BUDGET, seed):
        count += 1
        x = search.cheap_eval(u, D0)
        if x is not None:
            pool.append(x)
            best = max(best, x['score'])
        rows.append(
            {
                'evaluation': count,
                'best': (best if best > -1e50 else None),
                'phase': 'candidate-scan',
                'accepted': x is not None,
            }
        )
    # select distinct starts
    pool.sort(key=lambda r: -r['score'])
    starts = []
    for r in pool:
        if all(
            np.max(np.abs(np.asarray(r['gaps']) - np.asarray(s['gaps']))) > 0.025
            for s in starts
        ):
            starts.append(r)
            if len(starts) >= LOCAL_STARTS:
                break
    transition = count
    # instrument scipy minimize inside the formation search
    old_minimize = search.minimize
    start_beam = {'b': None}

    def traced_minimize(fun, x0, **kwargs):
        orig_constraints = kwargs.get('constraints')
        if not isinstance(orig_constraints, (dict, list)):
            return old_minimize(fun, x0, **kwargs)
        last = {'key': None}

        def tracked_fun(x):
            nonlocal count, best
            gaps = np.asarray(x[: K - 1], dtype=float)
            key = tuple(np.round(gaps, 12))
            if key != last['key']:
                last['key'] = key
                count += 1
                valid = bool(
                    np.min(gaps) >= model.MIN_GAP - 1e-9
                    and np.sum(gaps) <= model.FREQ_SPAN + 1e-9
                )
                if valid:
                    try:
                        G = model.gram(model.u_from_gaps(gaps))
                        mc = float(
                            np.min(multicast.mc_gain_from_phase(G, start_beam['b']))
                        )
                        valid = bool(
                            mc >= bounds.control_gain(D0 + search.MC_MARGIN_BPS) - 1e-9
                        )
                        if valid:
                            ul = float(np.min(model.ul_subsets_from_gram(G)))
                            dl, _ = precoding.rzf_mmf_from_gram(G)
                            val = min(ul, dl)
                            best = max(best, float(val))
                    except Exception:
                        valid = False
                rows.append(
                    {
                        'evaluation': count,
                        'best': (best if best > -1e50 else None),
                        'phase': 'local-refinement',
                        'accepted': valid,
                    }
                )
            return fun(x)

        return old_minimize(tracked_fun, x0, **kwargs)

    search.minimize = traced_minimize
    try:
        for s in starts:
            start_beam['b'] = s['beam_complex']
            sol, info = search.polish(s, D0, maxiter=MAXITER)
            if sol['score'] > best + 1e-10:
                best = sol['score']
                count += 1
                rows.append(
                    {
                        'evaluation': count,
                        'best': best,
                        'phase': 'accepted-final',
                        'accepted': True,
                    }
                )
    finally:
        search.minimize = old_minimize
    return {
        'K': K,
        'seed': seed,
        'budget': BUDGET,
        'local_starts': LOCAL_STARTS,
        'maxiter': MAXITER,
        'transition': transition,
        'final_best': best,
        'trace': rows,
    }


def main():
    outdir = Path(__file__).resolve().parents[1]
    figdir = outdir / 'results' / 'figures' / 'paper'
    results = {}
    for K, seed in SEEDS.items():
        results[K] = best_feasible_trace(K, seed)
    with open(outdir / 'results' / 'data' / 'convergence_K345.json', 'w') as f:
        json.dump(results, f, indent=2)

    plt.rcParams.update(
        {
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
            'font.size': 9,
            'axes.titlesize': 10,
            'axes.labelsize': 9,
            'legend.fontsize': 8,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.55), sharey=False)
    for ax, K in zip(axes, [3, 4, 5]):
        rec = results[K]
        xs = []
        ys = []
        for row in rec['trace']:
            if row['best'] is not None:
                xs.append(row['evaluation'])
                ys.append(row['best'])
        ax.step(xs, ys, where='post', linewidth=1.8)
        ax.axvline(rec['transition'], linestyle='--', linewidth=1.0)
        ax.text(0.04, 0.92, rf'$K={K}$', transform=ax.transAxes, fontsize=10)
        ax.text(
            0.60,
            0.06,
            f'Final {rec["final_best"]:.4f}',
            transform=ax.transAxes,
            fontsize=8,
        )
        ax.set_xlabel('Evaluated formations')
        if K == 3:
            ax.set_ylabel('Best feasible fair rate')
        ax.grid(True, linewidth=0.4, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        # padded y-limits for each panel
        ymin = min(ys)
        ymax = max(ys)
        pad = max(0.02, 0.08 * (ymax - ymin if ymax > ymin else 0.05))
        ax.set_ylim(max(0, ymin - pad), ymax + pad)
    handles = [
        plt.Line2D([0], [0], color=axes[0].lines[0].get_color(), lw=1.8),
        plt.Line2D(
            [0], [0], color=axes[0].lines[1].get_color(), lw=1.0, linestyle='--'
        ),
    ]
    labels = ['Incumbent', 'Local refinement starts']
    fig.legend(
        handles,
        labels,
        loc='lower center',
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(figdir / 'convergence_K345.pdf', bbox_inches='tight')
    fig.savefig(figdir / 'convergence_K345.png', dpi=200, bbox_inches='tight')
    print('saved', figdir / 'convergence_K345.pdf')


if __name__ == '__main__':
    main()
