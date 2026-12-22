"""Map the Table-I-budget load sweep to illustrative per-round payload budgets."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Illustrative scaling at the original fixed SNRs, not measured application loads.
W = 1e6
TC = 10e-3
SCALE_KBIT = W * TC / 1000
PRIVATE_DEMAND_KBIT = 5.0


def main():
    with (ROOT / 'results' / 'data' / 'load_sweep_K345.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))

    plt.rcParams.update(
        {
            'font.size': 8.2,
            'axes.labelsize': 8,
            'axes.titlesize': 8.5,
            'xtick.labelsize': 7.4,
            'ytick.labelsize': 7.4,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
            'font.family': 'DejaVu Sans',
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.07, 2.15), sharex=True, sharey=True)
    for k, ax in zip((3, 4, 5), axes):
        group = sorted(
            (r for r in rows if int(r['K']) == k), key=lambda r: float(r['D0'])
        )
        common = [SCALE_KBIT * float(r['D0']) for r in group]
        ax.plot(
            common,
            [SCALE_KBIT * float(r['upper']) for r in group],
            color='#2d5e89',
            lw=1.7,
            label='Payload upper bound',
        )
        ax.plot(
            common,
            [SCALE_KBIT * float(r['best_F']) for r in group],
            color='#d2804d',
            marker='o',
            markersize=2.65,
            lw=1.5,
            label='Best feasible (five seeds)',
        )
        if k == 5:
            focal = next(r for r in group if abs(float(r['D0']) - 0.60) < 1e-10)
            payload = SCALE_KBIT * float(focal['best_F'])
            ax.annotate(
                f'{payload:.3f}',
                xy=(6, payload),
                xytext=(5.65, payload + 0.8),
                fontsize=7.2,
                color='#a85d30',
                arrowprops={'arrowstyle': '-', 'color': '#a85d30', 'lw': 0.6},
            )
        ax.axvline(
            SCALE_KBIT * 0.15 * np.log2(1 + 40 / k),
            color='#549879',
            ls=':',
            lw=0.95,
            label='Orthogonal limit',
        )
        ax.axhline(
            PRIVATE_DEMAND_KBIT,
            color='#6d626d',
            ls='--',
            lw=0.9,
            label='Private demand: 5 kbit',
        )
        ax.set(
            title=f'$K={k}$',
            xlim=(4.93, 6.55),
            ylim=(2.7, 8.5),
            xticks=(5, 5.5, 6, 6.5),
        )
        ax.grid(alpha=0.16)
    axes[0].set_ylabel('Private payload / UAV / direction (kbit)', y=0.57)
    fig.supxlabel(r'Common update $B_0$ (kbit / round)', y=0.018, fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc='upper center',
        ncol=2,
        bbox_to_anchor=(0.54, 1.03),
        frameon=False,
        fontsize=7.1,
    )
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.25, top=0.72, wspace=0.13)
    fig.savefig(
        ROOT / 'results' / 'figures' / 'paper' / 'payload_round_K345.pdf',
        bbox_inches='tight',
        pad_inches=0.02,
    )
    plt.close(fig)


if __name__ == '__main__':
    main()
