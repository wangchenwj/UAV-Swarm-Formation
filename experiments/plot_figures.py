"""Rebuild earlier rate, position, and load plots from the saved results."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.reproduce_fig3_fig4 import load_inputs

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / 'results' / 'figures' / 'archived' / 'reproduced'
DST.mkdir(exist_ok=True)
rates, positions, _ = load_inputs()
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
fig, ax = plt.subplots(figsize=(3.47, 2.36))
x_positions = np.arange(3)
bar_width = 0.25
for column, shift, label, color in [
    ('uniform_F', -bar_width, 'Equal spacing', '#c2c9d3'),
    ('best_F', 0, 'Verified search', '#3d729d'),
    ('joint_upper', bar_width, 'Analytical upper bound', '#e6ad62'),
]:
    ax.bar(
        x_positions + shift,
        [row[column] for row in rates],
        bar_width,
        label=label,
        color=color,
    )
ax.scatter(
    x_positions,
    [row['mean_F'] for row in rates],
    marker='D',
    s=15,
    color='#142a3d',
    label='Five-seed mean',
    zorder=4,
)
ax.set(
    xticks=x_positions,
    xticklabels=[f'$K={r["K"]}$' for r in rates],
    ylim=(0, 0.91),
    ylabel='Joint fair rate (bit/s/Hz)',
)
ax.grid(axis='y', alpha=0.22)
ax.set_axisbelow(True)
ax.legend(loc='upper right', fontsize=6.3, ncol=2, frameon=False)
fig.subplots_adjust(left=0.17, right=0.985, bottom=0.145, top=0.975)
fig.savefig(DST / 'rate_K345.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.47, 2.18))
ys = [3.8, 2.8, 1.8, 0.8]
entries = [
    ('$K=4$, equal', positions[4]['equal'], '#9298a2'),
    ('$K=4$, searched', positions[4]['nonuniform'], '#3778ae'),
    ('$K=5$, equal', positions[5]['equal'], '#9298a2'),
    ('$K=5$, searched', positions[5]['nonuniform'], '#bf7450'),
]
for y, (label, us, c) in zip(ys, entries):
    ax.plot([min(us), max(us)], [y, y], color=c, lw=3.1, alpha=0.2)
    ax.scatter(
        us, [y] * len(us), c=c, s=27, edgecolors='white', linewidth=0.45, zorder=3
    )
ax.axvline(0, lw=0.75, color='#9e9e9e', ls=':')
ax.set(
    xlim=(-0.5, 0.5),
    ylim=(0.25, 4.4),
    xlabel=r'Spatial frequency $u=\sin\theta$',
    yticks=ys,
    yticklabels=[t[0] for t in entries],
)
ax.tick_params(axis='y', length=0)
ax.grid(axis='x', alpha=0.15)
fig.subplots_adjust(left=0.335, right=0.99, bottom=0.24, top=0.98)
fig.savefig(DST / 'positions_K45.pdf')
plt.close(fig)

load_sweep = pd.read_csv(ROOT / 'results' / 'data' / 'load_sweep_K345.csv')
fig, axs = plt.subplots(1, 3, figsize=(7.07, 2.08), sharey=True, sharex=True)
for K, ax in zip([3, 4, 5], axs):
    fleet_results = load_sweep[load_sweep.K == K].sort_values('D0')
    ax.plot(
        fleet_results.D0,
        fleet_results.upper,
        color='#2d5e89',
        lw=1.7,
        label='Joint upper bound',
    )
    ax.plot(
        fleet_results.D0,
        fleet_results.best_F,
        color='#d2804d',
        marker='o',
        markersize=2.65,
        lw=1.5,
        label='Verified feasible',
    )
    ax.axvline(
        0.15 * np.log2(1 + 40 / K),
        color='#549879',
        ls=':',
        lw=0.85,
        label='Orthogonal limit',
    )
    ax.set_title(f'$K={K}$')
    ax.set(xlim=(0.493, 0.655), ylim=(0.27, 0.85), xticks=[0.50, 0.55, 0.60, 0.65])
    ax.grid(alpha=0.16)
axs[0].set_ylabel('Joint fair rate (bit/s/Hz)')
fig.supxlabel(r'Multicast demand $D_0$ (bit/s/Hz per frame)', y=0.028, fontsize=8)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc='upper center',
    ncol=3,
    bbox_to_anchor=(0.5, 1.04),
    frameon=False,
    fontsize=7.3,
)
fig.subplots_adjust(left=0.078, right=0.985, bottom=0.255, top=0.785, wspace=0.13)
fig.savefig(DST / 'load_K345_equalbudget.pdf', bbox_inches='tight', pad_inches=0.02)
plt.close(fig)
print('Figures rebuilt in', DST)
