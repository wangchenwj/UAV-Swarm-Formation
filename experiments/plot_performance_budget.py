"""Rebuild earlier rate, position, and budget plots from saved results."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'figures' / 'archived'
EQUAL = '#9298a2'
SEARCH = '#3d729d'
UPPER = '#e6ad62'
plt.rcParams.update(
    {
        'font.size': 8,
        'axes.labelsize': 8,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'pdf.fonttype': 42,
        'font.family': 'DejaVu Sans',
    }
)

with open(ROOT / 'results' / 'data' / 'experiment_summary.csv', newline='') as f:
    main = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
with open(ROOT / 'results' / 'data' / 'raw_matched_seed_records.json') as f:
    records = json.load(f)

fig = plt.figure(figsize=(3.47, 3.36))
ax = fig.add_axes([0.17, 0.60, 0.815, 0.38])
x = np.arange(3)
width = 0.25
for key, shift, label, color in [
    ('uniform_F', -width, 'Equal spacing', EQUAL),
    ('best_F', 0, 'Nonuniform', SEARCH),
    ('joint_upper', width, 'Analytical upper bound', UPPER),
]:
    ax.bar(x + shift, [r[key] for r in main], width, color=color, label=label)
ax.scatter(
    x,
    [r['mean_F'] for r in main],
    marker='D',
    s=14,
    color='#142a3d',
    label='Five-seed mean',
    zorder=4,
)
ax.set(
    xticks=x,
    xticklabels=[f'$K={int(r["K"])}$' for r in main],
    ylim=(0, 1.07),
    yticks=np.arange(0, 1, 0.2),
    ylabel='Joint fair rate (bit/s/Hz)',
)
ax.grid(axis='y', alpha=0.2)
ax.set_axisbelow(True)
ax.legend(
    loc='upper left',
    fontsize=6.2,
    ncol=2,
    frameon=False,
    columnspacing=0.7,
    handlelength=1.5,
)
fig.text(0.575, 0.49, '(a)', fontsize=8.5, ha='center')

ax = fig.add_axes([0.335, 0.15, 0.65, 0.29])
# Spacings retained from the original positions_K45 vector figure; the
# inverse axis transform reproduces the archived equal-gap rates to 4e-13.
equal_gaps = {4: 0.15942077767083912, 5: 0.10493652403553543}
entries = []
for k in (4, 5):
    equal_u = (np.arange(k) - (k - 1) / 2) * equal_gaps[k]
    best = max(records[f'K{k}'], key=lambda r: r['score'])
    searched_u = json.loads(best['u']) if isinstance(best['u'], str) else best['u']
    entries.extend(
        [
            (f'$K={k}$, equal', equal_u, EQUAL, 's'),
            (f'$K={k}$, nonuniform', searched_u, SEARCH, 'o'),
        ]
    )
ys = [3.8, 2.8, 1.8, 0.8]
for y, (_, u, color, marker) in zip(ys, entries):
    ax.plot([min(u), max(u)], [y, y], color=color, lw=2.5, alpha=0.25)
    ax.scatter(
        u,
        [y] * len(u),
        c=color,
        marker=marker,
        s=23,
        edgecolors='white',
        linewidth=0.4,
        zorder=3,
    )
ax.axvline(0, lw=0.7, color='#9e9e9e', ls=':')
ax.set(
    xlim=(-0.5, 0.5),
    ylim=(0.25, 4.4),
    xlabel=r'Spatial frequency $u=\sin\theta$',
    yticks=ys,
    yticklabels=[r[0] for r in entries],
)
ax.tick_params(axis='y', length=0, labelsize=7)
ax.grid(axis='x', alpha=0.15)
fig.text(0.66, 0.013, '(b)', fontsize=8.5, ha='center')
fig.savefig(OUT / 'rate_positions_K345.pdf')
fig.savefig(OUT / 'rate_positions_K345.png', dpi=220)
plt.close(fig)

with open(ROOT / 'results/communication_budget_K5/summary.csv', newline='') as f:
    budget = list(csv.DictReader(f))


def values(key):
    return np.array([float(r[key]) if r[key] else np.nan for r in budget])


x = values('budget_ms')
fig, ax = plt.subplots(figsize=(3.47, 2.30))
ax.plot(
    x,
    values('private_upper_bound_kbit'),
    '^:',
    color=UPPER,
    ms=4,
    lw=1.1,
    label='Analytical upper bound',
    zorder=2,
)
ax.fill_between(
    x,
    values('nonuniform_min_private_kbit'),
    values('nonuniform_best_private_kbit'),
    color=SEARCH,
    alpha=0.22,
    label='Five-seed range',
    zorder=2,
)
best = values('nonuniform_best_private_kbit')
ax.errorbar(
    x,
    best,
    yerr=[best - values('nonuniform_min_private_kbit'), np.zeros_like(best)],
    fmt='none',
    ecolor=SEARCH,
    elinewidth=1,
    capsize=2,
    zorder=3,
)
ax.plot(
    x,
    values('equal_gap_private_kbit'),
    's-',
    color=EQUAL,
    ms=4,
    lw=1.2,
    label='Equal spacing',
    zorder=4,
)
ax.plot(
    x,
    values('nonuniform_best_private_kbit'),
    'o-',
    color=SEARCH,
    ms=3.5,
    lw=1.2,
    label='Nonuniform',
    zorder=5,
)
ax.axhline(5, color='#766679', ls='--', lw=0.9, label='Private demand: 5 kbit')
ax.annotate(
    '5.431',
    xy=(10, values('nonuniform_best_private_kbit')[1]),
    xytext=(10.2, 6.55),
    color=SEARCH,
    fontsize=7.5,
    arrowprops={'arrowstyle': '-', 'color': SEARCH, 'lw': 0.7},
)
ax.annotate(
    '4.137',
    xy=(10, values('equal_gap_private_kbit')[1]),
    xytext=(10.25, 3.55),
    color='#646973',
    fontsize=7.5,
    arrowprops={'arrowstyle': '-', 'color': EQUAL, 'lw': 0.7},
)
ax.annotate(
    '4.564',
    xy=(8, values('private_upper_bound_kbit')[0]),
    xytext=(8.12, 3.55),
    color='#96723b',
    fontsize=7,
    arrowprops={'arrowstyle': '-', 'color': UPPER, 'lw': 0.7},
)
ax.set(
    xlabel=r'Communication budget $T_c$ (ms)',
    ylabel='Private payload / UAV\nper direction (kbit)',
    xticks=x,
    xlim=(7.75, 15.25),
    ylim=(3, 12.5),
)
ax.grid(alpha=0.18)
handles, labels = ax.get_legend_handles_labels()
order = [2, 3, 0, 1, 4]
ax.legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    loc='upper left',
    fontsize=6.3,
    frameon=False,
    labelspacing=0.25,
    handlelength=1.7,
)
fig.subplots_adjust(left=0.175, right=0.985, bottom=0.195, top=0.975)
fig.savefig(OUT / 'communication_budget_K5.pdf')
fig.savefig(OUT / 'communication_budget_K5.png', dpi=220)
plt.close(fig)
