"""Redraw paper Figures 3 and 4 from saved experiment results.

Inputs: results/data/experiment_summary.csv (Table I rates/seeds), results/data/raw_matched_seed_records.json
(winning nonuniform positions), results/figures/archived/positions_K45.pdf (archived equal-gap
marker coordinates), and results/communication_budget_K5/summary.csv.
Run from any directory with the existing numpy/matplotlib/pypdf environment.
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'figures' / 'paper'
GRAY, BLUE, ORANGE = '#9298a2', '#3d729d', '#e6ad62'
plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }
)


def load_inputs():
    with open(ROOT / 'results' / 'data' / 'experiment_summary.csv', newline='') as f:
        rates = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    raw = json.loads(
        (ROOT / 'results' / 'data' / 'raw_matched_seed_records.json').read_text()
    )
    page = PdfReader(ROOT / 'results' / 'figures/archived/positions_K45.pdf').pages[0]
    stream = page.get_contents().get_data().decode('latin-1')
    rect = re.search(r'([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n', stream)
    left, _, width, _ = map(float, rect.groups())
    positions = {}
    for k, group_id in [(4, 0), (5, 2)]:
        # Inverse-transform original vector marker centers, not screenshot pixels.
        token = f'M{group_id}'
        group = re.search(
            rf'q\s+((?:1 0 0 1 [-\d.]+ [-\d.]+ cm /{token} Do\s*)+)Q', stream
        )
        offsets = re.findall(rf'1 0 0 1 ([-\d.]+) ([-\d.]+) cm /{token} Do', group[1])
        if len(offsets) != k:
            raise ValueError(f'Expected {k} archived equal-gap markers.')
        equal = (np.cumsum([float(x) for x, _ in offsets]) - left) / width - 0.5
        if not np.allclose(np.diff(equal), np.diff(equal)[0], atol=1e-11, rtol=0):
            raise ValueError('Archived baseline is not equally spaced.')
        summary = next(row for row in rates if row['K'] == k)
        record = next(r for r in raw[f'K{k}'] if r['seed'] == int(summary['seed']))
        if abs(record['score'] - summary['best_F']) > 1e-12:
            raise ValueError('Position record does not match the Table I winner.')
        nonuniform = record['u']
        if isinstance(nonuniform, str):
            nonuniform = json.loads(nonuniform)
        positions[k] = {'equal': equal, 'nonuniform': np.asarray(nonuniform)}
    with open(ROOT / 'results/communication_budget_K5/summary.csv', newline='') as f:
        budget = list(csv.DictReader(f))
    return rates, positions, budget


def spatial_mapping(u):
    z = np.full_like(u, 0.3)
    return np.column_stack((u, np.sqrt(1 - u**2 - z**2), z))


def figure_a(positions):
    fig = plt.figure(figsize=(3.47, 4.12))
    ax = fig.add_axes([0, 0.46, 1, 0.50], projection='3d')
    ax.set_proj_type('ortho')
    mapped = {}
    for name, color, marker in [('equal', GRAY, 's'), ('nonuniform', BLUE, 'o')]:
        xyz = spatial_mapping(positions[5][name])
        mapped[name] = xyz
        for point in xyz:
            ax.plot(
                [0, point[0]],
                [0, point[1]],
                [0, point[2]],
                color=color,
                alpha=0.24,
                lw=0.45,
            )
        ax.plot(*xyz.T, color=color, alpha=0.35, lw=0.65)
        ax.scatter(
            *xyz.T,
            color=color,
            marker=marker,
            s=23,
            edgecolors='white',
            linewidths=0.35,
            depthshade=False,
        )
        norms = np.linalg.norm(xyz, axis=1)
        if not np.allclose(norms, 1, atol=5e-15, rtol=0):
            raise ValueError('Schematic mapping is not unit distance.')
        if not np.allclose(xyz[:, 0] / norms, positions[5][name], atol=5e-15, rtol=0):
            raise ValueError('Direction cosine differs from recorded u.')
        print(f'A(a) {name}: max unit-range residual {np.max(abs(norms-1)):.3e}')
    ax.scatter([0], [0], [0], color='#142a3d', marker='^', s=26, depthshade=False)
    ax.text(-0.09, -0.045, 0.015, 'BS', fontsize=7.5, color='#142a3d')
    ax.quiver(
        0, 0, 0, 0.26, 0, 0, color='#142a3d', linewidth=0.85, arrow_length_ratio=0.17
    )
    ax.text(0.28, -0.035, 0.005, 'Array: +x', fontsize=7, color='#142a3d')
    ax.set(
        xlim=(-0.55, 0.55),
        ylim=(-0.05, 1.05),
        zlim=(-0.05, 0.40),
        xticks=[-0.5, 0, 0.5],
        yticks=[0, 0.5, 1],
        zticks=[0, 0.3],
        xlabel=r'$x$ (norm.)',
        ylabel=r'$y$ (norm.)',
        zlabel=r'$z$ (norm.)',
    )
    # Matching box lengths to data spans gives equal units on all three axes.
    ax.set_box_aspect((1.10, 1.10, 0.45), zoom=1.06)
    ax.view_init(elev=24, azim=-62)
    ax.tick_params(labelsize=7, pad=-1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.labelpad = -1
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((0.85, 0.85, 0.85, 0.5))
        axis._axinfo['grid'].update(color=(0.88, 0.88, 0.88, 0.5), linewidth=0.45)
    fig.legend(
        handles=[
            Line2D(
                [], [], ls='none', marker='s', color=GRAY, ms=4, label='Equal spacing'
            ),
            Line2D([], [], ls='none', marker='o', color=BLUE, ms=4, label='Nonuniform'),
        ],
        loc='upper center',
        bbox_to_anchor=(0.52, 1.005),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        handletextpad=0.4,
    )
    fig.text(0.50, 0.455, '(a) $K=5$', ha='center', fontsize=8)

    ax = fig.add_axes([0.16, 0.205, 0.68, 0.215])
    rows = [(4, 'equal'), (4, 'nonuniform'), (5, 'equal'), (5, 'nonuniform')]
    for y, (k, name) in zip([3, 2, 1, 0], rows):
        u = positions[k][name]
        color, marker = (GRAY, 's') if name == 'equal' else (BLUE, 'o')
        ax.plot([u.min(), u.max()], [y, y], color=color, alpha=0.25, lw=2)
        artist = ax.scatter(
            u,
            np.full(k, y),
            color=color,
            marker=marker,
            s=22,
            edgecolors='white',
            linewidth=0.35,
            zorder=3,
        )
        if k == 5:
            plotted = np.asarray(artist.get_offsets())[:, 0]
            if not np.array_equal(mapped[name][:, 0], plotted):
                raise ValueError('K=5 positions differ between A(a) and A(b).')
            print(
                f'A(a)/A(b) {name}: exact x/u match; u={np.array2string(u, precision=12)}'
            )
    ax.set(
        xlim=(-0.5, 0.5),
        ylim=(-0.5, 3.5),
        yticks=[2.5, 0.5],
        yticklabels=[r'$K=4$', r'$K=5$'],
        xticks=[-0.4, -0.2, 0, 0.2, 0.4],
        xlabel=r'Spatial frequency $u=\sin\theta$',
    )
    ax.tick_params(axis='y', length=0, labelsize=7)
    ax.tick_params(axis='x', labelsize=7)
    ax.axvline(0, color='#9e9e9e', lw=0.6, ls=':')
    ax.axhline(1.5, color='#e8e8e8', lw=0.5)
    ax.grid(axis='x', alpha=0.15)
    fig.text(0.50, 0.098, '(b)', ha='center', fontsize=8)
    bounds = matplotlib.transforms.Bbox.from_bounds(0, 0.34, 3.47, 3.78)
    fig.savefig(OUT / 'figure_A_scene_positions.pdf', bbox_inches=bounds)
    fig.savefig(OUT / 'figure_A_scene_positions.png', dpi=600, bbox_inches=bounds)
    plt.close(fig)


def figure_b(rates, budget):
    def values(key):
        return np.array([float(r[key]) if r[key] else np.nan for r in budget])

    fig = plt.figure(figsize=(7.16, 2.65))
    left = fig.add_axes([0.075, 0.29, 0.365, 0.49])
    right = fig.add_axes([0.605, 0.29, 0.375, 0.49])
    legend_style = dict(
        loc='lower center',
        bbox_to_anchor=(0.5, 1.035),
        ncol=2,
        frameon=False,
        fontsize=8,
        columnspacing=1.1,
        handlelength=1.45,
        handletextpad=0.5,
        borderaxespad=0,
        labelspacing=0.35,
    )
    x = np.arange(3)
    width = 0.25
    for key, shift, color in [
        ('uniform_F', -width, GRAY),
        ('best_F', 0, BLUE),
        ('joint_upper', width, ORANGE),
    ]:
        left.bar(x + shift, [r[key] for r in rates], width, color=color)
    left.scatter(
        x, [r['mean_F'] for r in rates], color='#142a3d', marker='D', s=15, zorder=4
    )
    left.set(
        xticks=x,
        xticklabels=[f'$K={int(r["K"])}$' for r in rates],
        ylim=(0, 0.86),
        yticks=np.arange(0, 1, 0.2),
        ylabel='Joint fair rate (bit/s/Hz)',
    )
    left.legend(
        handles=[
            Patch(facecolor=GRAY, label='Equal spacing'),
            Patch(facecolor=BLUE, label='Nonuniform'),
            Patch(facecolor=ORANGE, label='Upper bound'),
            Line2D(
                [], [], color='#142a3d', marker='D', ms=4, ls='none', label='Seed mean'
            ),
        ],
        **legend_style,
    )

    x = values('budget_ms')
    best, low = values('nonuniform_best_private_kbit'), values(
        'nonuniform_min_private_kbit'
    )
    right.plot(x, values('private_upper_bound_kbit'), '^:', color=ORANGE, ms=4, lw=1.1)
    right.fill_between(x, low, best, color=BLUE, alpha=0.22)
    right.errorbar(
        x,
        best,
        yerr=[best - low, np.zeros_like(best)],
        fmt='none',
        ecolor=BLUE,
        elinewidth=1,
        capsize=2,
        zorder=3,
    )
    right.plot(
        x, values('equal_gap_private_kbit'), 's-', color=GRAY, ms=4, lw=1.1, zorder=4
    )
    right.plot(x, best, 'o-', color=BLUE, ms=3.6, lw=1.1, zorder=5)
    right.axhline(5, color='#766679', ls='--', lw=0.9)
    right.text(
        15.1, 5.18, 'Demand', ha='right', va='bottom', color='#766679', fontsize=8
    )
    for label, value, text, color in [
        ('5.431', best[1], (9.3, 6.65), BLUE),
        ('4.137', values('equal_gap_private_kbit')[1], (10.25, 3.35), GRAY),
    ]:
        right.annotate(
            label,
            (10, value),
            xytext=text,
            color=color,
            fontsize=8,
            fontweight='normal',
            ha='right' if color == BLUE else 'left',
            arrowprops={'arrowstyle': '-', 'color': color, 'lw': 0.7},
        )
    right.set(
        xlim=(7.75, 15.3),
        ylim=(3, 12.5),
        xticks=x,
        xlabel=r'Communication budget $T_c$ (ms)',
        ylabel='Private payload (kbit)',
    )
    right.legend(
        handles=[
            Line2D([], [], color=GRAY, marker='s', ms=4, lw=1.1, label='Equal spacing'),
            Line2D([], [], color=BLUE, marker='o', ms=4, lw=1.1, label='Nonuniform'),
            Line2D(
                [],
                [],
                color=ORANGE,
                marker='^',
                ms=4,
                lw=1.1,
                ls=':',
                label='Upper bound',
            ),
        ],
        **legend_style,
    )
    for ax in (left, right):
        ax.tick_params(labelsize=8, width=0.7)
        ax.grid(axis='y', color='#e9ecf0', lw=0.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
    fig.text(0.2575, 0.035, r'(a) Fair rate ($D_0=0.60$)', ha='center', fontsize=8)
    fig.text(0.7925, 0.035, r'(b) Payload support ($K=5$)', ha='center', fontsize=8)
    fig.savefig(OUT / 'figure_B_rate_budget.pdf')
    fig.savefig(OUT / 'figure_B_rate_budget.png', dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--only-b', action='store_true', help='Leave figure A exports unchanged.'
    )
    args = parser.parse_args()
    rates, positions, budget = load_inputs()
    if not args.only_b:
        figure_a(positions)
    figure_b(rates, budget)
    print('Exported B: 7.16 x 2.65 in; PDF + 600 dpi PNG.')
