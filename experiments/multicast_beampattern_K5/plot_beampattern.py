"""Plot archived K=5, D0=.60 multicast designs without rerunning optimization.

The equal-gap raw u/v record is unavailable. Its u is recovered from the
original vector position figure, and its phase template is reconstructed by
the original deterministic bank evaluator. Its original high-precision
multicast rate is unavailable; only the Table I fair rate can be cross-checked.
The nonuniform design uses the original Table I u and the saved phase template
from the matched load-sweep reproduction, checked against the original rate.
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pypdf import PdfReader

from src import channel_model as model
from src import formation_search as search
from src import multicast_beamforming as multicast

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'multicast_beampattern_K5'

D0 = 0.60
Z = (2 ** (D0 / model.TAU_MC) - 1) / model.P


def archived_equal_positions():
    """Inverse-transform the five baseline marker centers in the original PDF."""
    page = PdfReader(ROOT / 'results/figures/archived/positions_K45.pdf').pages[0]
    stream = page.get_contents().get_data().decode('latin-1')
    rect = re.search(r'([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n', stream)
    left, _, width, _ = map(float, rect.groups())
    # M2 is the third marker group: K=4 equal/search, K=5 equal/search.
    group = re.search(r'q\s+((?:1 0 0 1 [-\d.]+ [-\d.]+ cm /M2 Do\s*)+)Q', stream)
    offsets = re.findall(r'1 0 0 1 ([-\d.]+) ([-\d.]+) cm /M2 Do', group[1])
    if len(offsets) != 5:
        raise ValueError('Expected five archived K=5 equal-gap markers.')
    centers = np.cumsum([float(x) for x, _ in offsets])
    u = (centers - left) / width - 0.5
    if not np.allclose(np.diff(u), np.diff(u)[0], atol=1e-11, rtol=0):
        raise ValueError('Archived marker positions are not equally spaced.')
    return u


def load_designs():
    with open(ROOT / 'results' / 'data' / 'experiment_summary.csv', newline='') as f:
        table = next(r for r in csv.DictReader(f) if int(r['K']) == 5)
    raw = json.loads(
        (ROOT / 'results' / 'data' / 'raw_matched_seed_records.json').read_text()
    )
    original = next(r for r in raw['K5'] if r['seed'] == int(table['seed']))
    sweep = json.loads((ROOT / 'results' / 'data' / 'load_sweep_K345.json').read_text())
    load = next(r for r in sweep if r['K'] == 5 and r['D0'] == D0)
    saved = next(r['best'] for r in load['runs'] if r['seed'] == original['seed'])
    if not np.allclose(saved['u'], original['u'], atol=1e-8, rtol=0):
        raise ValueError('Saved phase template belongs to a different formation.')

    equal_u = archived_equal_positions()
    equal_h = model.H_of_u(equal_u)
    # Original finite-bank evaluation only; no continuous beam/formation search.
    _, equal_b, _ = multicast.best_beam(equal_h.conj().T @ equal_h)
    equal_record = search.cheap_eval(equal_u, D0)
    fair_error = equal_record['score'] - float(table['uniform_F'])
    if abs(fair_error) > 1e-10:
        raise ValueError('Recovered baseline does not reproduce Table I.')
    print(f'Equal-gap Table I fair-rate difference: {fair_error:.3e}')

    phases = np.asarray(saved['beam_phases'])
    nonuniform_b = phases[:, 0] + 1j * phases[:, 1]
    if abs(original['score'] - float(table['best_F'])) > 1e-12:
        raise ValueError('Nonuniform record is not the Table I winner.')
    return [
        ('(a) Equal spacing', equal_u, equal_b, None),
        ('(b) Nonuniform', np.asarray(original['u']), nonuniform_b, original['mc']),
    ]


def main():
    designs = load_designs()
    grid = np.linspace(-0.5, 0.5, 5001)
    # H_of_u uses h_m(u)=exp(j*pi*(m-(M-1)/2)*u)/sqrt(M), exactly as in (1).
    scan_h = model.H_of_u(grid)
    evaluated = []
    for title, u, b, original_mc in designs:
        h = model.H_of_u(u)
        v = h @ b
        v /= np.linalg.norm(v)
        gains = np.abs(h.conj().T @ v) ** 2
        pattern = np.abs(scan_h.conj().T @ v) ** 2
        rate = model.TAU_MC * np.log2(1 + model.P * gains.min())
        if not np.all(gains >= Z):
            raise ValueError(f'{title}: a user is below the multicast threshold.')
        if abs(np.vdot(v, v).real - 1) > 1e-12:
            raise ValueError('Multicast beam is not unit norm.')
        if original_mc is not None and abs(rate - original_mc) > 1e-12:
            raise ValueError('Recovered multicast rate differs from the original.')
        print(
            f'\n{title}: z={Z:.12f}, min gain={gains.min():.12f}, '
            f'R_MC={rate:.12f} bit/s/Hz per frame'
        )
        print('user,u,gain,gain_minus_z,threshold_met')
        for k, (position, gain) in enumerate(zip(u, gains), 1):
            print(f'{k},{position:.12f},{gain:.12f},{gain-Z:.12e},{gain >= Z}')
        if original_mc is None:
            print(
                'Original baseline multicast-rate record unavailable; '
                'verified against D0 and Table I fair rate only.'
            )
        else:
            print(f'Original multicast-rate difference: {rate-original_mc:.3e}')
        evaluated.append((title, u, gains, pattern, rate))

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 9,
            'axes.labelsize': 9,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.30, top=0.86, wspace=0.16)
    ymax = np.ceil(max(r[3].max() for r in evaluated) / 0.05) * 0.05 + 0.05
    for ax, (title, u, gains, pattern, rate) in zip(axes, evaluated):
        ax.plot(grid, pattern, color='#3d729d', lw=1.6)
        ax.axhline(Z, color='#69616d', ls='--', lw=1)
        ax.scatter(u, gains, s=24, color='#142a3d', zorder=4)
        weakest = np.isclose(gains, gains.min(), atol=1e-9, rtol=0)
        ax.scatter(
            u[weakest],
            gains[weakest],
            s=63,
            facecolors='none',
            edgecolors='#ba703b',
            linewidths=1.1,
            zorder=5,
        )
        for k, (position, gain) in enumerate(zip(u, gains), 1):
            ax.annotate(
                f'{k}',
                (position, gain),
                xytext=(0, 8),
                textcoords='offset points',
                ha='center',
                fontsize=8,
            )
        center_x = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(
            center_x,
            0.15,
            f'$g_{{\\min}}={gains.min():.9f}$\n'
            f'$R_{{\\mathrm{{MC}}}}={rate:.9f}$ bit/s/Hz/frame',
            va='top',
            ha='center',
            fontsize=8.2,
        )
        ax.set(
            title=title,
            xlim=(-0.5, 0.5),
            ylim=(0, ymax),
            xticks=np.linspace(-0.5, 0.5, 5),
            xlabel=r'Spatial frequency $u$',
        )
        ax.grid(alpha=0.17)
    axes[0].set_ylabel(r'Normalized-channel gain $|\mathbf{h}(u)^H\mathbf{v}|^2$')
    handles = [
        Line2D([], [], color='#3d729d', lw=1.6, label='Multicast gain'),
        Line2D(
            [],
            [],
            color='#142a3d',
            marker='o',
            ls='none',
            ms=4,
            label='UAV positions (1--5)',
        ),
        Line2D(
            [],
            [],
            color='#ba703b',
            marker='o',
            markerfacecolor='none',
            ls='none',
            ms=6,
            label='Weakest user(s)',
        ),
        Line2D([], [], color='#69616d', ls='--', lw=1, label=r'Threshold $z=0.375$'),
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.52, 0.995),
        ncol=4,
        frameon=False,
        fontsize=7.7,
        columnspacing=1,
        handlelength=1.6,
    )
    fig.text(
        0.08,
        0.055,
        'Left: u recovered from archived vector figure; beam restored with the original QPSK bank.',
        fontsize=7.2,
    )
    fig.text(
        0.08,
        0.018,
        'Right: original Table I u and saved phase template. No formation or beam refinement.',
        fontsize=7.2,
    )
    fig.savefig(OUT / 'multicast_beampattern_K5_D060.pdf')
    fig.savefig(OUT / 'multicast_beampattern_K5_D060.png', dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    main()
