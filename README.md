# Orthogonal or Not? UAV Swarm Formation Design for Embodied Edge Collaboration

Code and simulation results for the ISCAS 2027 paper. [Read the paper (PDF)](paper/ISCAS-2027.pdf).

The experiments study how UAV formation geometry affects the delivery of a common downlink update and private uplink and downlink payloads. At a 10 ms radio budget and 1 MHz bandwidth, the equal-spacing baseline supports 4.137 kbit per UAV per direction, below the 5 kbit demand. All five nonuniform search runs meet both the 5 kbit private demand and the 6 kbit common demand. The best run supports 5.431 kbit per UAV per direction. [Saved budget results](results/communication_budget_K5/summary.csv).

## Repository layout

```text
src/
    channel_model.py           Array geometry and uplink MAC rates
    multicast_beamforming.py   Deterministic phase bank and multicast gains
    rzf_precoding.py           Regularized zero-forcing and fair power allocation
    spectral_bound.py          Multicast screening and uplink rate bound
    formation_search.py        Candidate generation, SLSQP refinement, and audits
experiments/                   Figure and table reproduction commands
results/
    data/                      Archived tables, seed records, sweeps, and traces
    figures/                   Paper figures and earlier plots
    communication_budget_K5/   Budget sweep outputs
    multicast_beampattern_K5/   Beampattern plots
paper/                         ISCAS 2027 paper PDF
```

## Setup

Run from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
```

## Reproduce the figures and tables

For a quick run, draw the figures from the saved results and print the screening counts.

```sh
python -B -m experiments.reproduce_fig1
python -B -m experiments.reproduce_fig3_fig4
python -B -m experiments.reproduce_table2
```

| Result | Command | Output |
| --- | --- | --- |
| Figure 1, common-load curves | `python -B -m experiments.reproduce_fig1` | `results/figures/paper/payload_round_K345.pdf` |
| Figure 2, first-seed search traces | `python -B -m experiments.reproduce_fig2` | Convergence JSON and plots |
| Figures 3 and 4, geometry, rates, and communication budget | `python -B -m experiments.reproduce_fig3_fig4` | Combined plots in `results/figures/paper/` |
| Table I, five-seed nonuniform search | `python -B -m experiments.reproduce_table1` | `results/data/recomputed_matched_K345.json` |
| Table II, screening counts at common load 0.60 | `python -B -m experiments.reproduce_table2` | CSV on standard output |

To recompute the underlying data for Figure 1 and Table II, run `python -B -m experiments.run_load_sweep` before the corresponding commands. To recompute the four radio budgets used in Figure 4b, run `python -B -m experiments.communication_budget_K5.run_experiment`. These searches can take several minutes and replace the corresponding saved results.

The Table I [summary CSV](results/data/experiment_summary.csv) includes the archived equal-spacing baselines. The budget command recomputes the equal-spacing baseline for the five-UAV case. The differential-evolution ablation is reported in the paper, with no standalone runner in the release.

The supplementary beampattern uses `python -B -m experiments.multicast_beampattern_K5.plot_beampattern`. Earlier plots can be redrawn with `python -B -m experiments.plot_figures` and `python -B -m experiments.plot_performance_budget`.

## License

The simulation code is licensed under the [MIT License](LICENSE). The [paper PDF](paper/ISCAS-2027.pdf) retains its original copyright and publication terms.
