"""Print the screening counts reported in Table II as CSV."""

import csv
import sys
from pathlib import Path

SWEEP_CSV = Path(__file__).resolve().parents[1] / 'results/data/load_sweep_K345.csv'
COLUMNS = ('K', 'rejected_spectral', 'beam_unresolved', 'feasible_count')


def main():
    with SWEEP_CSV.open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if float(row['D0']) == 0.60]

    writer = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction='ignore', lineterminator='\n'
    )
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
