"""Where are the gaps in the usable cadences?

Usage:
    python scripts/gap_survey.py 100100827
"""
from __future__ import annotations

import argparse

import numpy as np

from transitlens.data import mast
from transitlens.preprocess.load import load_sector

CADENCE_DAYS = 120 / 86400
LONG_GAP_DAYS = 0.1  # gaps longer than this are treated as "long" (about 2.4 hours)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int, help="TIC ID of a star already downloaded")
    args = parser.parse_args()

    for path in mast.local_files(args.tic_id):
        curve, _ = load_sector(path)
        step = np.diff(curve.time)
        short = (step > 1.5 * CADENCE_DAYS) & (step <= LONG_GAP_DAYS)
        long_idx = np.where(step > LONG_GAP_DAYS)[0]
        longest = ", ".join(
            f"{step[i]:.2f} d at BTJD {curve.time[i]:.1f}" for i in long_idx
        )
        print(
            f"sector {curve.sector:3d}: {len(curve):6d} cadences | "
            f"{short.sum():4d} short gaps | {len(long_idx):2d} long gaps: {longest}"
        )


if __name__ == "__main__":
    main()