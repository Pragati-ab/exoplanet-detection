"""Run the whole preprocessing chain for a star and print where every cadence went.

Usage:
    python scripts/run_pipeline.py 100100827
    python scripts/run_pipeline.py 100100827 --window 0.5 --clip-sigma 4
"""
from __future__ import annotations

import argparse

import numpy as np

from transitlens.data import mast
from transitlens.preprocess.clip import DEFAULT_CLIP_SIGMA
from transitlens.preprocess.detrend import DEFAULT_WINDOW_DAYS
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.pipeline import PipelineConfig, log_table, process_star
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS

COLUMNS = [
    "sector", "n_rows", "n_no_time", "n_no_flux", "n_flagged",
    "n_short_segments", "n_clipped", "n_final", "n_segments", "final_%",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int, help="TIC ID of a star already downloaded")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP_DAYS)
    parser.add_argument("--clip-sigma", type=float, default=DEFAULT_CLIP_SIGMA)
    args = parser.parse_args()

    files = mast.local_files(args.tic_id)
    if not files:
        raise SystemExit(f"No local files for TIC {args.tic_id}. Run fetch_target.py first.")

    config = PipelineConfig(window=args.window, max_gap=args.max_gap, clip_sigma=args.clip_sigma)
    stitched, logs = process_star([load_sector(path) for path in files], config)

    table = log_table(logs)
    print(f"TIC {stitched.tic_id}: {config}\n")
    print(table[COLUMNS].to_string(index=False))

    totals = table[COLUMNS[1:-2]].sum()
    print("\nTotals:", ", ".join(f"{name}={int(value)}" for name, value in totals.items()))
    print(f"Kept {len(stitched)} of {int(totals['n_rows'])} rows "
          f"({100 * len(stitched) / totals['n_rows']:.1f} %)")
    print(f"Stitched: {len(stitched)} cadences, BTJD {stitched.time[0]:.1f} to "
          f"{stitched.time[-1]:.1f}, {len(np.unique(stitched.sector))} sectors")
    near_edge = np.mean(stitched.edge_distance < 0.5)
    print(f"Cadences within 0.5 d of a segment edge: {100 * near_edge:.1f} %")
    print(f"Median flux {np.median(stitched.flux):.5f}, "
          f"robust scatter {1e6 * 1.4826 * np.median(np.abs(stitched.flux - 1)):.0f} ppm")


if __name__ == "__main__":
    main()