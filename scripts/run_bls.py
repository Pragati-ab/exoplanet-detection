"""Run the BLS transit search on ONE star, from its raw light-curve files (requirement FR4).

Prints the best period, epoch, duration, depth, SNR and number of transits, the other distinct
peaks, and the alias structure. If the star is in the TOI sample, the catalogue period is
printed next to it for comparison. Writes the periodogram (CSV) and a figure to results/bls/.

Usage:
    python scripts/run_bls.py --tic 1133072
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from transitlens import config
from transitlens.features.build import index_raw_files
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.pipeline import process_star
from transitlens.search.bls import bls_search, match_period
from transitlens.search.plots import plot_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tic", type=int, required=True, help="TIC ID of a downloaded star")
    args = parser.parse_args()

    files = index_raw_files(config.RAW_DIR).get(args.tic)
    if not files:
        raise SystemExit(f"No light-curve files for TIC {args.tic} in {config.RAW_DIR}")
    stitched, _ = process_star([load_sector(path) for path in files])
    print(f"TIC {args.tic}: {len(files)} sectors, {len(stitched)} cadences, "
          f"baseline {stitched.time[-1] - stitched.time[0]:.1f} d")

    start = time.perf_counter()
    result = bls_search(stitched.time, stitched.flux)
    print(f"BLS: {len(result.periods)} trial periods on a {result.search_baseline_d:.0f} d block "
          f"(all data span {result.baseline_d:.0f} d), {time.perf_counter() - start:.1f} s, "
          f"SDE {result.sde:.1f}")

    table = pd.DataFrame([vars(c) for c in result.candidates]).drop(columns="sde")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\ndistinct peaks (best first):")
        print(table.to_string(index=False))
        print("\nalias structure (SNR at ratio x best period, relative to the best):")
        print(pd.Series(result.aliases).round(2).to_string())

    samples = sorted(config.EXTERNAL_DIR.glob("sample_*.csv"))
    if samples:
        sample = pd.read_csv(samples[-1])
        rows = sample[sample["tid"] == args.tic]
        if len(rows):
            columns = [c for c in ("toi", "tfopwg_disp", "pl_orbper", "pl_trandurh") if c in rows]
            print("\ncatalogue signals for this star:")
            print(rows[columns].to_string(index=False))
            for row in rows.itertuples(index=False):
                hit = match_period(result.candidates, float(row.pl_orbper))
                text = (f"rank {hit[0] + 1}, relation '{hit[1]}'" if hit else "not among the peaks")
                print(f"  TOI {row.toi}: catalogue period {row.pl_orbper:.5f} d -> {text}")

    out = config.PROJECT_ROOT / "results" / "bls"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"period_d": result.periods, "snr": result.snr,
                  "duration_h": 24 * result.duration_d, "epoch_btjd": result.epoch,
                  "depth_ppm": 1e6 * result.depth}).replace(-np.inf, np.nan).to_csv(
        out / f"tic{args.tic}_periodogram.csv", index=False)
    plot_result(result, stitched.time, stitched.flux, out / f"tic{args.tic}.png")
    print(f"\nWrote {out / f'tic{args.tic}.png'} and the periodogram CSV")


if __name__ == "__main__":
    main()
