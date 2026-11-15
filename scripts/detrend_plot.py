"""Plot one sector before and after running-median detrending.

Usage:
    python scripts/detrend_plot.py 100100827 --sector 2
    python scripts/detrend_plot.py 100100827 --sector 106 --window 0.25
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from transitlens.data import mast
from transitlens.preprocess.detrend import DEFAULT_WINDOW_DAYS, detrend_sector
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.normalise import normalise_sector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int)
    parser.add_argument("--sector", type=int, required=True)
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_DAYS,
                        help="running-median window in days")
    args = parser.parse_args()

    paths = [p for p in mast.local_files(args.tic_id) if mast.sector_of(p) == args.sector]
    if not paths:
        raise SystemExit(f"Sector {args.sector} not found for TIC {args.tic_id}.")
    curve, _ = load_sector(paths[0])
    norm = normalise_sector(curve)
    det = detrend_sector(norm, window=args.window)
    print(f"sector {det.sector}: {len(norm)} cadences in, {len(det)} out, "
          f"{len(det.segments)} segment(s), {det.n_dropped} dropped, window {det.window} d")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    low, high = np.percentile(norm.flux, [0.1, 99.9])
    pad = 0.1 * (high - low)

    axes[0].plot(norm.time, norm.flux, ".", ms=1, label="normalised PDCSAP")
    for i, (start, stop) in enumerate(det.segments):  # one line per segment: no line over gaps
        axes[0].plot(det.time[start:stop], det.trend[start:stop], "r-", lw=1.2,
                     label="running-median trend" if i == 0 else None)
    axes[0].set_ylim(low - pad, high + pad)
    axes[0].set_ylabel("relative flux")
    axes[0].legend(loc="lower right")

    axes[1].plot(det.time, det.flux, ".", ms=1)
    axes[1].set_ylim(low - pad, high + pad)
    axes[1].set_ylabel("flux / trend")
    axes[1].set_xlabel("Time (BTJD)")
    fig.suptitle(f"TIC {det.tic_id}, sector {det.sector}, window {det.window} d")
    plt.show()


if __name__ == "__main__":
    main()