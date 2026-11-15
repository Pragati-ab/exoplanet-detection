"""Check for bias near segment edges, where the running-median window is truncated.

For every segment, prints the median detrended flux of the first and last 0.25 d relative to
the rest of the segment, in ppm. As a control, it also measures 0.25 d chunks in the interior
of the segments. If the interior chunks scatter as much as the edges do, the edges are not
special and the spread comes from correlated noise in the light curve.

Usage:
    python scripts/edge_check.py 100100827
    python scripts/edge_check.py 100100827 --max-gap 0.2
"""
from __future__ import annotations

import argparse

import numpy as np

from transitlens.data import mast
from transitlens.preprocess.detrend import DEFAULT_WINDOW_DAYS, detrend_sector
from transitlens.preprocess.diagnostics import chunk_offsets, edge_offsets
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.normalise import normalise_sector
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS


def robust_sigma(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def summary(label: str, values: list[float]) -> None:
    array = np.asarray(values)
    print(
        f"{label:<26s} n={array.size:3d}  mean={array.mean():+6.0f}  "
        f"median={np.median(array):+6.0f}  robust sigma={robust_sigma(array):5.0f}  "
        f"fraction beyond +-300: {np.mean(np.abs(array) > 300):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int)
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP_DAYS)
    args = parser.parse_args()

    files = mast.local_files(args.tic_id)
    if not files:
        raise SystemExit(f"No local files for TIC {args.tic_id}. Run fetch_target.py first.")

    heads: list[float] = []
    tails: list[float] = []
    chunks: list[float] = []
    print(f"window {args.window} d, max gap {args.max_gap} d; offsets in ppm")
    print("sector seg  span_d   start_edge   end_edge   (cadences used)")
    for path in files:
        curve, _ = load_sector(path)
        det = detrend_sector(normalise_sector(curve), args.window, args.max_gap)
        for k, (start, stop) in enumerate(det.segments):
            t = det.time[start:stop]
            f = det.flux[start:stop]
            chunks.extend(chunk_offsets(t, f).tolist())
            result = edge_offsets(t, f)
            span = t[-1] - t[0]
            if result is None:
                print(f"{det.sector:6d} {k:3d} {span:7.1f}   (too little data)")
                continue
            heads.append(result.head_ppm)
            tails.append(result.tail_ppm)
            print(
                f"{det.sector:6d} {k:3d} {span:7.1f} {result.head_ppm:+12.0f} "
                f"{result.tail_ppm:+10.0f}   ({result.n_head}, {result.n_tail})"
            )

    print("\nSummary (ppm):")
    summary("start edges", heads)
    summary("end edges", tails)
    summary("start + end edges", heads + tails)
    summary("interior 0.25 d chunks", chunks)


if __name__ == "__main__":
    main()