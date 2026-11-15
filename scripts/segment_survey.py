"""Show how each downloaded sector splits into segments at a given gap threshold.

Usage:
    python scripts/segment_survey.py 100100827
    python scripts/segment_survey.py 100100827 --max-gap 0.2
"""
from __future__ import annotations

import argparse

from transitlens.data import mast
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.normalise import normalise_sector
from transitlens.preprocess.segments import DEFAULT_MAX_GAP_DAYS, find_segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int, help="TIC ID of a star already downloaded")
    parser.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP_DAYS,
                        help="gap (days) above which a new segment starts")
    args = parser.parse_args()

    files = mast.local_files(args.tic_id)
    if not files:
        raise SystemExit(f"No local files for TIC {args.tic_id}. Run fetch_target.py first.")

    print(f"max gap = {args.max_gap} d")
    for path in files:
        curve, _ = load_sector(path)
        norm = normalise_sector(curve)
        lengths = [
            norm.time[stop - 1] - norm.time[start]
            for start, stop in find_segments(norm.time, args.max_gap)
        ]
        spans = ", ".join(f"{length:.1f}" for length in lengths)
        print(
            f"sector {norm.sector:3d}: scale {norm.scale:9.1f} e-/s | "
            f"{len(lengths)} segment(s), span in days: {spans}"
        )


if __name__ == "__main__":
    main()