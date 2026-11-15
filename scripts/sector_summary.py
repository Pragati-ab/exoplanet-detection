"""Per-sector usable-cadence accounting for every downloaded sector of one star.

Usage:
    python scripts/sector_summary.py 100100827
"""
from __future__ import annotations

import argparse

from transitlens.data import mast
from transitlens.preprocess.cadences import summarize
from transitlens.preprocess.load import load_sector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tic_id", type=int, help="TIC ID of a star already downloaded")
    args = parser.parse_args()

    files = mast.local_files(args.tic_id)
    if not files:
        raise SystemExit(
            f"No local files for TIC {args.tic_id}. Run scripts/fetch_target.py first."
        )
    reports = [load_sector(path)[1] for path in files]
    print(summarize(reports).to_string(index=False))


if __name__ == "__main__":
    main()