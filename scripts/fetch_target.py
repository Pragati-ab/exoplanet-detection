"""Resolve a target and download its SPOC 2-minute light curves.

Usage:
    python scripts/fetch_target.py "WASP-18"
    python scripts/fetch_target.py "TIC 100100827"
    python scripts/fetch_target.py "TOI-185.01"
"""
from __future__ import annotations

import argparse

from transitlens.data import mast, toi
from transitlens.data.resolve import fetch_tic_params, resolve_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="TIC ID, TOI number or star name")
    parser.add_argument("--refresh", action="store_true", help="re-search MAST for new sectors")
    parser.add_argument("--refresh-toi", action="store_true", help="re-download the TOI table")
    args = parser.parse_args()

    snapshot = toi.fetch_toi_snapshot(force=args.refresh_toi)
    toi_df = toi.load_toi_catalogue(snapshot)
    print(f"TOI snapshot : {snapshot.name} ({len(toi_df)} rows)")

    target = resolve_target(args.target, toi_df)
    print(f"Resolved     : '{target.query}' -> TIC {target.tic_id} (via {target.method})")
    if target.note:
        print(f"Note         : {target.note}")

    print("TIC parameters:")
    for key, value in fetch_tic_params(target.tic_id).items():
        print(f"  {key:6s} {value}")

    known = toi.tois_for_tic(toi_df, target.tic_id)
    print("\nCatalogued TOIs for this star:")
    print(known.to_string(index=False) if not known.empty else "  none")

    files = mast.download_spoc_2min(target.tic_id, query=args.target, refresh=args.refresh)
    print(f"\nSPOC 2-min light curves: {len(files)} file(s)")
    for path in files:
        size_mb = path.stat().st_size / 1e6
        print(f"  sector {mast.sector_of(path):>3d}  {path.name}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()