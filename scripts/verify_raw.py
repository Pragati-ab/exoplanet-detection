"""Check every raw light-curve file; optionally delete the corrupt ones.

Usage:
    python scripts/verify_raw.py
    python scripts/verify_raw.py --delete
"""
from __future__ import annotations

import argparse

from transitlens import config
from transitlens.data.fetch import CorruptFileError, check_fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delete", action="store_true", help="delete corrupt files")
    args = parser.parse_args()

    files = sorted(config.RAW_DIR.rglob("*_lc.fits"))
    bad = []
    for path in files:
        try:
            check_fits(path)
        except CorruptFileError as exc:
            bad.append((path, str(exc)))
    print(f"{len(files)} files checked, {len(bad)} corrupt")
    for path, message in bad:
        print(f"  {message}")
        if args.delete:
            path.unlink()
    leftovers = list(config.RAW_DIR.rglob("*.part"))
    if args.delete:
        for path in leftovers:
            path.unlink()
    print(f"{len(leftovers)} leftover .part files{' (deleted)' if args.delete else ''}")


if __name__ == "__main__":
    main()