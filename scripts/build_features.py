"""Measure transit-evidence features for every signal whose star is already downloaded.

Reads data/external/sample_*.csv and the raw files on disk, writes
data/processed/features.csv (one row per signal). Safe to run while the download is still
going: stars without files are skipped, and stars already in features.csv are not redone,
so it can be run again later to add the newly downloaded ones.

Usage:
    python scripts/build_features.py --max-stars 5      # quick check
    python scripts/build_features.py --workers 4
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from transitlens import config
from transitlens.features.build import features_for_star, index_raw_files
from transitlens.features.star import ID_COLUMNS
from transitlens.features.transit import ALL_FEATURES, DIAGNOSTICS

COLUMNS = [*ID_COLUMNS, *ALL_FEATURES, *DIAGNOSTICS]


def work(tic: int, signals: pd.DataFrame, files: list[str]) -> tuple[int, list[dict], str]:
    """Runs in a worker process. Returns (tic, rows, error message or '')."""
    try:
        return tic, features_for_star(signals, files), ""
    except Exception as exc:  # noqa: BLE001  (one bad star must not stop the batch)
        return tic, [], repr(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-stars", type=int, default=None)
    args = parser.parse_args()

    samples = sorted(config.EXTERNAL_DIR.glob("sample_*.csv"))
    if not samples:
        raise SystemExit("No sample file. Run scripts/build_sample.py first.")
    sample = pd.read_csv(samples[-1])
    sample = sample[sample["n_sectors_2min"] > 0]

    config.ensure_dirs()
    out_path = config.PROCESSED_DIR / "features.csv"
    done = set(pd.read_csv(out_path)["tid"]) if out_path.exists() else set()

    index = index_raw_files(config.RAW_DIR)  # one scan of the raw folder, not one per star
    print(f"{sum(len(v) for v in index.values())} light-curve files on disk "
          f"for {len(index)} stars")
    todo = []
    for tic, signals in sample.groupby("tid"):
        if int(tic) in done:
            continue
        files = [str(p) for p in index.get(int(tic), [])]
        if files:
            todo.append((int(tic), signals, files))
    if args.max_stars:
        todo = todo[: args.max_stars]
    print(f"{len(done)} stars already done, {len(todo)} to do now "
          f"(stars not downloaded yet are skipped)")
    if not todo:
        return

    failures: list[tuple[int, str]] = []
    n_signals = n_unusable = 0
    start = time.perf_counter()
    write_header = not out_path.exists()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, *item) for item in todo]
        for count, future in enumerate(as_completed(futures), start=1):
            tic, rows, error = future.result()
            if error:
                failures.append((tic, error))
            else:
                frame = pd.DataFrame(rows).reindex(columns=COLUMNS)
                frame.to_csv(out_path, mode="a", header=write_header, index=False)
                write_header = False
                n_signals += len(frame)
                n_unusable += int((~frame["usable"].astype(bool)).sum())
            if count % 25 == 0 or count == len(todo):
                minutes = (time.perf_counter() - start) / 60
                print(f"[{count}/{len(todo)}] {n_signals} signals, {n_unusable} unusable, "
                      f"{len(failures)} failed stars, {minutes:.1f} min")

    if failures:
        path = config.PROCESSED_DIR / "features_failures.csv"
        pd.DataFrame(failures, columns=["tid", "error"]).to_csv(path, index=False)
        print(f"{len(failures)} failed stars written to {path}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()