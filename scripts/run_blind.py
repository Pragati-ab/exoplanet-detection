"""Blind mode for every downloaded star: run BLS, match it to the catalogue, measure features.

Reads the sample file in data/external and the raw light-curve files (read-only). Writes
data/processed/blind_features.csv: one row per catalogue signal, recovered or not (see
transitlens/search/blind.py). Resumable: stars already in the file are skipped, so it can be
stopped (Ctrl+C) and started again.

Usage:
    python scripts/run_blind.py --max-stars 5       # quick check
    python scripts/run_blind.py --workers 4         # the full run, a few hours
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from transitlens import config
from transitlens.features.build import index_raw_files
from transitlens.features.star import ID_COLUMNS, mean_crowdsap
from transitlens.features.transit import ALL_FEATURES, DIAGNOSTICS
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.pipeline import process_star
from transitlens.search.blind import BLIND_DIAGNOSTICS, BLS_FEATURES, blind_rows

COLUMNS = [*ID_COLUMNS, *ALL_FEATURES, *BLS_FEATURES, *DIAGNOSTICS, *BLIND_DIAGNOSTICS]


def work(tic: int, signals: pd.DataFrame, files: list[str]) -> tuple[int, list[dict], str]:
    """Runs in a worker process. Returns (tic, rows, error message or '')."""
    try:
        stitched, logs = process_star([load_sector(path) for path in files])
        return tic, blind_rows(stitched, signals, mean_crowdsap(logs)), ""
    except Exception as exc:  # noqa: BLE001  (one bad star must not stop the batch)
        return tic, [], repr(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-stars", type=int, default=None)
    args = parser.parse_args()

    samples = sorted(config.EXTERNAL_DIR.glob("sample_*.csv"))
    if not samples:
        raise SystemExit("No sample file in data/external. Run scripts/build_sample.py first.")
    sample = pd.read_csv(samples[-1])
    sample = sample[sample["n_sectors_2min"] > 0]

    config.ensure_dirs()
    out_path = config.PROCESSED_DIR / "blind_features.csv"
    done = set(pd.read_csv(out_path)["tid"]) if out_path.exists() else set()
    index = index_raw_files(config.RAW_DIR)
    todo = []
    for tic, signals in sample.groupby("tid"):
        files = [str(p) for p in index.get(int(tic), [])]
        if int(tic) not in done and files:
            todo.append((int(tic), signals, files))
    if args.max_stars:
        todo = todo[: args.max_stars]
    print(f"{len(done)} stars already done, {len(todo)} to do now")
    if not todo:
        return

    failures: list[tuple[int, str]] = []
    n_signals = n_recovered = 0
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
                n_recovered += int(frame["recovered"].fillna(False).astype(bool).sum())
            if count % 10 == 0 or count == len(todo):
                minutes = (time.perf_counter() - start) / 60
                print(f"[{count}/{len(todo)}] {n_signals} signals, {n_recovered} recovered "
                      f"({100 * n_recovered / max(n_signals, 1):.0f} %), "
                      f"{len(failures)} failed stars, {minutes:.1f} min")

    if failures:
        path = config.PROCESSED_DIR / "blind_failures.csv"
        pd.DataFrame(failures, columns=["tid", "error"]).to_csv(path, index=False)
        print(f"{len(failures)} failed stars written to {path}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
