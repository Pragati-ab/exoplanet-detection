"""Download SPOC 2-min light curves for the sample, in parallel, resumable.

The order alternates positive and negative stars, so stopping early (Ctrl+C) still leaves a
class-balanced subset. Stars already in the manifest are skipped (their files are verified).

Usage:
    python scripts/download_batch.py --max-stars 20 --workers 3 --max-sectors 3   # trial
    python scripts/download_batch.py --workers 3 --max-sectors 3                  # everything
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from transitlens import config
from transitlens.data import fetch, mast
from transitlens.data.sample import download_order


def fetch_one(tic: int, max_sectors: int | None, retries: int = 3) -> tuple[int, int, float, str]:
    """Download one star. Returns (tic, n_files, seconds, error message or '')."""
    start = time.perf_counter()
    error = ""
    for attempt in range(retries):
        try:
            files = fetch.download_light_curves(tic, f"TIC {tic}", max_sectors)
            return tic, len(files), time.perf_counter() - start, ""
        except mast.NoDataError as exc:
            return tic, 0, time.perf_counter() - start, f"no data: {exc}"
        except Exception as exc:  # noqa: BLE001  (network or server error: wait and retry)
            error = repr(exc)
            time.sleep(5 * 3**attempt)
    return tic, 0, time.perf_counter() - start, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-stars", type=int, default=None)
    parser.add_argument("--max-sectors", type=int, default=None,
                        help="at most this many sectors per star, spread evenly")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    samples = sorted(config.EXTERNAL_DIR.glob("sample_*.csv"))
    if not samples:
        raise SystemExit("No sample file. Run scripts/build_sample.py first.")
    sample = pd.read_csv(samples[-1])
    sample = sample[sample["n_sectors_2min"] > 0]
    order = download_order(sample, seed=args.seed)[: args.max_stars]
    print(f"{samples[-1].name}: {len(order)} stars, {args.workers} workers, "
          f"max {args.max_sectors or 'all'} sectors per star")

    failures: list[tuple[int, str]] = []
    n_done = n_ok = n_files = 0
    start = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(fetch_one, tic, args.max_sectors) for tic in order]
    try:
        for future in as_completed(futures):
            tic, count, seconds, error = future.result()
            n_done += 1
            n_files += count
            if error:
                failures.append((tic, error))
            else:
                n_ok += 1
            elapsed = time.perf_counter() - start
            eta_min = (len(order) - n_done) * elapsed / n_done / 60
            print(f"[{n_done}/{len(order)}] TIC {tic}: {count} files, {seconds:.0f} s "
                  f"| ok {n_ok}, failed {len(failures)} | elapsed {elapsed / 60:.1f} min, "
                  f"estimated remaining {eta_min:.0f} min")
    except KeyboardInterrupt:
        print("\nInterrupted: cancelling queued downloads (running ones finish first).")
        pool.shutdown(wait=True, cancel_futures=True)
    else:
        pool.shutdown()
    finally:
        if failures:
            config.ensure_dirs()
            path = config.PROCESSED_DIR / "download_failures.csv"
            pd.DataFrame(failures, columns=["tid", "error"]).to_csv(path, index=False)
            print(f"{len(failures)} failures written to {path}")

    minutes = (time.perf_counter() - start) / 60
    print(f"Done: {n_ok} stars, {n_files} files, {len(failures)} failed, {minutes:.1f} min")


if __name__ == "__main__":
    main()