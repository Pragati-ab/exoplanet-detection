"""Add centroid-shift features to every usable signal, from the light-curve files on disk.

Reads data/processed/features.csv (for depth and the refined ephemeris), the sample file in
data/external and the raw FITS files (read-only). Writes data/processed/centroid_features.csv
(resumable: stars already in it are skipped) and data/processed/features_centroid.csv, which
is features.csv plus the centroid columns. features.csv itself is never changed.

Usage:
    python scripts/build_centroid_features.py --max-stars 5     # quick check
    python scripts/build_centroid_features.py --workers 4
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from transitlens import config
from transitlens.features.build import index_raw_files
from transitlens.features.centroid import (
    CENTROID_DIAGNOSTICS,
    CENTROID_FEATURES,
    merge_features,
    star_centroid_rows,
    star_residuals,
)
from transitlens.preprocess.load import load_sector_centroids

COLUMNS = ["toi", "tid", *CENTROID_FEATURES, *CENTROID_DIAGNOSTICS]
NEEDED = ["toi", "tid", "pl_orbper", "pl_tranmid", "pl_trandurh",
          "depth_ppm", "period_shift_rel", "epoch_shift_over_dur"]


def work(tic: int, signals: pd.DataFrame, files: list[str]) -> tuple[int, list[dict], str]:
    """Runs in a worker process. Returns (tic, rows, error message or '')."""
    try:
        residuals = star_residuals([load_sector_centroids(path) for path in files])
        return tic, star_centroid_rows(residuals, signals), ""
    except Exception as exc:  # noqa: BLE001  (one bad star must not stop the batch)
        return tic, [], repr(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-stars", type=int, default=None)
    args = parser.parse_args()

    features_path = config.PROCESSED_DIR / "features.csv"
    if not features_path.exists():
        raise SystemExit("No features.csv. Run scripts/build_features.py first.")
    features = pd.read_csv(features_path)
    samples = sorted(config.EXTERNAL_DIR.glob("sample_*.csv"))
    if not samples:
        raise SystemExit("No sample file in data/external.")
    sample = pd.read_csv(samples[-1])[["toi", "tid", "pl_orbper", "pl_tranmid", "pl_trandurh"]]

    usable = features[features["usable"].astype(bool)][
        ["toi", "tid", "depth_ppm", "period_shift_rel", "epoch_shift_over_dur"]
    ]
    signals = usable.merge(sample, on=["toi", "tid"], how="inner")[NEEDED]
    print(f"{len(signals)} usable signals on {signals['tid'].nunique()} stars")

    out_path = config.PROCESSED_DIR / "centroid_features.csv"
    done = set(pd.read_csv(out_path)["tid"]) if out_path.exists() else set()
    index = index_raw_files(config.RAW_DIR)
    todo = []
    for tic, group in signals.groupby("tid"):
        if int(tic) not in done and index.get(int(tic)):
            todo.append((int(tic), group, [str(p) for p in index[int(tic)]]))
    if args.max_stars:
        todo = todo[: args.max_stars]
    print(f"{len(done)} stars already done, {len(todo)} to do now")

    failures: list[tuple[int, str]] = []
    start = time.perf_counter()
    write_header = not out_path.exists()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, *item) for item in todo]
            for count, future in enumerate(as_completed(futures), start=1):
                tic, rows, error = future.result()
                if error:
                    failures.append((tic, error))
                else:
                    pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(
                        out_path, mode="a", header=write_header, index=False
                    )
                    write_header = False
                if count % 50 == 0 or count == len(todo):
                    minutes = (time.perf_counter() - start) / 60
                    print(f"[{count}/{len(todo)}] {len(failures)} failed stars, {minutes:.1f} min")

    if failures:
        path = config.PROCESSED_DIR / "centroid_failures.csv"
        pd.DataFrame(failures, columns=["tid", "error"]).to_csv(path, index=False)
        print(f"{len(failures)} failed stars written to {path}")

    centroid = pd.read_csv(out_path)
    merged = merge_features(features, centroid)
    merged_path = config.PROCESSED_DIR / "features_centroid.csv"
    merged.to_csv(merged_path, index=False)
    have = merged["centroid_shift_sigma"].notna()
    print(f"Wrote {merged_path}: {int(have.sum())} of {len(merged)} signals have centroid features")


if __name__ == "__main__":
    main()