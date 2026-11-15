"""Select the labelled TOIs and find which of their stars have SPOC 2-min light curves.

One batched MAST query per ~100 stars (no light curves are downloaded). Writes
data/external/sample_<snapshot date>.csv and prints how large the training set can be.

Usage:
    python scripts/build_sample.py
    python scripts/build_sample.py --batch 50
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
from astroquery.mast import Observations

from transitlens import config
from transitlens.data import toi
from transitlens.data.sample import (
    attach_availability,
    parse_availability,
    select_labelled,
    summarize,
)


def query_batch(tics: list[int], retries: int = 3) -> pd.DataFrame:
    """SPOC time-series observations of these TICs. Retries on network or server errors."""
    for attempt in range(retries):
        try:
            table = Observations.query_criteria(
                obs_collection="TESS",
                dataproduct_type="timeseries",
                provenance_name="SPOC",
                target_name=[str(t) for t in tics],
            )
            return table.to_pandas()
        except Exception:  # any network or server error: wait and retry
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=100, help="stars per MAST query")
    args = parser.parse_args()

    toi_df = toi.load_toi_catalogue()
    sample, counts = select_labelled(toi_df)
    print(f"TOI snapshot {toi_df.attrs['snapshot']}: {counts}")
    if "sectors" in sample.columns:
        print("example values of the 'sectors' column:", list(sample["sectors"].head(3)))

    tics = sorted(sample["tid"].unique().tolist())
    print(f"{len(tics)} distinct stars; querying MAST in batches of {args.batch} ...")
    frames = []
    start = time.perf_counter()
    for i in range(0, len(tics), args.batch):
        obs = query_batch(tics[i:i + args.batch])
        if i == 0:
            print("MAST columns:", sorted(obs.columns)[:12], "...")
        if len(obs):
            frames.append(parse_availability(obs))
        done = min(i + args.batch, len(tics))
        print(f"  {done}/{len(tics)} stars queried, {time.perf_counter() - start:.0f} s")

    availability = (
        pd.concat(frames, ignore_index=True)
        if frames else pd.DataFrame(columns=["tid", "sectors_2min", "n_sectors_2min"])
    )
    sample = attach_availability(sample, availability)

    config.ensure_dirs()
    stem = toi_df.attrs["snapshot"].removeprefix("toi_").removesuffix(".csv")
    path = config.EXTERNAL_DIR / f"sample_{stem}.csv"
    sample.to_csv(path, index=False)

    summary = summarize(sample)
    print(f"\nWrote {path}")
    for key, value in summary.items():
        print(f"  {key:22s} {value}")
    have = sample[sample["n_sectors_2min"] > 0].drop_duplicates("tid")
    print("  sectors per star (median / max):",
          have["n_sectors_2min"].median(), "/", have["n_sectors_2min"].max())


if __name__ == "__main__":
    main()