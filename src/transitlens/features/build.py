"""From raw FITS files of one star to feature rows: load, preprocess, measure."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from transitlens.features.star import mean_crowdsap, star_rows
from transitlens.preprocess.load import load_sector
from transitlens.preprocess.pipeline import PipelineConfig, process_star

_FILE_PATTERN = re.compile(r"^tess\d+-s\d+-(\d{16})-.*_lc\.fits$")


def index_raw_files(raw_dir: Path) -> dict[int, list[Path]]:
    """One scan of the raw folder: TIC ID -> its complete light-curve files, in sector order.

    Unfinished downloads end in ``.part`` and never match, so they are ignored.
    """
    index: dict[int, list[Path]] = defaultdict(list)
    for path in raw_dir.rglob("*_lc.fits"):
        match = _FILE_PATTERN.match(path.name)
        if match:
            index[int(match.group(1))].append(path)
    return {tic: sorted(paths) for tic, paths in index.items()}


def features_for_star(
    signals: pd.DataFrame, files: Sequence[Path | str], config: PipelineConfig | None = None
) -> list[dict]:
    """Feature rows for every signal in ``signals`` (all rows are of one star)."""
    if not files:
        raise FileNotFoundError("no light-curve files for this star")
    stitched, logs = process_star([load_sector(path) for path in files], config)
    return star_rows(stitched, signals, mean_crowdsap(logs))