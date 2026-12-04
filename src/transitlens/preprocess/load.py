"""Read one SPOC 2-min light-curve FITS file (read-only) and select its usable cadences.

Raw FITS files are only ever opened read-only; nothing here writes to them.
The cadence rules themselves live in ``cadences.py``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from transitlens.features.centroid import select_centroids
from transitlens.preprocess.cadences import (
    QUALITY_BITMASK,
    CadenceReport,
    SectorLightCurve,
    select_usable,
)


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def load_sector(
    path: Path | str, bitmask: int = QUALITY_BITMASK
) -> tuple[SectorLightCurve, CadenceReport]:
    """Read one file; return its usable cadences and the accounting report."""
    with fits.open(Path(path), mode="readonly") as hdul:
        primary = hdul[0].header
        lightcurve = hdul[1]
        header = lightcurve.header
        table = lightcurve.data
        # select_usable copies every array, so the result outlives the open file.
        return select_usable(
            tic_id=int(primary["TICID"]),
            sector=int(primary["SECTOR"]),
            time=table["TIME"],
            flux=table["PDCSAP_FLUX"],
            flux_err=table["PDCSAP_FLUX_ERR"],
            quality=table["QUALITY"],
            crowdsap=_optional_float(header.get("CROWDSAP")),
            flfrcsap=_optional_float(header.get("FLFRCSAP")),
            bitmask=bitmask,
        )


def load_sector_centroids(
    path: Path | str, bitmask: int = QUALITY_BITMASK
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time, MOM_CENTR1 column, MOM_CENTR2 row) of the usable cadences of one file, read-only."""
    with fits.open(Path(path), mode="readonly") as hdul:
        table = hdul[1].data
        return select_centroids(
            table["TIME"], table["MOM_CENTR1"], table["MOM_CENTR2"], table["QUALITY"], bitmask
        )


MOMENTUM_DUMP_BIT = 32  # TESS quality flag: reaction-wheel momentum dump


def load_momentum_dump_times(path: Path | str) -> np.ndarray:
    """Times (BTJD) of the momentum dumps recorded in one SPOC file, read-only."""
    with fits.open(Path(path), mode="readonly") as hdul:
        table = hdul[1].data
        time = np.asarray(table["TIME"], dtype=float)
        flagged = (np.asarray(table["QUALITY"]).astype(int) & MOMENTUM_DUMP_BIT) != 0
    return time[flagged & np.isfinite(time)]
