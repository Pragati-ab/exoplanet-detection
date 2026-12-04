"""Stellar parameters of a TESS target from the TESS Input Catalog (TIC), via MAST.

The model needs the star's brightness (Tmag), temperature, surface gravity and radius. For a
TOI these came from the TOI table; for any other TIC ID they come from the TIC itself, which is
where the TOI table's values originate. Missing values are NaN: the model tolerates them.
"""
from __future__ import annotations

import math

import numpy as np

STELLAR_KEYS = {"tmag": "Tmag", "teff": "Teff", "logg": "logg", "rad": "rad"}


def _number(value) -> float:
    """A plain float, NaN for None, masked or non-finite values."""
    if value is np.ma.masked:
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def parse_tic_row(row) -> dict[str, float]:
    """{tmag, teff, logg, rad} from one row of a TIC table (anything indexable by column name)."""
    out = {}
    for key, column in STELLAR_KEYS.items():
        try:
            out[key] = _number(row[column])
        except (KeyError, IndexError):
            out[key] = float("nan")
    return out


def fetch_tic_parameters(tic_id: int) -> dict[str, float]:
    """Query MAST for ``tic_id``. Raises LookupError if the star is not in the TIC."""
    from astroquery.mast import Catalogs

    table = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
    if len(table) == 0:
        raise LookupError(f"TIC {tic_id} is not in the TESS Input Catalog")
    return parse_tic_row(table[0])
