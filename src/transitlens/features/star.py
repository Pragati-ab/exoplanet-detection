"""Features for every labelled signal of one star (pure pandas/NumPy, no files)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from transitlens.features.transit import Ephemeris, signal_features, to_btjd
from transitlens.preprocess.pipeline import SectorLog, StitchedLightCurve

ID_COLUMNS = ["toi", "tid", "tfopwg_disp", "label"]


def mean_crowdsap(logs: list[SectorLog]) -> float | None:
    """Mean CROWDSAP over the sectors that have one (the fraction of flux from the target)."""
    values = [log.crowdsap for log in logs if log.crowdsap is not None and np.isfinite(log.crowdsap)]
    return float(np.mean(values)) if values else None


def star_rows(
    lc: StitchedLightCurve, signals: pd.DataFrame, crowdsap: float | None = None
) -> list[dict]:
    """One feature row per signal (row of ``signals``) of the star ``lc``."""
    rows = []
    for signal in signals.itertuples(index=False):
        eph = Ephemeris(
            period=float(signal.pl_orbper),
            epoch=to_btjd(float(signal.pl_tranmid)),
            duration=float(signal.pl_trandurh) / 24.0,
        )
        stellar = {
            "tmag": getattr(signal, "st_tmag", np.nan), "teff": getattr(signal, "st_teff", np.nan),
            "logg": getattr(signal, "st_logg", np.nan), "rad": getattr(signal, "st_rad", np.nan),
        }
        features = signal_features(
            lc.time, lc.flux, lc.edge_distance, lc.sector, eph, crowdsap=crowdsap, stellar=stellar
        )
        ids = {name: getattr(signal, name) for name in ID_COLUMNS}
        rows.append({**ids, **features})
    return rows