import numpy as np
import pandas as pd
import pytest

from transitlens.features import transit
from transitlens.preprocess.pipeline import PipelineConfig, StitchedLightCurve
from transitlens.search import blind

CADENCE = 2.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.1, 1.2, 0.10


def _lc(days=27.0, seed=0, with_signal=True):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, days, CADENCE)
    flux = 1.0 + 5e-4 * rng.standard_normal(time.size)
    if with_signal:
        flux[np.abs(transit.phase_days(time, PERIOD, EPOCH)) < DURATION / 2] -= 2e-3
    return StitchedLightCurve(
        tic_id=11, time=time, flux=flux, flux_err=np.full(time.size, 5e-4),
        sector=np.ones(time.size, dtype=int), edge_distance=np.full(time.size, 5.0),
        config=PipelineConfig(),
    )


def _signals(periods, labels=None):
    n = len(periods)
    return pd.DataFrame({
        "toi": [1.01 + i for i in range(n)], "tid": [11] * n, "tfopwg_disp": ["CP"] * n,
        "label": labels or [1] * n, "pl_orbper": periods,
        "pl_tranmid": [EPOCH + 2457000.0] * n, "pl_trandurh": [DURATION * 24] * n,
        "st_tmag": [10.0] * n, "st_teff": [5800.0] * n, "st_logg": [4.4] * n, "st_rad": [1.0] * n,
    })


def test_a_real_signal_is_recovered_and_gets_all_features():
    row = blind.blind_rows(_lc(), _signals([PERIOD]))[0]
    assert row["recovered"] and row["match_relation"] == "same" and row["match_rank"] == 1
    assert abs(row["period_error_rel"]) < 0.002
    assert row["usable"] and row["snr"] > 20
    assert set(transit.ALL_FEATURES) <= set(row) and set(blind.BLS_FEATURES) <= set(row)
    assert row["period_d"] == pytest.approx(row["bls_period"])  # measured at the BLS ephemeris
    assert row["bls_snr"] > 20 and 0.0 < row["bls_alias_double"] < 1.0


def test_a_catalogue_period_that_is_not_in_the_data_is_reported_unrecovered():
    rows = blind.blind_rows(_lc(), _signals([PERIOD, 7.77]))
    assert rows[0]["recovered"] and not rows[1]["recovered"]
    assert rows[1]["catalogue_period"] == 7.77 and "snr" not in rows[1]


def test_the_catalogue_period_is_never_used_as_a_feature():
    near = blind.blind_rows(_lc(), _signals([PERIOD]))[0]
    off = blind.blind_rows(_lc(), _signals([PERIOD * 1.004]))[0]  # still within 1 %
    assert off["recovered"]
    assert off["period_d"] == pytest.approx(near["period_d"])  # same BLS peak, same features
    assert off["snr"] == pytest.approx(near["snr"])


def test_a_double_period_catalogue_entry_matches_as_a_harmonic():
    row = blind.blind_rows(_lc(), _signals([2 * PERIOD]))[0]
    assert row["recovered"] and row["match_relation"] == "half"
    assert abs(row["period_error_rel"]) < 0.002  # error is measured against 0.5 x the catalogue period


def test_too_little_data_is_reported_not_raised():
    short = _lc(days=1.0)
    rows = blind.blind_rows(short, _signals([PERIOD]))
    assert not rows[0]["recovered"] and rows[0]["bls_error"] != ""


def test_columns_are_the_same_for_recovered_and_unrecovered_signals_after_reindex():
    rows = blind.blind_rows(_lc(), _signals([PERIOD, 7.77]))
    frame = pd.DataFrame(rows)
    assert {"recovered", "catalogue_period"} <= set(frame)
    assert frame["recovered"].tolist() == [True, False]
