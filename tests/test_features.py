import numpy as np
import pandas as pd
import pytest

from transitlens.features import star, transit
from transitlens.features.transit import Ephemeris
from transitlens.preprocess.pipeline import PipelineConfig, StitchedLightCurve

CADENCE = 2.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.1, 1.2, 0.10


def _light_curve(seed=0, noise=5e-4, odd=2e-3, even=2e-3, secondary=0.0, with_transit=True):
    """Two 'sectors' with a gap; box transits with known depths."""
    rng = np.random.default_rng(seed)
    time = np.concatenate([np.arange(0, 25, CADENCE), np.arange(28, 53, CADENCE)])
    flux = 1.0 + noise * rng.standard_normal(time.size)
    if with_transit:
        phase = transit.phase_days(time, PERIOD, EPOCH)
        cycle = np.round((time - EPOCH) / PERIOD).astype(int)
        inside = np.abs(phase) < DURATION / 2
        flux[inside & (cycle % 2 == 1)] -= odd
        flux[inside & (cycle % 2 == 0)] -= even
        phase2 = transit.phase_days(time, PERIOD, EPOCH + PERIOD / 2)
        flux[np.abs(phase2) < DURATION / 2] -= secondary
    sector = np.where(time < 26, 1, 2)
    edge = np.full(time.size, 5.0)
    return time, flux, edge, sector


def _features(light_curve, eph=None, **kwargs):
    time, flux, edge, sector = light_curve
    eph = eph or Ephemeris(PERIOD, EPOCH, DURATION)
    return transit.signal_features(time, flux, edge, sector, eph, **kwargs)


def test_phase_is_centred_and_wrapped():
    phase = transit.phase_days(np.array([1.2, 1.2 + 3.1, 1.2 + 1.55, 1.25]), 3.1, 1.2)
    assert phase[0] == pytest.approx(0) and phase[1] == pytest.approx(0, abs=1e-9)
    assert abs(phase[2]) == pytest.approx(1.55)
    assert phase[3] == pytest.approx(0.05)


def test_epoch_is_converted_from_bjd_to_btjd_and_btjd_is_kept():
    assert transit.to_btjd(2459000.5) == pytest.approx(2000.5)
    assert transit.to_btjd(2000.5) == 2000.5


def test_a_real_transit_is_measured_accurately_and_stands_out_from_the_null():
    row = _features(_light_curve())
    assert row["usable"] and row["reason"] == ""
    assert row["depth_ppm"] == pytest.approx(2000, rel=0.15)
    assert row["snr"] > 20
    assert row["snr_null_z"] > 5
    assert row["n_transits"] >= 14
    assert row["odd_even_sigma"] < 3
    assert row["secondary_snr"] < 3
    assert row["depth_chi2_red"] < 2.5
    assert row["noise_ppm"] == pytest.approx(500, rel=0.1)


def test_pure_noise_gives_a_low_snr_and_no_significant_null_excess():
    row = _features(_light_curve(with_transit=False))
    assert row["usable"]
    assert row["snr"] < 5.5  # the best of ~63 trials in noise
    assert row["snr_null_z"] < 3


def test_local_search_recovers_a_slightly_wrong_catalogue_ephemeris():
    light_curve = _light_curve()
    good = _features(light_curve)
    # epoch off by 0.3 durations and period off by a drift of ~0.4 durations over the data
    n_cycles = 53 / PERIOD
    wrong = Ephemeris(PERIOD + 0.4 * DURATION / n_cycles, EPOCH + 0.3 * DURATION, DURATION)
    bad = _features(light_curve, wrong)
    assert bad["snr"] > 0.85 * good["snr"]
    assert bad["depth_ppm"] == pytest.approx(good["depth_ppm"], rel=0.2)


def test_secondary_eclipse_is_detected_only_when_present():
    with_secondary = _features(_light_curve(secondary=1.2e-3))
    without = _features(_light_curve())
    assert with_secondary["secondary_snr"] > 8
    assert with_secondary["secondary_depth_ratio"] == pytest.approx(0.6, abs=0.15)
    assert without["secondary_snr"] < 3


def test_odd_even_difference_is_detected_only_when_present():
    unequal = _features(_light_curve(odd=3e-3, even=1.5e-3))
    equal = _features(_light_curve())
    assert unequal["odd_even_sigma"] > 6
    assert equal["odd_even_sigma"] < 3


def test_unmeasurable_signals_are_flagged_and_features_are_nan():
    long_duration = _features(_light_curve(), Ephemeris(1.0, EPOCH, 0.4))
    assert not long_duration["usable"] and long_duration["reason"].startswith("duration")
    assert np.isnan(long_duration["snr"]) and long_duration["period_d"] == 1.0

    time, flux, edge, sector = _light_curve()
    gap = (time > 5) & (time < 20)  # remove data so the only transit of a P=400 d signal is missing
    sparse = (time[~gap], flux[~gap], edge[~gap], sector[~gap])
    missing = _features(sparse, Ephemeris(400.0, 12.0, 0.1))
    assert not missing["usable"] and missing["reason"] == "no_in_transit_data"

    short = (time[:50], flux[:50], edge[:50], sector[:50])
    assert _features(short)["reason"] == "too_few_points"


def test_inputs_are_not_modified():
    light_curve = _light_curve()
    copies = [array.copy() for array in light_curve]
    _features(light_curve)
    for original, copy in zip(light_curve, copies, strict=True):
        assert np.array_equal(original, copy)


def test_expected_duration_ratio():
    # a Sun-like star at 1 year: central transit lasts about 13 h
    assert transit.expected_duration_ratio(13.0, 365.25, 4.438, 1.0) == pytest.approx(1.0, rel=0.01)
    assert np.isnan(transit.expected_duration_ratio(3.0, 5.0, np.nan, 1.0))
    # a denser star (smaller radius, same gravity) gives a shorter expected duration
    assert transit.expected_duration_ratio(3.0, 5.0, 4.5, 0.7) > transit.expected_duration_ratio(
        3.0, 5.0, 4.5, 1.2
    )


def test_null_fractions_avoid_primary_and_secondary():
    fractions = transit.null_fractions(PERIOD, DURATION)
    assert 4 <= len(fractions) <= 12
    assert all(0.1 - 1e-9 <= f <= 0.9 + 1e-9 and abs(f - 0.5) > 0.05 for f in fractions)
    assert transit.null_fractions(0.5, 0.1) == []  # no room at all


def test_feature_groups_cover_every_feature_once():
    assert len(transit.ALL_FEATURES) == len(set(transit.ALL_FEATURES))
    assert not set(transit.ALL_FEATURES) & set(transit.DIAGNOSTICS)


def _stitched(light_curve):
    time, flux, edge, sector = light_curve
    return StitchedLightCurve(
        tic_id=11, time=time, flux=flux, flux_err=np.full(time.size, 5e-4), sector=sector,
        edge_distance=edge, config=PipelineConfig(),
    )


def test_star_rows_handles_several_signals_and_bjd_epochs():
    signals = pd.DataFrame({
        "toi": [1.01, 1.02], "tid": [11, 11], "tfopwg_disp": ["CP", "FP"], "label": [1, 0],
        "pl_orbper": [PERIOD, 7.7], "pl_tranmid": [EPOCH + 2457000.0, 2.0 + 2457000.0],
        "pl_trandurh": [DURATION * 24, 2.4],
        "st_tmag": [10.0, 10.0], "st_teff": [5800.0, 5800.0], "st_logg": [4.4, 4.4],
        "st_rad": [1.0, 1.0],
    })
    rows = star.star_rows(_stitched(_light_curve()), signals, crowdsap=0.97)
    assert [row["toi"] for row in rows] == [1.01, 1.02]
    assert rows[0]["usable"] and rows[0]["snr"] > 20  # BJD epoch converted correctly
    assert rows[1]["snr"] < 6  # there is no 7.7 d signal in the data
    assert rows[0]["crowdsap"] == 0.97 and rows[0]["tmag"] == 10.0
    assert set(transit.ALL_FEATURES) <= set(rows[0])


def test_mean_crowdsap_ignores_missing_values():
    class Log:
        def __init__(self, crowdsap):
            self.crowdsap = crowdsap

    assert star.mean_crowdsap([Log(0.9), Log(None), Log(0.8)]) == pytest.approx(0.85)
    assert star.mean_crowdsap([Log(None)]) is None