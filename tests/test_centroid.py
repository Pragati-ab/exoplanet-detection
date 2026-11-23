import numpy as np

from transitlens.features.centroid import centroid_residuals, centroid_signal_features
from transitlens.features.transit import phase_days

CADENCE = 2.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.1, 1.2, 0.12


def _star(shift_pix: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    time = np.arange(0, 26, CADENCE)
    drift = 0.02 * np.sin(2 * np.pi * time / 10.0)  # slow pointing drift, 10x the noise
    col = 100.0 + drift + 0.002 * rng.standard_normal(time.size)
    row = 200.0 - drift + 0.002 * rng.standard_normal(time.size)
    inside = np.abs(phase_days(time, PERIOD, EPOCH)) < DURATION / 2
    col[inside] += shift_pix
    return time, col, row


def _features(shift_pix: float, depth_ppm: float = 2000.0):
    time, col, row = _star(shift_pix)
    t, dc, dr = centroid_residuals(time, col, row)
    return centroid_signal_features(t, dc, dr, PERIOD, EPOCH, DURATION, depth_ppm)


def test_no_shift_is_not_significant_even_with_pointing_drift():
    f = _features(0.0)
    assert f["centroid_shift_sigma"] < 4
    assert f["centroid_shift_pix"] < 0.002


def test_a_real_shift_is_found_and_converted_to_an_offset():
    f = _features(0.01)  # 0.01 pix during a 0.2 % deep transit
    assert abs(f["centroid_shift_pix"] - 0.01) < 0.002
    assert f["centroid_shift_sigma"] > 15
    assert abs(f["centroid_offset_arcsec"] - 21 * 0.01 / 2e-3) < 21 * 0.002 / 2e-3 + 1


def test_too_little_data_gives_nan_not_an_error():
    f = centroid_signal_features(np.arange(10.0), np.zeros(10), np.zeros(10), 3.0, 1.0, 0.1, 1000.0)
    assert np.isnan(f["centroid_shift_pix"]) and f["n_in_centroid"] == 0


def test_no_in_transit_cadences_gives_nan():
    time, col, row = _star(0.0)
    keep = np.abs(phase_days(time, PERIOD, EPOCH)) > DURATION
    t, dc, dr = centroid_residuals(time[keep], col[keep], row[keep])
    f = centroid_signal_features(t, dc, dr, PERIOD, EPOCH, DURATION, 2000.0)
    assert np.isnan(f["centroid_shift_sigma"])


def test_select_centroids_drops_bad_cadences_and_returns_sorted_native_copies():
    from transitlens.features.centroid import select_centroids

    time = np.array([3.0, 1.0, np.nan, 2.0, 2.0, 4.0, 5.0])
    col = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0])
    row = np.arange(7.0)
    quality = np.array([0, 0, 0, 0, 0, 8, 4096])  # bit 8 is masked, 4096 is not
    t, c, r = select_centroids(time, col, row, quality)
    np.testing.assert_array_equal(t, [1.0, 2.0, 3.0, 5.0])
    np.testing.assert_array_equal(c, [2.0, 5.0, 1.0, 7.0])
    np.testing.assert_array_equal(r, [1.0, 4.0, 0.0, 6.0])
    assert t.dtype == np.float64 and t.flags.owndata


def test_select_centroids_rejects_mismatched_lengths():
    import pytest

    from transitlens.features.centroid import select_centroids

    with pytest.raises(ValueError):
        select_centroids(np.zeros(3), np.zeros(3), np.zeros(2), np.zeros(3))


def _signals(period=PERIOD, epoch=EPOCH, depth=2000.0, dp=0.0, de=0.0):
    import pandas as pd

    return pd.DataFrame({
        "toi": [1.01], "tid": [11], "pl_orbper": [period], "pl_tranmid": [epoch + 2457000.0],
        "pl_trandurh": [DURATION * 24], "depth_ppm": [depth],
        "period_shift_rel": [dp], "epoch_shift_over_dur": [de],
    })


def test_two_sectors_are_detrended_separately_and_a_shift_is_found():
    from transitlens.features.centroid import star_centroid_rows, star_residuals

    t1, c1, r1 = _star(0.01, seed=1)
    t2, c2, r2 = _star(0.01, seed=2)
    c2 = c2 + 3.0  # a pointing change between sectors must not matter
    residuals = star_residuals([(t2 + 31.0, c2, r2), (t1, c1, r1)])  # given out of order
    assert np.all(np.diff(residuals[0]) > 0)
    # 31.0 = 10 periods, so sector 2 transits stay on the same ephemeris
    row = star_centroid_rows(residuals, _signals())[0]
    assert row["tid"] == 11 and row["toi"] == 1.01
    assert row["centroid_shift_sigma"] > 8 and abs(row["centroid_shift_pix"] - 0.01) < 0.004


def test_empty_star_gives_nan_rows_not_an_error():
    from transitlens.features.centroid import star_centroid_rows, star_residuals

    row = star_centroid_rows(star_residuals([]), _signals())[0]
    assert np.isnan(row["centroid_shift_pix"]) and row["n_in_centroid"] == 0


def test_refined_ephemeris_undoes_the_stored_shifts():
    from transitlens.features.centroid import refined_ephemeris

    period, epoch = refined_ephemeris(3.0, 2457001.0, 0.1, 1e-4, 0.5)
    assert period == np.float64(3.0 * (1 + 1e-4)) and abs(epoch - (1.0 + 0.05)) < 1e-12
    assert refined_ephemeris(3.0, 1.0, 0.1, np.nan, np.nan) == (3.0, 1.0)


def test_merge_keeps_every_feature_row_and_replaces_old_centroid_columns():
    import pandas as pd

    from transitlens.features.centroid import CENTROID_FEATURES, merge_features

    features = pd.DataFrame({"toi": [1.01, 2.01], "tid": [11, 12], "snr": [9.0, 5.0],
                             "centroid_shift_pix": [99.0, 99.0]})
    centroid = pd.DataFrame({"toi": [1.01], "tid": [11], "centroid_shift_pix": [0.01],
                             "centroid_shift_sigma": [4.0], "centroid_offset_arcsec": [100.0],
                             "n_in_centroid": [50.0]})
    merged = merge_features(features, centroid)
    assert len(merged) == 2 and list(merged["toi"]) == [1.01, 2.01]
    assert merged.loc[0, "centroid_shift_pix"] == 0.01 and np.isnan(merged.loc[1, "centroid_shift_pix"])
    assert set(CENTROID_FEATURES) <= set(merged)