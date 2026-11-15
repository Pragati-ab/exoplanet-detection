import numpy as np
import pytest

from transitlens.preprocess.detrend import detrend_sector, running_median
from transitlens.preprocess.normalise import NormalisedSector

CADENCE = 120 / 86400
PERIOD = 0.9415  # days, like WASP-18 b
DURATION = 2.05 / 24  # days
DEPTH = 0.01


def _grid(start, days):
    return start + CADENCE * np.arange(int(days / CADENCE))


def _sector(time, flux, flux_err=None):
    flux = np.asarray(flux, dtype=float)
    err = np.full_like(flux, 0.001) if flux_err is None else flux_err
    return NormalisedSector(tic_id=1, sector=1, time=time, flux=flux, flux_err=err, scale=1.0)


def _transits(time):
    """Boolean mask of in-transit cadences for a periodic box transit."""
    phase = (time - 0.3) % PERIOD
    return phase < DURATION


# ------------------------------------------------------------ running_median

def test_constant_flux_gives_constant_trend():
    time = _grid(0.0, 3.0)
    trend = running_median(time, np.full(time.size, 5.0), window=1.0)
    np.testing.assert_array_equal(trend, 5.0)


def test_matches_a_brute_force_median_on_irregular_times():
    rng = np.random.default_rng(1)
    time = np.sort(rng.uniform(0, 5, 400))  # irregular spacing with natural gaps
    flux = rng.normal(1.0, 0.01, time.size)
    window = 0.8
    trend = running_median(time, flux, window)
    for i in range(time.size):
        inside = np.abs(time - time[i]) <= window / 2
        assert trend[i] == pytest.approx(np.median(flux[inside]))


def test_linear_ramp_is_followed_in_the_interior():
    time = _grid(0.0, 4.0)
    flux = 1.0 + 0.01 * time  # smooth slow trend
    trend = running_median(time, flux, window=0.4321)
    interior = (time > 0.5) & (time < 3.5)
    np.testing.assert_allclose(trend[interior], flux[interior], atol=2e-6)


def test_window_is_in_days_so_missing_cadences_do_not_stretch_it():
    time = np.concatenate([_grid(0.0, 1.0), _grid(1.4, 1.0)])  # 0.4 d hole
    flux = np.concatenate([np.full(_grid(0.0, 1.0).size, 1.0), np.full(_grid(1.4, 1.0).size, 3.0)])
    trend = running_median(time, flux, window=0.2)
    # Window half-width 0.1 d: a point just before the hole sees only 1.0s, just after only 3.0s.
    assert trend[np.argmin(np.abs(time - 0.95))] == 1.0
    assert trend[np.argmin(np.abs(time - 1.45))] == 3.0


def test_input_validation():
    time = _grid(0.0, 1.0)
    flux = np.ones(time.size)
    with pytest.raises(ValueError, match="window"):
        running_median(time, flux, 0)
    with pytest.raises(ValueError, match="same length"):
        running_median(time, flux[:-1], 1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        running_median(time[::-1], flux, 1.0)
    bad = flux.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        running_median(time, bad, 1.0)
    assert running_median(np.array([]), np.array([]), 1.0).size == 0


# ----------------------------------------------------- transit preservation

def _noisy_transit_lightcurve(seed=0):
    rng = np.random.default_rng(seed)
    time = _grid(0.0, 8.0)
    flux = 1.0 + rng.normal(0.0, 0.001, time.size)
    in_transit = _transits(time)
    flux[in_transit] -= DEPTH
    return time, flux, in_transit


def test_one_day_window_preserves_a_two_hour_transit():
    time, flux, in_transit = _noisy_transit_lightcurve()
    result = detrend_sector(_sector(time, flux), window=1.0)
    recovered = 1.0 - np.mean(result.flux[in_transit])
    assert recovered == pytest.approx(DEPTH, rel=0.05)  # within 5 % of the injected 1 %


def test_window_shorter_than_the_transit_erases_it():
    time, flux, in_transit = _noisy_transit_lightcurve()
    result = detrend_sector(_sector(time, flux), window=0.5 * DURATION)
    recovered = 1.0 - np.mean(result.flux[in_transit])
    assert recovered < 0.2 * DEPTH  # most of the transit has been divided away


def test_survival_of_the_transit_depth_falls_as_the_window_shrinks():
    # Measured values: 24 h -> 99 %, 3 x duration -> 94 %, 2 x -> 48 %, 1.5 x -> 10 %.
    time, flux, in_transit = _noisy_transit_lightcurve()

    def surviving_fraction(window):
        result = detrend_sector(_sector(time, flux), window=window)
        return (1.0 - np.mean(result.flux[in_transit])) / DEPTH

    assert surviving_fraction(3 * DURATION) > 0.90
    assert 0.35 < surviving_fraction(2 * DURATION) < 0.65
    assert surviving_fraction(1.5 * DURATION) < 0.25


def test_out_of_transit_flux_is_flat_after_detrending_a_ramp():
    time = _grid(0.0, 6.0)
    ramp = 1.0 + 0.004 * np.exp(-time / 1.5)  # thermal-ramp-like decay
    flux = ramp.copy()
    in_transit = _transits(time)
    flux[in_transit] -= DEPTH
    result = detrend_sector(_sector(time, flux), window=1.0)
    away_from_edges = (~in_transit) & (time > 1.0) & (time < 5.0)
    assert np.max(np.abs(result.flux[away_from_edges] - 1.0)) < 5e-4


# ----------------------------------------------------------- segments etc.

def test_each_segment_is_detrended_independently_across_a_gap():
    first = _grid(0.0, 3.0)
    second = _grid(6.0, 3.0)
    time = np.concatenate([first, second])
    flux = np.concatenate([np.full(first.size, 1.00), np.full(second.size, 1.02)])  # a step
    result = detrend_sector(_sector(time, flux), window=1.0, max_gap=0.5)
    np.testing.assert_allclose(result.flux, 1.0, atol=1e-12)
    assert len(result.segments) == 2
    assert result.segments[0][1] == result.segments[1][0] == first.size

def test_edge_distance_is_zero_at_segment_ends_and_peaks_in_the_middle():
    first = _grid(0.0, 3.0)
    second = _grid(6.0, 3.0)
    time = np.concatenate([first, second])
    result = detrend_sector(_sector(time, np.ones(time.size)), max_gap=0.5)
    (a1, b1), (a2, b2) = result.segments
    for index in (a1, b1 - 1, a2, b2 - 1):
        assert result.edge_distance[index] == 0.0
    assert len(result.edge_distance) == len(result)
    assert result.edge_distance.max() == pytest.approx(1.5, abs=CADENCE)
    assert result.edge_distance[(a1 + b1) // 2] == pytest.approx(1.5, abs=0.01)

def test_gap_below_max_gap_is_bridged_not_split():
    time = np.concatenate([_grid(0.0, 2.0), _grid(2.2, 2.0)])  # 0.2 d hole
    result = detrend_sector(_sector(time, np.ones(time.size)), max_gap=0.5)
    assert len(result.segments) == 1


def test_short_segments_are_dropped_and_counted():
    time = np.concatenate([_grid(0.0, 2.0), _grid(5.0, 30 * CADENCE)])  # 30 cadences island
    result = detrend_sector(_sector(time, np.ones(time.size)), min_points=50)
    assert result.n_dropped == 30
    assert len(result) == _grid(0.0, 2.0).size
    assert len(result.segments) == 1


def test_everything_dropped_gives_an_empty_result():
    time = _grid(0.0, 20 * CADENCE)
    result = detrend_sector(_sector(time, np.ones(time.size)), min_points=50)
    assert len(result) == 0
    assert result.n_dropped == time.size
    assert result.segments == ()
    assert result.edge_distance.size == 0


def test_errors_are_divided_by_the_trend_and_inputs_are_not_modified():
    time = _grid(0.0, 2.0)
    flux = np.full(time.size, 2.0)
    err = np.full(time.size, 0.02)
    sector = _sector(time, flux, err)
    flux_before = sector.flux.copy()
    result = detrend_sector(sector)
    np.testing.assert_allclose(result.trend, 2.0)
    np.testing.assert_allclose(result.flux, 1.0)
    np.testing.assert_allclose(result.flux_err, 0.01)
    np.testing.assert_array_equal(sector.flux, flux_before)
    assert (result.tic_id, result.sector, result.window) == (1, 1, 1.0)


def test_nonpositive_trend_raises():
    time = _grid(0.0, 2.0)
    with pytest.raises(ValueError, match="non-positive trend"):
        detrend_sector(_sector(time, np.full(time.size, -1.0)))