import numpy as np
import pytest

from transitlens.preprocess.clip import clip_upward
from transitlens.preprocess.detrend import detrend_sector
from transitlens.preprocess.normalise import NormalisedSector

CADENCE = 120 / 86400
PERIOD, DURATION, DEPTH = 0.9415, 2.05 / 24, 0.01


def _grid(start, days):
    return start + CADENCE * np.arange(int(days / CADENCE))


def _detrended(time, flux):
    sector = NormalisedSector(1, 1, time, flux, np.full(time.size, 0.001), 1.0)
    return detrend_sector(sector, window=1.0, max_gap=0.5)


def _noisy_transit_curve(days=16.0, seed=0, start=0.0):
    rng = np.random.default_rng(seed)
    time = _grid(start, days)
    flux = 1.0 + rng.normal(0.0, 0.001, time.size)
    flux[((time - start - 0.3) % PERIOD) < DURATION] -= DEPTH
    return time, flux


def test_upward_spikes_are_removed_and_transits_and_downward_spikes_are_not():
    time, flux = _noisy_transit_curve()
    up = [1500, 5200, 9100]
    down = [2500, 6100, 10000]
    flux[up] += 0.01  # flares / cosmic rays: +10 sigma
    flux[down] -= 0.01
    det = _detrended(time, flux)
    low_before = int((det.flux < 0.995).sum())

    clipped = clip_upward(det)

    assert clipped.n_clipped == 3
    assert len(clipped) == len(det) - 3
    for index in up:
        assert time[index] not in clipped.time
    for index in down:
        assert time[index] in clipped.time
    assert int((clipped.flux < 0.995).sum()) == low_before  # every dip survives


def test_a_transit_only_light_curve_loses_nothing():
    time, flux = _noisy_transit_curve(seed=1)
    det = _detrended(time, flux)
    clipped = clip_upward(det)
    assert clipped.n_clipped == 0
    assert len(clipped) == len(det)


def test_segment_bounds_stay_consistent_after_clipping():
    first = _grid(0.0, 3.0)
    second = _grid(6.0, 3.0)
    time = np.concatenate([first, second])
    rng = np.random.default_rng(2)
    flux = 1.0 + rng.normal(0.0, 0.001, time.size)
    flux[[100, first.size + 200]] += 0.02  # one spike in each segment
    clipped = clip_upward(_detrended(time, flux))

    assert clipped.n_clipped == 2
    assert len(clipped.segments) == 2
    (a1, b1), (a2, b2) = clipped.segments
    assert (a1, b1) == (0, first.size - 1)
    assert (a2, b2) == (b1, len(clipped))
    # each segment still sits on its own side of the gap
    assert clipped.time[b1 - 1] < 3.1
    assert clipped.time[a2] > 5.9
    for array in (clipped.flux, clipped.flux_err, clipped.trend, clipped.edge_distance):
        assert len(array) == len(clipped)


def test_input_is_not_modified():
    time, flux = _noisy_transit_curve(days=8.0)
    flux[2000] += 0.02
    det = _detrended(time, flux)
    n_before, flux_before = len(det), det.flux.copy()
    clip_upward(det)
    assert len(det) == n_before
    np.testing.assert_array_equal(det.flux, flux_before)
    assert det.n_clipped == 0


def test_degenerate_inputs():
    time = _grid(0.0, 2.0)
    constant = _detrended(time, np.ones(time.size))  # zero scatter: nothing is an outlier
    assert clip_upward(constant) is constant
    empty = _detrended(_grid(0.0, 10 * CADENCE), np.ones(10))  # all segments dropped
    assert len(empty) == 0
    assert clip_upward(empty) is empty
    with pytest.raises(ValueError, match="n_sigma"):
        clip_upward(constant, n_sigma=0)


def test_a_lower_threshold_removes_more():
    time, flux = _noisy_transit_curve(days=8.0, seed=4)
    det = _detrended(time, flux)
    assert clip_upward(det, n_sigma=2.0).n_clipped > clip_upward(det, n_sigma=5.0).n_clipped