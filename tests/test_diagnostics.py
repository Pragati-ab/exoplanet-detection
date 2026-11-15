import numpy as np

from transitlens.preprocess.detrend import detrend_sector
from transitlens.preprocess.diagnostics import chunk_offsets, edge_offsets
from transitlens.preprocess.normalise import NormalisedSector

CADENCE = 120 / 86400
PERIOD, DURATION, DEPTH = 0.9415, 2.05 / 24, 0.01


def _grid(days):
    return CADENCE * np.arange(int(days / CADENCE))


def _lightcurve(days=8.0, seed=0):
    rng = np.random.default_rng(seed)
    time = _grid(days)
    flux = 1.0 + rng.normal(0.0, 0.001, time.size)
    flux[((time - 0.3) % PERIOD) < DURATION] -= DEPTH
    return time, flux


def test_flat_light_curve_with_transits_has_no_edge_offset():
    time, flux = _lightcurve()
    result = edge_offsets(time, flux)
    assert abs(result.head_ppm) < 400
    assert abs(result.tail_ppm) < 400


def test_a_biased_edge_is_detected_and_the_other_edge_is_not():
    time, flux = _lightcurve()
    flux[time < time[0] + 0.25] += 0.001  # 1000 ppm too high at the start
    result = edge_offsets(time, flux)
    assert 700 < result.head_ppm < 1300
    assert abs(result.tail_ppm) < 400


def test_transits_in_the_edge_zone_do_not_fake_an_offset():
    # Place a transit inside the first edge zone; the clipping must keep it out.
    time = _grid(8.0)
    rng = np.random.default_rng(3)
    flux = 1.0 + rng.normal(0.0, 0.001, time.size)
    flux[(time > 0.05) & (time < 0.05 + DURATION)] -= DEPTH
    result = edge_offsets(time, flux)
    assert abs(result.head_ppm) < 400


def test_too_little_data_returns_none():
    time = _grid(0.2)
    assert edge_offsets(time, np.ones(time.size)) is None
    assert edge_offsets(np.array([]), np.array([])) is None


def test_runs_on_a_detrended_sector_with_a_thermal_ramp():
    time = _grid(8.0)
    rng = np.random.default_rng(5)
    flux = 1.0 + 0.004 * np.exp(-time / 1.5) + rng.normal(0.0, 0.001, time.size)
    flux[((time - 0.3) % PERIOD) < DURATION] -= DEPTH
    sector = NormalisedSector(1, 1, time, flux, np.full(time.size, 0.001), 1.0)
    detrended = detrend_sector(sector, window=1.0)
    start, stop = detrended.segments[0]
    result = edge_offsets(detrended.time[start:stop], detrended.flux[start:stop])
    assert result is not None
    assert np.isfinite(result.head_ppm) and np.isfinite(result.tail_ppm)

# ------------------------------------------------------------ chunk_offsets

def _robust_sigma(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def test_chunk_offsets_on_white_noise_match_the_expected_scatter():
    # 0.25 d = 180 cadences of 1000 ppm noise -> median uncertainty ~ 1.25 * 1000 / sqrt(180)
    time, flux = _lightcurve(days=16.0)
    offsets = chunk_offsets(time, flux)
    assert 50 < len(offsets) <= 64
    assert 50 < _robust_sigma(offsets) < 160


def test_a_biased_stretch_in_the_interior_is_found_by_chunk_offsets():
    time, flux = _lightcurve(days=8.0)
    flux[(time > 3.0) & (time < 3.25)] += 0.001
    offsets = chunk_offsets(time, flux)
    assert offsets.max() > 600


def test_chunk_offsets_returns_empty_for_short_or_empty_input():
    assert chunk_offsets(np.array([]), np.array([])).size == 0
    time = _grid(0.5)
    assert chunk_offsets(time, np.ones(time.size)).size == 0


def test_after_detrending_a_ramp_the_edge_is_worse_than_the_interior():
    time = _grid(12.0)
    rng = np.random.default_rng(7)
    flux = 1.0 + 0.004 * np.exp(-time / 1.5) + rng.normal(0.0, 0.001, time.size)
    flux[((time - 0.3) % PERIOD) < DURATION] -= DEPTH
    sector = NormalisedSector(1, 1, time, flux, np.full(time.size, 0.001), 1.0)
    detrended = detrend_sector(sector, window=1.0)
    edge = edge_offsets(detrended.time, detrended.flux)
    interior = chunk_offsets(detrended.time, detrended.flux)
    assert edge.head_ppm > 300
    assert _robust_sigma(interior) < 200