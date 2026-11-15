import numpy as np
import pytest

from transitlens.preprocess.cadences import SectorLightCurve
from transitlens.preprocess.normalise import normalise_sector
from transitlens.preprocess.segments import find_segments

CADENCE = 120 / 86400


def _times(*blocks):
    """Concatenate blocks of (start_day, n_cadences) into one time array."""
    return np.concatenate([start + CADENCE * np.arange(n) for start, n in blocks])


# ---------------------------------------------------------------- segments

def test_no_gap_gives_one_segment():
    time = _times((0.0, 500))
    assert find_segments(time) == [(0, 500)]


def test_long_gap_splits_and_covers_every_point_once():
    time = _times((0.0, 300), (5.0, 200))  # 4.6 d gap between the blocks
    segments = find_segments(time, max_gap=0.5)
    assert segments == [(0, 300), (300, 500)]
    assert sum(stop - start for start, stop in segments) == len(time)


def test_gap_below_threshold_is_bridged_and_gap_of_exactly_threshold_is_not_split():
    bridged = _times((0.0, 100), (0.5, 100))  # ~0.36 d gap
    assert len(find_segments(bridged, max_gap=0.5)) == 1
    exact = np.array([0.0, 0.5, 1.0])  # steps of exactly max_gap
    assert find_segments(exact, max_gap=0.5) == [(0, 3)]
    assert find_segments(exact, max_gap=0.4) == [(0, 1), (1, 2), (2, 3)]


def test_sector_like_layout_with_a_short_middle_segment():
    # Mimics sector 106: two long gaps leave a short segment between them.
    time = _times((0.0, 3000), (10.0, 1500), (15.0, 3000))
    segments = find_segments(time)
    assert [stop - start for start, stop in segments] == [3000, 1500, 3000]


def test_edge_cases():
    assert find_segments(np.array([])) == []
    assert find_segments(np.array([3.0])) == [(0, 1)]
    with pytest.raises(ValueError, match="strictly increasing"):
        find_segments(np.array([0.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        find_segments(np.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        find_segments(np.array([0.0, np.nan, 1.0]))
    with pytest.raises(ValueError, match="max_gap"):
        find_segments(np.array([0.0, 1.0]), max_gap=0)


# --------------------------------------------------------------- normalise

def _curve(flux, flux_err=None):
    flux = np.asarray(flux, dtype=float)
    err = np.full_like(flux, 2.0) if flux_err is None else np.asarray(flux_err, dtype=float)
    return SectorLightCurve(
        tic_id=42, sector=3, time=np.arange(len(flux), dtype=float),
        flux=flux, flux_err=err, crowdsap=0.98, flfrcsap=0.95,
    )


def test_median_becomes_one_and_scale_is_kept():
    curve = _curve([100.0, 200.0, 300.0, 400.0, 500.0])
    result = normalise_sector(curve)
    assert result.scale == 300.0
    assert np.median(result.flux) == 1.0
    np.testing.assert_allclose(result.flux, [1 / 3, 2 / 3, 1.0, 4 / 3, 5 / 3])
    assert (result.tic_id, result.sector, len(result)) == (42, 3, 5)


def test_errors_use_the_same_scale_and_normalisation_is_reversible():
    curve = _curve([100.0, 200.0, 300.0, 400.0, 500.0])
    result = normalise_sector(curve)
    np.testing.assert_allclose(result.flux_err, 2.0 / 300.0)
    np.testing.assert_allclose(result.flux * result.scale, curve.flux)
    np.testing.assert_allclose(result.flux_err * result.scale, curve.flux_err)


def test_input_is_not_modified():
    curve = _curve([100.0, 200.0, 300.0])
    flux_before, time_before = curve.flux.copy(), curve.time.copy()
    result = normalise_sector(curve)
    result.time[0] = -99.0  # the output time array must be a copy
    np.testing.assert_array_equal(curve.flux, flux_before)
    np.testing.assert_array_equal(curve.time, time_before)


@pytest.mark.parametrize("flux", [[], [0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]])
def test_bad_input_raises(flux):
    with pytest.raises(ValueError):
        normalise_sector(_curve(flux))