import math

import numpy as np
import pytest

from transitlens.preprocess.cadences import (
    QUALITY_BITMASK,
    CadenceReport,
    select_usable,
    summarize,
    usable_mask,
)


def _synthetic():
    """Ten cadences, one case per row."""
    time = np.arange(10, dtype=float)
    flux = 100.0 + np.arange(10, dtype=float)
    flux_err = np.full(10, 0.5)
    quality = np.array([0, 8, 0, 128, 4096, 512, 0, 0, 160, 0])
    time[[1, 6]] = np.nan  # row 1: orbit gap (also flagged 8); row 6: NaN time, QUALITY == 0
    flux[[1, 2]] = np.nan  # row 2: NaN flux although QUALITY == 0
    flux_err[9] = np.nan  # row 9: usable, but with a non-finite error
    # row 0 ok | 3 flag 128 | 4 flag 4096 (not in mask: usable) | 5 flag 512 | 7 ok
    # row 8 flags 32+128
    return time, flux, flux_err, quality


def _select(**overrides):
    time, flux, flux_err, quality = _synthetic()
    args = {
        "tic_id": 123, "sector": 7, "time": time, "flux": flux, "flux_err": flux_err,
        "quality": quality, "crowdsap": 0.98, "flfrcsap": 0.95,
    }
    args.update(overrides)
    return select_usable(**args)


def test_report_counts():
    _, report = _select()
    assert report.sector == 7
    assert report.n_rows == 10
    assert report.n_no_time == 2  # rows 1, 6
    assert report.n_no_flux == 1  # row 2
    assert report.n_flagged == 3  # rows 3, 5, 8
    assert report.n_usable == 4  # rows 0, 4, 7, 9
    assert report.n_usable_bad_err == 1  # row 9
    assert report.usable_fraction == pytest.approx(0.4)


def test_usable_cadences_and_metadata():
    curve, _ = _select()
    np.testing.assert_array_equal(curve.time, [0.0, 4.0, 7.0, 9.0])
    np.testing.assert_array_equal(curve.flux, [100.0, 104.0, 107.0, 109.0])
    assert curve.tic_id == 123
    assert curve.sector == 7
    assert curve.crowdsap == pytest.approx(0.98)
    assert curve.flfrcsap == pytest.approx(0.95)
    assert len(curve) == 4


def test_empty_bitmask_keeps_flagged_cadences_with_finite_data():
    curve, report = _select(bitmask=0)
    assert report.n_flagged == 0
    assert report.n_usable == 7  # rows 0, 3, 4, 5, 7, 8, 9
    assert list(curve.time) == [0.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0]


def test_big_endian_input_becomes_native_copy():
    time, flux, flux_err, quality = _synthetic()
    be_time, be_flux = time.astype(">f8"), flux.astype(">f8")
    be_err, be_quality = flux_err.astype(">f4"), quality.astype(">i4")
    assert not be_time.dtype.isnative  # the situation we get from FITS on little-endian CPUs

    curve, _ = select_usable(
        tic_id=1, sector=1, time=be_time, flux=be_flux, flux_err=be_err, quality=be_quality
    )
    for array in (curve.time, curve.flux, curve.flux_err):
        assert array.dtype == np.float64
        assert array.dtype.isnative
    np.testing.assert_array_equal(curve.time, [0.0, 4.0, 7.0, 9.0])

    # Outputs are copies: changing them must not touch the inputs.
    curve.flux[0] = -1.0
    assert be_flux[0] == 100.0


def test_length_mismatch_raises():
    time, flux, flux_err, quality = _synthetic()
    with pytest.raises(ValueError, match="same length"):
        select_usable(tic_id=1, sector=1, time=time, flux=flux[:-1],
                      flux_err=flux_err, quality=quality)


def test_empty_input():
    empty = np.array([])
    curve, report = select_usable(
        tic_id=1, sector=1, time=empty, flux=empty, flux_err=empty,
        quality=empty.astype(int),
    )
    assert len(curve) == 0
    assert report.n_rows == 0
    assert math.isnan(report.usable_fraction)


def test_usable_mask_function():
    time = np.array([0.0, np.nan, 2.0, 3.0])
    flux = np.array([1.0, 1.0, np.nan, 1.0])
    quality = np.array([0, 0, 0, 512])
    np.testing.assert_array_equal(usable_mask(time, flux, quality), [True, False, False, False])
    # With an empty mask the quality flag no longer matters.
    np.testing.assert_array_equal(
        usable_mask(time, flux, quality, bitmask=0), [True, False, False, True]
    )


def test_report_rejects_counts_that_do_not_add_up():
    with pytest.raises(ValueError, match="do not add up"):
        CadenceReport(
            sector=1, n_rows=10, n_no_time=1, n_no_flux=1,
            n_flagged=1, n_usable=1, n_usable_bad_err=0,
        )


def test_summarize_sorts_by_sector():
    def make(sector, usable):
        return CadenceReport(sector, 10, 10 - usable, 0, 0, usable, 0)

    table = summarize([make(30, 5), make(2, 8)])
    assert list(table["sector"]) == [2, 30]
    assert list(table["usable_%"]) == [80.0, 50.0]


def test_bitmask_is_the_documented_set_of_bits():
    expected_bits = [1, 2, 4, 8, 16, 32, 128, 512, 16384]
    assert sum(expected_bits) == QUALITY_BITMASK == 17087
    for flag in (256, 1024, 2048, 4096, 8192, 32768):  # present in files but not masked
        assert flag & QUALITY_BITMASK == 0


def test_bitmask_matches_lightkurve():
    lightkurve_utils = pytest.importorskip("lightkurve.utils")
    assert QUALITY_BITMASK == lightkurve_utils.TessQualityFlags.DEFAULT_BITMASK