import numpy as np
import pytest

from transitlens.preprocess.cadences import CadenceReport, SectorLightCurve
from transitlens.preprocess.detrend import detrend_sector
from transitlens.preprocess.normalise import normalise_sector
from transitlens.preprocess.pipeline import (
    PipelineConfig,
    SectorLog,
    log_table,
    process_sector,
    process_star,
    stitch,
)

CADENCE = 120 / 86400
EXTRA_ROWS = (10, 15, 5)  # no_time, no_flux, flagged cadences that were already removed


def _grid(start, days):
    return start + CADENCE * np.arange(int(days / CADENCE))


def _curve(sector, start, tic=7, seed=0, spikes=(), island=0):
    """Two orbit-like blocks with a 1.5 d gap, optionally spikes and a tiny isolated island."""
    rng = np.random.default_rng(seed)
    blocks = [_grid(start, 3.0), _grid(start + 4.5, 3.0)]
    if island:
        blocks.append(start + 20.0 + CADENCE * np.arange(island))
    time = np.concatenate(blocks)
    flux = 50000.0 * (1.0 + rng.normal(0.0, 0.001, time.size))
    for index in spikes:
        flux[index] *= 1.02
    err = np.full(time.size, 50.0)
    return SectorLightCurve(tic, sector, time, flux, err, crowdsap=0.98, flfrcsap=0.95)


def _report(curve):
    no_time, no_flux, flagged = EXTRA_ROWS
    return CadenceReport(
        sector=curve.sector, n_rows=len(curve) + sum(EXTRA_ROWS), n_no_time=no_time,
        n_no_flux=no_flux, n_flagged=flagged, n_usable=len(curve), n_usable_bad_err=0,
    )


# ------------------------------------------------------------ process_sector

def test_log_accounts_for_every_cadence():
    curve = _curve(1, 0.0)
    detrended, log = process_sector(curve, _report(curve))
    assert log.n_rows == len(curve) + 30
    assert (log.n_no_time, log.n_no_flux, log.n_flagged) == EXTRA_ROWS
    assert log.n_short_segments == 0
    assert log.n_clipped == 0
    assert log.n_final == len(detrended) == len(curve)
    assert log.n_segments == 2
    assert log.scale == pytest.approx(50000.0, rel=0.01)
    assert (log.crowdsap, log.flfrcsap) == (0.98, 0.95)
    assert log.final_fraction == pytest.approx(len(curve) / (len(curve) + 30))


def test_spikes_and_short_islands_are_counted_in_the_log():
    curve = _curve(1, 0.0, spikes=(500, 3000), island=30)
    detrended, log = process_sector(curve, _report(curve))
    assert log.n_short_segments == 30
    assert log.n_clipped == 2
    assert log.n_final == len(detrended) == len(curve) - 32
    assert log.n_segments == 2


def test_an_empty_sector_gives_a_log_row_and_no_data():
    empty = SectorLightCurve(7, 4, np.array([]), np.array([]), np.array([]), None, None)
    report = CadenceReport(4, 100, 60, 40, 0, 0, 0)
    detrended, log = process_sector(empty, report)
    assert detrended is None
    assert (log.n_final, log.n_segments, log.scale) == (0, 0, None)
    assert log.final_fraction == 0.0


def test_mismatched_report_is_rejected():
    curve = _curve(1, 0.0)
    wrong_sector = CadenceReport(2, len(curve), 0, 0, 0, len(curve), 0)
    with pytest.raises(ValueError, match="does not match"):
        process_sector(curve, wrong_sector)
    # A self-consistent report, but for 5 more usable cadences than the curve has.
    wrong_count = CadenceReport(1, len(curve) + 5, 0, 0, 0, len(curve) + 5, 0)
    with pytest.raises(ValueError, match="does not match"):
        process_sector(curve, wrong_count)


def test_sector_log_rejects_counts_that_do_not_add_up():
    with pytest.raises(ValueError, match="rows"):
        SectorLog(1, 100, 1, 1, 1, 0, 0, 50, 1, 1.0, None, None)


def test_config_is_used():
    curve = _curve(1, 0.0, spikes=(500,))
    _, strict = process_sector(curve, _report(curve), PipelineConfig(clip_sigma=1.0))
    _, loose = process_sector(curve, _report(curve), PipelineConfig(clip_sigma=50.0))
    assert strict.n_clipped > 100
    assert loose.n_clipped == 0


# --------------------------------------------------------------------- stitch

def _detrended_sector(sector, start, tic=7):
    curve = _curve(sector, start, tic=tic)
    return detrend_sector(normalise_sector(curve))


def test_stitch_orders_sectors_and_labels_cadences():
    late = _detrended_sector(2, 100.0)
    early = _detrended_sector(1, 0.0)
    stitched = stitch([late, early])  # deliberately out of order
    assert len(stitched) == len(early) + len(late)
    assert np.all(np.diff(stitched.time) > 0)
    assert list(np.unique(stitched.sector)) == [1, 2]
    assert stitched.sector[0] == 1 and stitched.sector[-1] == 2
    assert (stitched.sector == 1).sum() == len(early)
    assert stitched.tic_id == 7
    for array in (stitched.flux, stitched.flux_err, stitched.edge_distance):
        assert len(array) == len(stitched)


def test_stitch_rejects_bad_input():
    with pytest.raises(ValueError, match="no usable data"):
        stitch([])
    with pytest.raises(ValueError, match="different stars"):
        stitch([_detrended_sector(1, 0.0, tic=7), _detrended_sector(2, 100.0, tic=8)])
    with pytest.raises(ValueError, match="overlap"):
        stitch([_detrended_sector(1, 0.0), _detrended_sector(2, 1.0)])


# ---------------------------------------------------------------- process_star

def test_process_star_end_to_end_with_an_empty_sector():
    c1, c2 = _curve(2, 100.0, seed=1), _curve(1, 0.0, seed=2, spikes=(700,))
    empty = SectorLightCurve(7, 3, np.array([]), np.array([]), np.array([]), None, None)
    loaded = [(c1, _report(c1)), (empty, CadenceReport(3, 50, 50, 0, 0, 0, 0)),
              (c2, _report(c2))]
    stitched, logs = process_star(loaded)

    assert [log.sector for log in logs] == [1, 2, 3]  # sorted, empty sector still logged
    assert len(stitched) == sum(log.n_final for log in logs)
    assert set(np.unique(stitched.sector)) == {1, 2}
    assert logs[0].n_clipped == 1

    table = log_table(logs)
    assert list(table["sector"]) == [1, 2, 3]
    assert table.loc[2, "final_%"] == 0.0
    assert {"n_rows", "n_final", "n_clipped", "n_short_segments", "final_%"} <= set(table.columns)


def test_process_star_with_no_usable_data_raises():
    empty = SectorLightCurve(7, 3, np.array([]), np.array([]), np.array([]), None, None)
    with pytest.raises(ValueError, match="no usable data"):
        process_star([(empty, CadenceReport(3, 50, 50, 0, 0, 0, 0))])