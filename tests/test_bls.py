import numpy as np
import pytest

from transitlens.search import bls

CADENCE = 2.0 / 1440.0


def _light_curve(period=3.1, epoch=1.2, duration=0.1, depth=2e-3, noise=5e-4, days=27.0,
                 seed=0, gap=True, sign=-1.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, days, CADENCE)
    if gap:
        time = time[~((time > 13.0) & (time < 14.2))]
    flux = 1.0 + noise * rng.standard_normal(time.size)
    if period:
        phase = (time - epoch + 0.5 * period) % period - 0.5 * period
        flux[np.abs(phase) < 0.5 * duration] += sign * depth
    return time, flux


def test_period_grid_covers_the_range_and_limits_phase_drift():
    baseline = 27.0
    grid = bls.period_grid(baseline)
    assert grid[0] == pytest.approx(0.5, rel=1e-3) and grid[-1] == pytest.approx(13.5, rel=1e-3)
    assert np.all(np.diff(grid) > 0)
    drift = np.diff(grid) * baseline / grid[:-1]  # days of phase slip over the whole baseline
    shortest = bls.DURATION_FACTORS.min() * bls.reference_duration(grid[:-1])
    assert np.all(drift <= shortest / bls.OVERSAMPLE * 1.01)  # finite steps: within 1 %


def test_period_grid_is_capped_and_validated():
    assert bls.period_grid(1000.0)[-1] <= bls.MAX_PERIOD * 1.001
    with pytest.raises(ValueError):
        bls.period_grid(0.5)  # baseline too short for even 0.5 d with two transits
    with pytest.raises(ValueError):
        bls.period_grid(-1.0)


def test_bin_light_curve_averages_and_drops_empty_bins():
    time = np.array([0.0, 0.001, 0.002, 0.1, 0.101])
    flux = np.array([1.0, 3.0, 2.0, 5.0, 7.0])
    t, f, n = bls.bin_light_curve(time, flux, width=0.01)
    np.testing.assert_allclose(f, [2.0, 6.0])
    np.testing.assert_allclose(n, [3.0, 2.0])
    np.testing.assert_allclose(t, [0.001, 0.1005])


@pytest.mark.parametrize("period, epoch, duration, depth, seed, days", [
    (3.1, 1.2, 0.10, 2e-3, 0, 27.0),
    (0.8, 0.3, 0.05, 1e-3, 3, 27.0),
    (12.0, 4.0, 0.22, 3e-3, 4, 27.0),
])
def test_recovers_an_injected_transit(period, epoch, duration, depth, seed, days):
    time, flux = _light_curve(period, epoch, duration, depth, seed=seed, days=days)
    best = bls.bls_search(time, flux).best
    assert best is not None
    assert best.period == pytest.approx(period, rel=0.005)
    shift = (best.epoch - epoch + 0.5 * period) % period - 0.5 * period
    assert abs(shift) < 0.5 * duration
    assert best.duration_h == pytest.approx(24 * duration, rel=0.25)
    assert best.depth_ppm == pytest.approx(1e6 * depth, rel=0.15)
    assert best.snr > 20 and best.n_transits >= 2


def test_four_sectors_with_a_shallow_transit():
    time = np.concatenate([np.arange(0.0, 27.0, CADENCE) + 30.0 * k for k in range(4)])
    rng = np.random.default_rng(1)
    flux = 1.0 + 5e-4 * rng.standard_normal(time.size)
    phase = (time - 1.2 + 1.55) % 3.1 - 1.55
    flux[np.abs(phase) < 0.05] -= 1e-3
    best = bls.bls_search(time, flux).best
    assert best.period == pytest.approx(3.1, rel=0.002)
    assert best.n_transits >= 30


def test_pure_noise_gives_a_low_signal_to_noise():
    for seed in range(3):
        time, flux = _light_curve(period=None, seed=seed)
        result = bls.bls_search(time, flux)
        assert result.best.snr < 7.5


def test_brightenings_are_not_found_as_transits():
    dip = bls.bls_search(*_light_curve()).best
    bump = bls.bls_search(*_light_curve(sign=+1.0)).best  # same signal, but it brightens
    # A periodic bump can leave a weak, wide apparent dip at a harmonic period (the rest of
    # the light curve sits slightly below the bump), but nothing like the real transit.
    assert bump.snr < 0.25 * dip.snr
    assert bump.period != pytest.approx(3.1, rel=0.01)


def test_alias_structure_of_a_clean_signal():
    time, flux = _light_curve()
    result = bls.bls_search(time, flux)
    assert set(result.aliases) == {"1/3", "1/2", "2/3", "3/2", "2", "3"}
    assert 0.3 < result.aliases["2"] < 0.95  # twice the period still catches half the transits
    assert 0.3 < result.aliases["1/2"] < 0.95
    assert np.isnan(result.aliases["3"]) or result.aliases["3"] < 1.0  # grid ends at 13.5 d
    assert result.best.period < result.periods[-1]


def test_a_single_deep_dip_is_not_reported_as_a_periodic_signal():
    time = np.arange(0.0, 27.0, CADENCE)
    rng = np.random.default_rng(2)
    flux = 1.0 + 5e-4 * rng.standard_normal(time.size)
    flux[np.abs(time - 10.0) < 0.1] -= 5e-3
    result = bls.bls_search(time, flux)
    assert all(c.n_transits >= 2 for c in result.candidates)


def test_candidates_are_distinct_and_sorted_by_snr():
    time, flux = _light_curve()
    candidates = bls.bls_search(time, flux, n_candidates=5).candidates
    assert [c.snr for c in candidates] == sorted((c.snr for c in candidates), reverse=True)
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            assert abs(a.period / b.period - 1.0) >= bls.DISTINCT_PEAK_SEPARATION


def test_count_transits_ignores_gaps_and_partial_coverage():
    time = np.arange(0.0, 20.0, CADENCE)  # centres at 0.5, 5.5, 10.5, 15.5
    gap = ~((time > 4.0) & (time < 6.5))  # removes the transit at 5.5 entirely
    assert bls.count_transits(time, 5.0, 0.5, 0.1) == 4
    assert bls.count_transits(time[gap], 5.0, 0.5, 0.1) == 3
    late = time[time > 10.52]  # the transit at 10.5 loses more than half of its cadences
    assert bls.count_transits(late, 5.0, 0.5, 0.1) == 1


def test_bad_input_is_rejected():
    time, flux = _light_curve()
    with pytest.raises(ValueError):
        bls.bls_search(time[:100], flux[:100])
    with pytest.raises(ValueError):
        bls.bls_search(time, flux[:-1])
    bad = flux.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError):
        bls.bls_search(time, bad)
    with pytest.raises(ValueError):
        bls.bls_search(time[::-1], flux)
    with pytest.raises(ValueError):
        bls.bls_search(time, np.ones_like(flux))


def test_agrees_with_astropy_on_the_best_period():
    timeseries = pytest.importorskip("astropy.timeseries")
    time, flux = _light_curve()
    periods = bls.period_grid(float(time[-1] - time[0]))
    model = timeseries.BoxLeastSquares(time, flux, dy=np.full(time.size, 5e-4))
    power = model.power(periods, [0.05, 0.1, 0.15, 0.2], objective="snr")
    ours = bls.bls_search(time, flux).best
    assert ours.period == pytest.approx(power.period[np.argmax(power.power)], rel=0.01)


def test_figure_is_written(tmp_path):
    from transitlens.search import plots

    time, flux = _light_curve()
    plots.plot_result(bls.bls_search(time, flux), time, flux, tmp_path / "bls.png")
    assert (tmp_path / "bls.png").stat().st_size > 5000


def _sectors(offsets, period=3.1, epoch=1.2, duration=0.1, depth=2e-3, seed=5, noise=5e-4):
    """27-day sectors starting at the given offsets, one signal on a single ephemeris."""
    rng = np.random.default_rng(seed)
    time = np.concatenate([np.arange(0.0, 27.0, CADENCE) + off for off in offsets])
    flux = 1.0 + noise * rng.standard_normal(time.size)
    phase = (time - epoch + 0.5 * period) % period - 0.5 * period
    flux[np.abs(phase) < 0.5 * duration] -= depth
    return time, flux


def test_sectors_years_apart_are_searched_in_two_stages_and_stay_coherent():
    import time as clock

    time, flux = _sectors([0.0, 800.0, 2000.0])  # baseline about 2,027 d
    started = clock.perf_counter()
    result = bls.bls_search(time, flux)
    assert clock.perf_counter() - started < 120
    assert result.baseline_d > 2000 and result.search_baseline_d < 30
    assert len(result.periods) < 20_000  # the grid follows the 27-day block, not 2,000 days
    best = result.best
    # one step of the fine grid is 0.25 * d * P / baseline = 3.8e-5 d; 650 cycles then drift 0.025 d
    assert best.period == pytest.approx(3.1, abs=5e-5)
    shift = (best.epoch - 1.2 + 1.55) % 3.1 - 1.55
    assert abs(shift) < 0.02
    assert best.n_transits >= 24 and best.depth_ppm == pytest.approx(2000, rel=0.1)


def test_the_largest_block_is_searched_when_blocks_differ_in_size():
    time, flux = _sectors([0.0, 40.0, 900.0])  # a two-sector block and a single sector
    result = bls.bls_search(time, flux)
    assert 60 < result.search_baseline_d < 70
    assert result.best.period == pytest.approx(3.1, abs=5e-5)


def test_match_period_finds_the_period_or_a_simple_multiple():
    def candidate(period):
        return bls.Candidate(period, 0.0, 2.0, 1000.0, 10.0, 5, 5.0)

    found = [candidate(3.1), candidate(1.55), candidate(7.7)]
    assert bls.match_period(found, 3.1) == (0, "same")
    assert bls.match_period(found, 3.105) == (0, "same")  # within 1 %
    assert bls.match_period(found, 6.2) == (0, "half")  # catalogue is twice the BLS period
    assert bls.match_period(found, 1.55) == (0, "double")  # first hit is 3.1 = 2 x 1.55
    assert bls.match_period(found, 5.0) is None
