import json

import numpy as np
import pytest

from transitlens.service import payload

PERIOD, EPOCH, DUR = 2.0, 1.0, 0.1


def make(days=27.0, depth=2e-3, seed=0, odd_factor=1.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, days, 2 / 1440)
    flux = 1.0 + 4e-4 * rng.standard_normal(time.size)
    phase = (time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2
    cycle = np.round((time - EPOCH) / PERIOD).astype(int)
    inside = np.abs(phase) < DUR / 2
    flux[inside] -= depth * np.where(cycle[inside] % 2 == 1, odd_factor, 1.0)
    return time, flux


def test_light_curve_is_binned_per_sector_in_ppm_and_stays_small():
    time, flux = make()
    sector = np.where(time < 13.5, 1, 2)
    out = payload.light_curve_payload(time, flux, sector)
    assert [s["sector"] for s in out["sectors"]] == [1, 2]
    first = out["sectors"][0]
    assert len(first["t"]) == len(first["f"]) <= 2500
    assert len(first["t"]) == pytest.approx(13.5 * 48, rel=0.05)  # 30-minute bins
    assert abs(np.median(first["f"])) < 100  # centred on zero ppm
    assert min(first["f"]) < -1000  # the transits are visible
    json.dumps(out, allow_nan=False)


def test_a_long_sector_is_coarsened_to_the_point_limit():
    time = np.arange(0.0, 200.0, 2 / 1440)
    out = payload.light_curve_payload(time, np.ones_like(time), np.ones(time.size, int),
                                      max_points=1000)
    assert len(out["sectors"][0]["t"]) <= 1000 and out["bin_minutes"] > 30


def test_non_finite_cadences_are_dropped():
    time, flux = make()
    flux[::7] = np.nan
    out = payload.light_curve_payload(time, flux, np.ones(time.size, int))
    json.dumps(out, allow_nan=False)
    assert all(v is not None for v in out["sectors"][0]["f"])


def test_fold_points_put_the_dip_at_zero_with_the_right_depth_and_width():
    time, flux = make()
    fold = payload.fold_payload(time, flux, PERIOD, EPOCH, DUR)
    d, y = np.array(fold["points"]["d"]), np.array(fold["points"]["y"])
    assert d.min() >= -PERIOD / 2 and d.max() <= PERIOD / 2
    assert np.mean(y[np.abs(d) < DUR / 4]) == pytest.approx(-2000, rel=0.1)
    assert abs(np.mean(y[np.abs(d) > 2 * DUR])) < 100
    assert fold["half_window_h"] == pytest.approx(3 * DUR * 24, rel=0.01)
    assert fold["scatter_ppm"] == pytest.approx(400, rel=0.1)
    json.dumps(fold, allow_nan=False)


def test_both_the_zoom_and_the_full_orbit_stay_populated_and_are_thinned():
    time, flux = make(days=200.0)
    fold = payload.fold_payload(time, flux, PERIOD, EPOCH, DUR)
    d = np.abs(np.array(fold["points"]["d"]))
    near = (d <= 3 * DUR).sum()
    assert abs(near - 1500) <= 2 and abs((d > 3 * DUR).sum() - 1200) <= 2


def test_odd_and_even_transits_are_flagged_and_differ_in_depth():
    time, flux = make(odd_factor=0.5)
    pts = payload.fold_payload(time, flux, PERIOD, EPOCH, DUR)["points"]
    d, y, odd = (np.array(pts[k]) for k in ("d", "y", "odd"))
    core = np.abs(d) < DUR / 4
    assert np.mean(y[core & (odd == 0)]) == pytest.approx(-2000, rel=0.15)
    assert np.mean(y[core & (odd == 1)]) == pytest.approx(-1000, rel=0.2)


@pytest.mark.parametrize("period, epoch", [(float("nan"), 1.0), (0.0, 1.0), (2.0, float("nan"))])
def test_a_bad_ephemeris_gives_no_fold(period, epoch):
    time, flux = make()
    assert payload.fold_payload(time, flux, period, epoch, DUR) is None


def test_the_window_never_exceeds_half_the_period():
    time, flux = make()
    fold = payload.fold_payload(time, flux, 0.3, EPOCH, 0.2)
    assert fold["half_window_h"] <= 0.15 * 24 + 1e-6


def test_attach_adds_the_light_curve_and_a_fold_per_signal():
    time, flux = make()
    report = {"candidates": [{"period_d": PERIOD, "epoch_btjd": EPOCH, "duration_h": 2.4},
                             {"period_d": None, "epoch_btjd": EPOCH, "duration_h": 2.4}]}
    payload.attach_payloads(report, time, flux, np.ones(time.size, int))
    assert report["lightcurve"]["sectors"] and report["candidates"][0]["fold"]["points"]["d"]
    assert report["candidates"][1]["fold"] is None
    json.dumps(report, allow_nan=False)
