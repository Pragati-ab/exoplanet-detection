import json

import numpy as np
import pandas as pd
import pytest

from transitlens.vetting import checks
from transitlens.vetting.checks import FAIL, INCONCLUSIVE, NOT_RUN, PASS

T = checks.DEFAULT


@pytest.mark.parametrize("value, status", [(20.0, PASS), (7.1, PASS), (6.0, INCONCLUSIVE),
                                            (4.9, FAIL), (None, INCONCLUSIVE),
                                            (float("nan"), INCONCLUSIVE)])
def test_signal_strength(value, status):
    assert checks.signal_strength(value).status == status


@pytest.mark.parametrize("n, status", [(8, PASS), (3, PASS), (2, INCONCLUSIVE), (1, FAIL),
                                       (None, INCONCLUSIVE)])
def test_transit_count(n, status):
    assert checks.transit_coverage(n).status == status


@pytest.mark.parametrize("sigma, status", [(0.5, PASS), (1.99, PASS), (2.5, INCONCLUSIVE),
                                           (3.0, FAIL), (9.0, FAIL), (None, INCONCLUSIVE)])
def test_odd_even(sigma, status):
    assert checks.odd_even(sigma).status == status


@pytest.mark.parametrize("sigma, snr, status", [
    (30.0, 400.0, INCONCLUSIVE),  # huge sigma but a 15% depth difference on a bright star
    (30.0, 60.0, FAIL),  # the depths differ by the full depth
    (5.0, 30.0, FAIL), (1.0, 5.0, PASS), (2.5, 400.0, INCONCLUSIVE)])
def test_odd_even_needs_a_sizeable_difference_when_the_snr_is_known(sigma, snr, status):
    assert checks.odd_even(sigma, snr).status == status


@pytest.mark.parametrize("snr, ratio, status", [
    (-10.0, 0.5, PASS),  # a brightening at phase 0.5 is not an eclipse
    (2.0, 0.9, PASS), (5.0, 0.2, INCONCLUSIVE),
    (27.0, 0.9, FAIL),  # a deep dip at phase 0.5: binary or half-period alias
    (8.0, 0.1, INCONCLUSIVE),  # significant but small: a planet can have a faint secondary
    (None, None, INCONCLUSIVE)])
def test_secondary_eclipse(snr, ratio, status):
    assert checks.secondary_eclipse(snr, ratio).status == status


@pytest.mark.parametrize("ratio, status", [(0.95, PASS), (0.75, PASS), (0.65, INCONCLUSIVE),
                                           (0.4, FAIL), (None, INCONCLUSIVE)])
def test_transit_shape(ratio, status):
    result = checks.transit_shape(ratio)
    assert result.status == status
    assert result.uncertainty is None and (ratio is None or "not estimated" in result.reason)


@pytest.mark.parametrize("ratio, status", [(1.0, PASS), (0.3, PASS), (0.2, INCONCLUSIVE),
                                           (1.7, INCONCLUSIVE), (2.79, FAIL), (0.05, FAIL),
                                           (None, INCONCLUSIVE)])
def test_duration_plausibility(ratio, status):
    assert checks.duration_plausibility(ratio).status == status


def test_duration_reason_says_which_way_it_is_wrong():
    assert "too long" in checks.duration_plausibility(3.0).reason
    assert "too short" in checks.duration_plausibility(0.05).reason


@pytest.mark.parametrize("fraction, status", [(0.0, PASS), (0.3, INCONCLUSIVE), (0.6, FAIL)])
def test_edge_systematics(fraction, status):
    assert checks.systematics_edges(fraction).status == status


def test_momentum_dumps():
    period, epoch, duration = 2.0, 1.0, 0.1
    time_range = (0.0, 20.0)  # transits at 1, 3, 5, ... 19
    assert checks.momentum_dumps(epoch, period, duration, time_range, None).status == NOT_RUN
    assert checks.momentum_dumps(epoch, period, duration, time_range, []).status == PASS
    far = checks.momentum_dumps(epoch, period, duration, time_range, [2.0, 8.0])
    assert far.status == PASS and far.value == 0.0
    four = checks.momentum_dumps(epoch, period, duration, time_range, [1.02, 5.0, 9.05, 13.0])
    assert four.status == INCONCLUSIVE and four.value == pytest.approx(0.4)
    some = checks.momentum_dumps(epoch, period, duration, time_range, [1.0, 3.05, 5.0])
    assert some.status == INCONCLUSIVE and some.value == pytest.approx(0.3)
    six = checks.momentum_dumps(epoch, period, duration, time_range,
                                [1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
    assert six.status == FAIL and six.value == pytest.approx(0.6)


def test_period_alias_from_a_stronger_peak_fails_with_the_ratio_in_the_reason():
    result = checks.period_alias(0.7, 1, 2.0)
    assert result.status == FAIL and "2.00" in result.reason and "#1" in result.reason


@pytest.mark.parametrize("half, status", [(0.70, PASS), (0.85, PASS), (0.95, INCONCLUSIVE), (1.05, FAIL),
                                          (None, INCONCLUSIVE)])
def test_period_alias_from_the_half_period_signal(half, status):
    assert checks.period_alias(half, None, None).status == status


TOIS = pd.DataFrame({
    "tid": [11, 11, 12, 13], "toi": [1.01, 1.02, 2.01, 3.01], "pl_orbper": [3.1, 7.0, 5.0, 2.0],
    "tfopwg_disp": ["CP", "FP", "PC", "FA"],
})


@pytest.mark.parametrize("tic, period, status, fragment", [
    (11, 3.1, PASS, "TOI 1.01 (CP)"),
    (11, 3.105, PASS, "TOI 1.01"),  # within 1 %
    (11, 6.2, PASS, "'double' alias"),  # twice the catalogue period
    (11, 7.0, FAIL, "TOI 1.02 (FP)"),
    (12, 5.0, INCONCLUSIVE, "TOI 2.01 (PC)"),
    (13, 2.0, FAIL, "TOI 3.01 (FA)"),
    (11, 4.4, INCONCLUSIVE, "other TOIs"),
    (99, 3.1, INCONCLUSIVE, "no TOI"),
])
def test_catalogue_crossmatch(tic, period, status, fragment):
    result = checks.catalogue_crossmatch(tic, period, TOIS)
    assert result.status == status and fragment in result.reason


def test_crossmatch_without_a_catalogue_is_not_run():
    assert checks.catalogue_crossmatch(11, 3.1, None).status == NOT_RUN


def test_vet_features_on_the_real_false_positive_from_the_pipeline_run():
    """TOI 566.01 (a known false positive): the checks must say why."""
    row = {"snr": 38.273, "n_transits": 71.0, "odd_even_sigma": 0.158, "secondary_snr": -10.457,
           "secondary_depth_ratio": -0.2, "shape_ratio": 0.612, "duration_ratio": 2.789,
           "edge_frac_in": 0.02}
    by_name = {c.name: c for c in checks.vet_features(row, alias_half=None)}
    assert by_name["signal_strength"].status == PASS
    assert by_name["duration_plausibility"].status == FAIL
    assert by_name["odd_even_depth"].status == PASS
    assert by_name["secondary_eclipse"].status == PASS
    assert by_name["transit_shape"].status == INCONCLUSIVE
    # the doubled-period alias of that star shows a strong "secondary" (the real transits)
    alias = checks.vet_features({**row, "secondary_snr": 26.851, "secondary_depth_ratio": 0.95},
                                possible_alias_of=1, alias_ratio=2.0)
    names = {c.name: c.status for c in alias}
    assert names["secondary_eclipse"] == FAIL and names["period_alias"] == FAIL


def test_missing_values_never_crash_and_are_inconclusive():
    results = checks.vet_features({})
    assert all(c.status == INCONCLUSIVE for c in results if c.name != "period_alias")
    assert len(results) == 8


def test_summary_sentence_and_json():
    results = checks.vet_features({"snr": 30, "n_transits": 10, "odd_even_sigma": 5.0,
                                   "secondary_snr": 0.0, "secondary_depth_ratio": 0.0,
                                   "shape_ratio": 0.9, "duration_ratio": 1.0, "edge_frac_in": 0.0},
                                  alias_half=0.7)
    text = checks.summarise(results)
    assert "7 of 8 checks passed" in text and "failed: odd_even_depth" in text
    json.dumps([c.to_dict() for c in results], allow_nan=False)
    assert np.isfinite([c.value for c in results if c.value is not None]).all()


def test_transits_in_data_gaps_are_not_counted_as_coinciding_with_dumps():
    period, epoch, duration = 2.0, 1.0, 0.1
    time = np.arange(0.0, 20.0, 0.01)
    time = time[~((time > 4.0) & (time < 12.0))]  # transits at 5, 7, 9, 11 are not observed
    dumps = [3.0, 13.0, 15.0]  # on observed transits 3, 13, 15
    both = checks.momentum_dumps(epoch, period, duration, (0.0, 20.0), dumps)
    seen = checks.momentum_dumps(epoch, period, duration, (0.0, 20.0), dumps, observed_time=time)
    assert both.value == pytest.approx(0.3)  # 3 of 10 transit times, gaps included
    assert seen.value == pytest.approx(3 / 6)  # 3 of the 6 observed transits
    assert seen.status == FAIL