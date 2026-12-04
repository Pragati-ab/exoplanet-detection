import json

import joblib
import numpy as np
import pandas as pd
import pytest

from transitlens.features import transit
from transitlens.pipeline import analyse
from transitlens.preprocess.pipeline import PipelineConfig, StitchedLightCurve

CADENCE = 2.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.1, 1.2, 0.10
STELLAR = {"tmag": 10.0, "teff": 5800.0, "logg": 4.4, "rad": 1.0}


class FakeModel:
    """Probability grows with the transit SNR; stands in for the saved calibrated model."""

    def predict_proba(self, frame):
        return np.clip(frame["snr"].to_numpy() / 100.0, 0.0, 1.0)


def _lc(days=27.0, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, days, CADENCE)
    flux = 1.0 + 5e-4 * rng.standard_normal(time.size)
    if signal:
        flux[np.abs(transit.phase_days(time, PERIOD, EPOCH)) < DURATION / 2] -= 2e-3
    return StitchedLightCurve(
        tic_id=11, time=time, flux=flux, flux_err=np.full(time.size, 5e-4),
        sector=np.ones(time.size, dtype=int), edge_distance=np.full(time.size, 5.0),
        config=PipelineConfig(),
    )


def test_a_planet_like_signal_is_found_scored_and_explained():
    report, result = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    first = report.candidates[0]
    assert first.rank == 1 and first.period_d == pytest.approx(PERIOD, rel=0.005)
    assert first.usable and 0.2 < first.probability <= 1.0
    assert first.n_transits >= 8 and first.depth_ppm == pytest.approx(2000, rel=0.2)
    assert set(transit.ALL_FEATURES) <= set(first.features)
    assert first.features["period_d"] == pytest.approx(first.period_d)
    assert set(first.aliases) == {"1/3", "1/2", "2/3", "3/2", "2", "3"}
    assert report.stellar == STELLAR and report.n_sectors == 1 and result is not None
    assert any("not the probability that a planet exists" in note for note in report.notes)


def test_aliases_of_a_stronger_peak_are_flagged_not_hidden():
    report, _ = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    flagged = [c for c in report.candidates if c.possible_alias_of == 1]
    assert flagged, "double or half of the best period should appear among the peaks"
    for candidate in flagged:
        assert any(abs(candidate.alias_ratio / r - 1) < 0.01 for r in analyse.ALIAS_RATIOS)
    assert report.candidates[0].possible_alias_of is None


def test_find_alias_of():
    assert analyse.find_alias_of([3.1, 6.2, 1.55, 7.0, 3.1 * 2 / 3]) == [
        (None, None), (1, pytest.approx(2.0)), (1, pytest.approx(0.5)), (None, None),
        (1, pytest.approx(2 / 3)),
    ]


def test_pure_noise_still_gives_a_report_with_low_signal_to_noise():
    report, _ = analyse.analyse_light_curve(_lc(signal=False), 11, STELLAR,
                                            FakeModel().predict_proba)
    assert report.candidates and report.candidates[0].snr < 7.5


def test_too_little_data_gives_a_note_not_an_exception():
    report, result = analyse.analyse_light_curve(_lc(days=1.0), 11, STELLAR,
                                                 FakeModel().predict_proba)
    assert result is None and report.candidates == []
    assert any("could not run" in note for note in report.notes)


def test_missing_stellar_parameters_are_reported():
    nan = {k: float("nan") for k in STELLAR}
    report, _ = analyse.analyse_light_curve(_lc(), 11, nan, FakeModel().predict_proba)
    assert any("No stellar parameters" in note for note in report.notes)
    assert report.candidates[0].usable  # the model tolerates missing stellar values


def test_unmeasurable_candidates_get_no_probability(monkeypatch):
    real = analyse.star_rows

    def patched(lc, signals, crowdsap=None):
        rows = real(lc, signals, crowdsap)
        rows[0]["usable"], rows[0]["reason"] = False, "too_few_points"
        return rows

    monkeypatch.setattr(analyse, "star_rows", patched)
    report, _ = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    assert report.candidates[0].probability is None
    assert report.candidates[0].reason == "too_few_points"
    assert report.candidates[1].probability is not None


def test_report_is_strict_json():
    report, _ = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    text = json.dumps(report.to_dict(), allow_nan=False)  # no NaN or Infinity anywhere
    assert json.loads(text)["tic_id"] == 11


def _bundle(tmp_path, mode="blind"):
    path = tmp_path / "model.joblib"
    joblib.dump({"model": FakeModel(), "features": ["snr"], "mode": mode}, path)
    return path


def test_analyse_star_chains_download_lookup_search_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(analyse, "_stitch_files", lambda files: (_lc(), 0.97, len(files)))
    monkeypatch.setattr(analyse, "_tic_parameters", lambda tic: STELLAR)
    report, result, lc = analyse.analyse_star(
        11, _bundle(tmp_path), files=[tmp_path / "a_lc.fits", tmp_path / "b_lc.fits"])
    assert report.n_sectors == 2 and report.candidates[0].probability is not None
    assert result is not None and len(lc) > 0
    assert report.candidates[0].features["crowdsap"] == pytest.approx(0.97)


def test_a_failed_tic_lookup_is_noted_and_the_analysis_carries_on(tmp_path, monkeypatch):
    def fail(tic):
        raise LookupError("not in the TIC")

    monkeypatch.setattr(analyse, "_stitch_files", lambda files: (_lc(), None, 1))
    monkeypatch.setattr(analyse, "_tic_parameters", fail)
    report, _, _ = analyse.analyse_star(11, _bundle(tmp_path), files=[tmp_path / "a_lc.fits"])
    assert any("TIC lookup failed" in note for note in report.notes)
    assert report.candidates


def test_a_catalogue_mode_model_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not a blind-mode model"):
        analyse.load_model(_bundle(tmp_path, mode="catalogue"))


def test_every_candidate_carries_the_vetting_checks():
    toi = pd.DataFrame({"tid": [11], "toi": [1.01], "pl_orbper": [PERIOD],
                        "tfopwg_disp": ["CP"]})
    report, _ = analyse.analyse_light_curve(
        _lc(), 11, STELLAR, FakeModel().predict_proba, toi_table=toi,
        dump_times=np.array([5.0, 17.0]))
    first = report.candidates[0]
    names = [c["name"] for c in first.vetting]
    assert names == ["signal_strength", "transit_count", "odd_even_depth", "secondary_eclipse",
                     "transit_shape", "duration_plausibility", "edge_systematics",
                     "period_alias", "momentum_dump_overlap", "catalogue_crossmatch"]
    status = {c["name"]: c["status"] for c in first.vetting}
    assert status["signal_strength"] == "pass" and status["catalogue_crossmatch"] == "pass"
    assert status["momentum_dump_overlap"] in ("pass", "inconclusive")
    assert "checks passed" in first.vetting_summary
    alias = next(c for c in report.candidates if c.possible_alias_of == 1)
    assert {c["name"]: c["status"] for c in alias.vetting}["period_alias"] == "fail"
    json.dumps(report.to_dict(), allow_nan=False)


def test_checks_that_need_extra_inputs_are_not_run_without_them():
    report, _ = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    status = {c["name"]: c["status"] for c in report.candidates[0].vetting}
    assert status["momentum_dump_overlap"] == "not_run"
    assert status["catalogue_crossmatch"] == "not_run"


def test_the_probability_is_explained_when_reference_values_are_given():
    reference = {"snr": 10.0, "n_transits": 5.0}
    report, _ = analyse.analyse_light_curve(
        _lc(), 11, STELLAR, FakeModel().predict_proba, reference=reference,
        model_features=["snr", "n_transits"])
    first = report.candidates[0]
    effects = {e["feature"]: e["effect"] for e in first.explanation["effects"]}
    assert effects["snr"] > 0 and effects["n_transits"] == pytest.approx(0.0)
    json.dumps(report.to_dict(), allow_nan=False)
    plain, _ = analyse.analyse_light_curve(_lc(), 11, STELLAR, FakeModel().predict_proba)
    assert plain.candidates[0].explanation == {}


def test_higher_whole_multiples_of_a_stronger_peak_are_aliases_too():
    found = analyse.find_alias_of([0.847, 4.236, 3.39, 5.0])
    assert found[1] == (1, pytest.approx(5.0, rel=0.01))
    assert found[2] == (1, pytest.approx(4.0, rel=0.01))
    assert found[3] == (None, None)