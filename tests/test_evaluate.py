import numpy as np
import pandas as pd
import pytest

from transitlens.models import evaluate

SETS = {"signal": ["snr", "odd_even_sigma"], "noise": ["junk"], "tmag_only": ["tmag"]}


@pytest.fixture(scope="module")
def table():
    """600 signals on 520 stars: 'snr' and 'odd_even_sigma' carry the label, 'junk' does not."""
    rng = np.random.default_rng(0)
    n = 600
    label = rng.integers(0, 2, n)
    tid = np.concatenate([np.arange(520), rng.integers(0, 520, n - 520)])  # some stars repeat
    df = pd.DataFrame({
        "toi": np.arange(n) + 0.01, "tid": tid, "label": label, "usable": True,
        "snr": rng.normal(0, 1, n) + 2.0 * label,
        "odd_even_sigma": rng.normal(0, 1, n) - 1.0 * label,
        "junk": rng.normal(0, 1, n),
        "tmag": rng.uniform(8, 14, n),
    })
    df.loc[rng.random(n) < 0.1, "snr"] = np.nan  # missing values must be tolerated
    return evaluate.prepare(df)


def test_splits_never_put_a_star_in_both_train_and_test(table):
    for seed in (0, 1):
        for train, test in evaluate.make_splits(table, 5, seed):
            assert not set(table["tid"].iloc[train]) & set(table["tid"].iloc[test])
            assert abs(table["label"].iloc[test].mean() - table["label"].mean()) < 0.12
        covered = np.sort(np.concatenate([t for _, t in evaluate.make_splits(table, 5, seed)]))
        assert np.array_equal(covered, np.arange(len(table)))  # every row tested exactly once


def test_prepare_drops_unusable_rows():
    df = pd.DataFrame({"usable": [True, False, "True"], "label": [1, 0, 1], "tid": [1, 2, 3]})
    assert len(evaluate.prepare(df)) == 2


@pytest.mark.parametrize("model", evaluate.MODELS)
def test_every_model_learns_the_signal_and_ignores_noise(table, model):
    metrics, oof = evaluate.cross_validate(table, SETS, [model], n_splits=4, seeds=(0,))
    summary = evaluate.summarize(metrics, oof).set_index("feature_set")
    assert summary.loc["signal", "pooled_auc"] > 0.85
    assert 0.40 < summary.loc["noise", "pooled_auc"] < 0.62
    assert 0.40 < summary.loc["tmag_only", "pooled_auc"] < 0.62
    assert len(metrics) == 3 * 4  # three feature sets x four folds x one seed
    assert not oof["p"].isna().any()


def test_comparisons_are_paired_across_models_and_feature_sets(table):
    metrics, _ = evaluate.cross_validate(table, SETS, ["logreg", "hgb"], n_splits=3, seeds=(0,))
    sizes = metrics.groupby(["feature_set", "model"])["n_test"].apply(list)
    assert all(sizes.iloc[0] == value for value in sizes)  # identical fold sizes everywhere


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        evaluate.make_model("svm")


def test_expected_calibration_error():
    y = np.array([0, 0, 1, 1] * 25)
    assert evaluate.expected_calibration_error(y, np.where(y == 1, 0.999, 0.001)) < 0.01
    assert evaluate.expected_calibration_error(y, np.full(100, 0.95)) == pytest.approx(0.45)


def test_metrics_by_bin_skips_bins_with_too_few_examples(table):
    _, oof = evaluate.cross_validate(table, {"signal": SETS["signal"]}, ["logreg"], n_splits=3, seeds=(0,))
    result = evaluate.metrics_by_bin(oof, edges=[0, 10, 12, 30], min_per_class=20)
    assert result["n"].sum() == len(oof)
    assert result["auc"].notna().all() and (result["auc"] > 0.7).all()
    sparse = evaluate.metrics_by_bin(oof, edges=[0, 8.01, 30], min_per_class=500)
    assert sparse["auc"].isna().all()


def test_calibration_study_returns_valid_probabilities_for_every_row(table):
    study = evaluate.calibration_study(table, SETS["signal"], "hgb", n_splits=3)
    for method in ("raw", "platt", "isotonic"):
        assert study[method].between(0, 1).all()
    summary = evaluate.calibration_summary(study).set_index("method")
    assert summary.loc["platt", "auc"] > 0.8
    assert summary.loc["platt", "ece"] < 0.1


def test_permutation_importance_ranks_the_informative_feature_first(table):
    columns = ["snr", "junk"]
    result = evaluate.importance_cv(table, columns, "rf", n_splits=3, n_repeats=3)
    assert result.loc[0, "feature"] == "snr"
    assert result.loc[0, "auc_drop_mean"] > 0.1
    assert abs(result.loc[result["feature"] == "junk", "auc_drop_mean"].iloc[0]) < 0.03


def test_worst_errors_are_the_most_confident_mistakes():
    oof = pd.DataFrame({"label": [1, 0, 1, 0], "p": [0.1, 0.95, 0.6, 0.4], "tid": [1, 2, 3, 4]})
    worst = evaluate.worst_errors(oof, n=2)
    assert list(worst["tid"]) == [2, 1]


def test_figures_are_written(table, tmp_path):
    from transitlens.models import plots

    sets = {"tmag_only": ["tmag"], "all": SETS["signal"]}
    _, oof = evaluate.cross_validate(table, sets, ["logreg"], n_splits=3, seeds=(0,))
    plots.roc_pr(oof, tmp_path / "roc.png")
    study = evaluate.calibration_study(table, SETS["signal"], "logreg", n_splits=3)
    plots.calibration(study, tmp_path / "cal.png")
    plots.importance(evaluate.importance_cv(table, ["snr", "junk"], "logreg", n_splits=3,
                                            n_repeats=2), tmp_path / "imp.png")
    plots.auc_by_tmag(evaluate.metrics_by_bin(oof[oof["feature_set"] == "all"],
                                              edges=[0, 11, 30], min_per_class=20),
                      tmp_path / "bin.png")
    for name in ("roc", "cal", "imp", "bin"):
        assert (tmp_path / f"{name}.png").stat().st_size > 2000