from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from flaml import tune


@pytest.mark.parametrize("sparse", [False, True])
def test_average_counts_reported_metric_values(sparse):
    def evaluate(config):
        for value in [1.0, 3.0, 5.0]:
            tune.report(score=value, secondary=value)
            if sparse:
                tune.report(score=value)

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    stats = analysis.trials[0].metric_analysis
    assert stats["score"]["avg"] == pytest.approx(3.0)
    assert stats["secondary"]["avg"] == pytest.approx(3.0)
    assert analysis.get_best_trial(metric="secondary", mode="min", scope="avg") is analysis.trials[0]


@pytest.mark.parametrize("value", [np.uint8(200), np.int8(100), np.float16(40000)])
def test_average_avoids_numpy_scalar_overflow(value):
    def evaluate(config):
        for _ in range(2):
            tune.report(score=1.0, latency=value)

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    trial = analysis.trials[0]
    stats = trial.metric_analysis["latency"]
    for scope in ("avg", "last-5-avg", "last-10-avg"):
        assert stats[scope] == float(value)
        assert analysis.get_best_trial(metric="latency", mode="min", scope=scope) is trial


@pytest.mark.parametrize(
    "values, average",
    [
        ([Decimal("1.5"), Decimal("2.5")], 2.0),
        ([Decimal("1.5"), 2.5], 2.0),
        ([Decimal("NaN"), 1.0], np.nan),
        ([10**400, 10**400], np.inf),
        # each fits in a float, but their sum doesn't
        ([10**308, 1e308], 1e308),
        ([Fraction(1, 2), np.longdouble(1.5)], 1.0),
    ],
    ids=[
        "decimal",
        "decimal_and_float",
        "decimal_nan",
        "int_beyond_float",
        "sum_beyond_float",
        "fraction_and_longdouble",
    ],
)
def test_average_of_values_that_do_not_mix_with_floats(values, average):
    def evaluate(config):
        for value in values:
            tune.report(score=1.0, latency=value)

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    trial = analysis.trials[0]
    stats = trial.metric_analysis["latency"]
    for scope in ("avg", "last-5-avg", "last-10-avg"):
        np.testing.assert_equal(stats[scope], average)
        assert (analysis.get_best_trial(metric="latency", mode="min", scope=scope) is trial) == np.isfinite(average)
    # the reported value itself is kept
    assert trial.last_result["latency"] is values[-1]


def _report(*values):
    from flaml.tune.trial_runner import SimpleTrial

    trial = SimpleTrial({})
    for value in values:
        trial.update_last_result({"m": value})
    trial.set_status("TERMINATED")
    return trial


@pytest.mark.parametrize("huge", [10**400, Fraction(10**400), Decimal("1e400")], ids=["int", "fraction", "decimal"])
@pytest.mark.parametrize("scope", ["avg", "last-5-avg", "last-10-avg"])
def test_average_beyond_float_is_not_a_finite_float(huge, scope):
    from flaml.tune.analysis import ExperimentAnalysis

    # the average of the first trial is 5e399, so the other one is better
    trials = [_report(huge, 0), _report(1e308)]
    assert trials[0].metric_analysis["m"][scope] == np.inf
    assert trials[0].metric_analysis["m"]["max"] is huge
    assert _report(0, -Fraction(huge)).metric_analysis["m"][scope] == -np.inf
    analysis = ExperimentAnalysis.__new__(ExperimentAnalysis)
    analysis.trials = trials
    assert analysis.get_best_trial("m", "min", scope) is trials[1]
    assert analysis.get_best_trial("m", "min", scope, filter_nan_and_inf=False) is trials[1]
    assert analysis.get_best_trial("m", "max", scope, filter_nan_and_inf=False) is trials[0]
    # by default, no scope selects a trial with an infinite average
    assert analysis.get_best_trial("m", "max", scope) is trials[1]


@pytest.mark.parametrize("number", [int, Fraction, Decimal])
def test_average_returns_from_beyond_the_float_range(number):
    huge = number(10**400)
    trial = _report(huge, 0, 0)
    assert trial.metric_analysis["m"]["avg"] == np.inf
    for value, average in ((-huge, 0), (1, 0.2), (np.float32(5), 1), (-huge, -np.inf), (float("inf"), np.inf)):
        trial.update_last_result({"m": value})
        assert trial.metric_analysis["m"]["avg"] == pytest.approx(average)
    # an infinite report stays, unlike a finite one beyond the float range
    trial.update_last_result({"m": -huge})
    assert trial.metric_analysis["m"]["avg"] == np.inf


def test_average_of_floats_does_not_overflow():
    assert _report(1.5e308, 1.5e308, 1.5e308).metric_analysis["m"]["avg"] == 1.5e308


def test_average_of_one_report_is_the_report():
    # so that every scope ranks trials with one report each the same
    for value in (Decimal("1.0000000000000000001"), Fraction(1, 3), 10**400, 2**60 + 1):
        stats = _report(value).metric_analysis["m"]
        assert all(stats[scope] == value for scope in ("avg", "last-5-avg", "last-10-avg", "last"))


def test_average_of_large_ints_and_a_float():
    # each of them fits in a float, but adding a float to the sum of the ints raises OverflowError
    large = 7 * 10**307
    stats = _report(large, large, large, 0.5).metric_analysis["m"]
    assert stats["avg"] == stats["last-5-avg"] == stats["last-10-avg"] == 5.25e307
    # without the float, the sum of the ints is exact
    assert _report(large, large, large).metric_analysis["m"]["last-5-avg"] == 7e307


@pytest.mark.parametrize(
    "values, largest, smallest",
    [
        # like for floats, a NaN replaces the earlier values, and is replaced by the next one
        ([Decimal("1"), Decimal("NaN")], np.nan, np.nan),
        ([Decimal("1"), Decimal("sNaN")], np.nan, np.nan),
        ([Decimal("1"), float("nan")], np.nan, np.nan),
        ([Decimal("NaN"), Decimal("1")], 1, 1),
        ([Decimal("1"), Decimal("NaN"), Decimal("3"), Decimal("2")], 3, 2),
        ([1.0, float("nan"), 3.0, 2.0], 3, 2),
        # comparing these NumPy numbers raises TypeError or OverflowError
        ([np.int32(5), Decimal("1"), np.uint8(7)], 7, 1),
        ([np.float32(5), 10**400, np.float64(1)], 10**400, 1),
    ],
    ids=[
        "decimal_nan",
        "decimal_signaling_nan",
        "decimal_float_nan",
        "nan_decimal",
        "nan_between_decimals",
        "nan_between_floats",
        "numpy_integer_and_decimal",
        "numpy_float_and_int_beyond_float",
    ],
)
def test_extremes_of_reported_values(values, largest, smallest):
    def evaluate(config):
        for value in values:
            tune.report(loss=0.5, m=value)

    analysis = tune.run(evaluate, config={}, metric="loss", mode="min", num_samples=1, use_ray=False, verbose=0)
    trial = analysis.trials[0]
    # every value was reported, so none of them aborted the run
    assert trial.last_result["m"] is values[-1]
    stats = trial.metric_analysis["m"]
    np.testing.assert_equal(stats["max"], largest)
    np.testing.assert_equal(stats["min"], smallest)
    for mode, extreme in (("max", largest), ("min", smallest)):
        assert (analysis.get_best_trial(metric="m", mode=mode, scope="all") is trial) == (extreme == extreme)


@pytest.mark.parametrize("mode, best", [("min", 1), ("max", 3)])
def test_best_trial_of_scores_that_do_not_mix(mode, best):
    # comparing the Decimal with the int32 after it raises TypeError, and 10**400 with the float64 OverflowError
    scores = [np.float64(2), Decimal("1.5"), np.int32(3), 10**400, np.float64(2.5)]
    remaining = iter(scores)
    analysis = tune.run(
        lambda config: {"score": next(remaining)},
        config={"x": tune.uniform(0, 1)},
        metric="score",
        mode=mode,
        num_samples=len(scores),
        use_ray=False,
        verbose=0,
    )
    for scope in ("last", "all"):
        assert analysis.get_best_trial(metric="score", mode=mode, scope=scope).last_result["score"] is scores[best]


def test_lexicographic_best_of_unsigned_scores():
    # negating np.uint8(200) to minimize it gives 56, but negating np.uint8(0) gives 0, which would win
    analysis = tune.run(
        lambda config: {"accuracy": np.uint8([0, 200][config["i"]]), "loss": 1.0},
        config={"i": tune.choice([0, 1])},
        lexico_objectives={
            "metrics": ["accuracy", "loss"],
            "modes": ["max", "min"],
            "tolerances": {"accuracy": 0, "loss": 0},
            "targets": {"accuracy": 255, "loss": 0},
        },
        points_to_evaluate=[{"i": 0}, {"i": 1}],
        num_samples=2,
        use_ray=False,
        verbose=0,
    )
    assert sorted(trial.last_result["accuracy"] for trial in analysis.trials) == [0, 200]
    assert analysis.best_result["accuracy"] == 200


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_average_preserves_numpy_timedelta(unit):
    def evaluate(config):
        for latency in (2, 4):
            tune.report(score=1.0, latency=np.timedelta64(latency, unit))

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    stats = analysis.trials[0].metric_analysis["latency"]
    for scope in ("avg", "last-5-avg", "last-10-avg"):
        assert isinstance(stats[scope], np.timedelta64)
        assert stats[scope] == np.timedelta64(3, unit)
