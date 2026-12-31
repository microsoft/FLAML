import math
import numbers
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from flaml import tune
from flaml.tune._objectives import _lexico_better
from flaml.tune.trial_runner import SimpleTrial
from flaml.tune.tune import ExperimentAnalysis


# The Decimal cases depend on the context precision and rounding, so the tests pin the default ones in case a
# caller or an earlier test changed them.
def _decimal_context():
    return localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN))


def _analysis(results, metrics, modes, tolerances):
    trials = []
    for i, result in enumerate(results):
        trial = SimpleTrial(config={"i": i})
        trial.update_last_result(result)
        trials.append(trial)
    lexico_objectives = {
        "metrics": metrics,
        "modes": modes,
        "tolerances": tolerances,
        "targets": {m: -float("inf") if mode == "min" else float("inf") for m, mode in zip(metrics, modes)},
    }
    return ExperimentAnalysis(trials, metric=metrics[0], mode=modes[0], lexico_objectives=lexico_objectives)


@pytest.mark.parametrize(
    "results, metrics, modes, tolerances, best_index",
    [
        # "max" objective: 10.5 is within 10% of 11, so the lower "time" decides.
        (
            [{"acc": 10.0, "time": 5.0}, {"acc": 11.0, "time": 4.0}, {"acc": 10.5, "time": 1.0}],
            ["acc", "time"],
            ["max", "min"],
            {"acc": "10%", "time": 0},
            2,
        ),
        # "min" objective with negative values: -10.5 is within 10% of -11.
        (
            [{"loss": -10.0, "time": 5.0}, {"loss": -11.0, "time": 4.0}, {"loss": -10.5, "time": 1.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            2,
        ),
        # "max" objective last: 5 is not within 10% of 11.
        (
            [{"time": 1.0, "acc": 11.0}, {"time": 1.0, "acc": 5.0}],
            ["time", "acc"],
            ["min", "max"],
            {"time": 0, "acc": "10%"},
            0,
        ),
        # Positive "min" values keep the same bound: 9.5 * 1.1 = 10.45 excludes 11.
        (
            [{"loss": 10.0, "time": 5.0}, {"loss": 11.0, "time": 1.0}, {"loss": 9.5, "time": 4.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            2,
        ),
        # 0% keeps only the best "max" value.
        (
            [{"acc": 10.0, "time": 1.0}, {"acc": 11.0, "time": 4.0}],
            ["acc", "time"],
            ["max", "min"],
            {"acc": "0%", "time": 0},
            1,
        ),
        # "max" objective on the exact boundary: 55 is within 45% of 100, 54 is not.
        (
            [{"score": 100.0, "time": 5.0}, {"score": 55.0, "time": 1.0}, {"score": 54.0, "time": 0.0}],
            ["score", "time"],
            ["max", "min"],
            {"score": "45%", "time": 0},
            1,
        ),
        # "max" objective on a boundary that is exact in binary: 0.025 == 0.1 / 4.
        (
            [{"score": 0.1, "time": 5.0}, {"score": 0.025, "time": 1.0}, {"score": 0.024, "time": 0.0}],
            ["score", "time"],
            ["max", "min"],
            {"score": "75%", "time": 0},
            1,
        ),
        # Positive "min" values on a decimal boundary: 0.05151 is within 1% of 0.051, 0.05152 is not.
        (
            [{"loss": 0.051, "time": 5.0}, {"loss": 0.05151, "time": 1.0}, {"loss": 0.05152, "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "1%", "time": 0},
            1,
        ),
        # Large "max" values must not overflow: 6e306 is within 45% of 1e307, 1e306 is not.
        (
            [{"score": 1e307, "time": 5.0}, {"score": 6e306, "time": 1.0}, {"score": 1e306, "time": 0.0}],
            ["score", "time"],
            ["max", "min"],
            {"score": "45%", "time": 0},
            1,
        ),
        # Large "min" values must not overflow: 3e307 is not within 100% of 1e307.
        (
            [{"loss": 1e307, "time": 5.0}, {"loss": 3e307, "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "100%", "time": 0},
            0,
        ),
        # float16 values must not overflow: 20000 is not within 10% of 10000.
        (
            [{"loss": np.float16(10000), "time": 5.0}, {"loss": np.float16(20000), "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            0,
        ),
        # int8 values must not overflow in abs(): -120 is within 10% of -128, -100 is not.
        (
            [
                {"loss": np.int8(-128), "time": 5.0},
                {"loss": np.int8(-120), "time": 1.0},
                {"loss": np.int8(-100), "time": 0.0},
            ],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Python integers beyond float precision: 2**70 + 2**60 is within 10% of 2**70, 2**71 is not.
        (
            [{"loss": 2**70, "time": 5.0}, {"loss": 2**70 + 2**60, "time": 1.0}, {"loss": 2**71, "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Integer best with fractional values: 21/20 is within 10% of 1, 6/5 is not.
        (
            [{"loss": 1, "time": 5.0}, {"loss": Fraction(21, 20), "time": 1.0}, {"loss": Fraction(6, 5), "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Integer best with decimal values: 1.05 is within 10% of 1, 1.2 is not.
        (
            [{"loss": 1, "time": 5.0}, {"loss": Decimal("1.05"), "time": 1.0}, {"loss": Decimal("1.2"), "time": 0.0}],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Fraction best on the exact boundary: 11/30 is within 10% of 1/3, 2/5 is not.
        (
            [
                {"loss": Fraction(1, 3), "time": 5.0},
                {"loss": Fraction(11, 30), "time": 1.0},
                {"loss": Fraction(2, 5), "time": 0.0},
            ],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Decimal best beyond float precision: -0.90000000000000000009 is within 10% of -1.0000000000000000001.
        (
            [
                {"loss": Decimal("-1.0000000000000000001"), "time": 5.0},
                {"loss": Decimal("-0.90000000000000000009"), "time": 1.0},
                {"loss": Decimal("-0.9"), "time": 0.0},
            ],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Fraction best with float values: 1.1 is within 10% of 1 as printed, a float or a fraction above it is not.
        (
            [
                {"loss": Fraction(1), "time": 5.0},
                {"loss": 1.1, "time": 2.0},
                {"loss": Fraction(11, 10) + Fraction(1, 10**30), "time": 1.0},
                {"loss": float(np.nextafter(1.1, 2)), "time": 0.0},
            ],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10%", "time": 0},
            1,
        ),
        # Decimal "max" values beyond the context precision: 4.5000000000000000000000000054 is within 10% of
        # 5.000000000000000000000000006, 4.5000000000000000000000000053 is not.
        (
            [
                {"acc": Decimal("5.000000000000000000000000006"), "time": 5.0},
                {"acc": Decimal("4.5000000000000000000000000054"), "time": 1.0},
                {"acc": Decimal("4.5000000000000000000000000053"), "time": 0.0},
            ],
            ["acc", "time"],
            ["max", "min"],
            {"acc": "10%", "time": 0},
            1,
        ),
        # Percentage with more digits than a float holds: 1.100000000000000001 is within 10.0000000000000001% of 1.
        (
            [
                {"loss": Decimal(1), "time": 5.0},
                {"loss": Decimal("1.100000000000000001"), "time": 1.0},
                {"loss": Decimal("1.100000000000000002"), "time": 0.0},
            ],
            ["loss", "time"],
            ["min", "min"],
            {"loss": "10.0000000000000001%", "time": 0},
            1,
        ),
    ],
)
def test_lexico_best_percentage_tolerance(results, metrics, modes, tolerances, best_index):
    with _decimal_context():
        analysis = _analysis(results, metrics, modes, tolerances)
        assert analysis.best_trial is analysis.trials[best_index]
        assert analysis.best_result == results[best_index]


def test_lexico_best_percentage_with_infinite_best():
    # Infinite best "max" value, kept when infinite scores are not filtered: only the infinite values are kept.
    analysis = _analysis(
        [{"acc": float("inf"), "time": 5.0}, {"acc": float("inf"), "time": 4.0}, {"acc": 5.0, "time": 1.0}],
        ["acc", "time"],
        ["max", "min"],
        {"acc": "10%", "time": 0},
    )
    assert analysis.get_best_trial(filter_nan_and_inf=False) is analysis.trials[1]


def test_lexico_best_invalid_percentage_with_infinite_best():
    analysis = _analysis(
        [{"acc": float("inf"), "time": 1.0}], ["acc", "time"], ["max", "min"], {"acc": "ten%", "time": 0}
    )
    with pytest.raises(ValueError):
        analysis.get_best_trial(filter_nan_and_inf=False)


@pytest.mark.parametrize(
    "results, metrics, modes, tolerances, best_index",
    [
        # Decimal "max" value beyond the context precision with a zero tolerance: the best value is kept.
        (
            [{"acc": Decimal("4.99999999999999999999999999999"), "time": 5.0}, {"acc": Decimal(4), "time": 1.0}],
            ["acc", "time"],
            ["max", "min"],
            {"acc": 0, "time": 0},
            0,
        ),
        # Decimal "max" value with a tolerance below the context precision: the value 1E-40 below is kept,
        # the value 2E-40 below is not.
        (
            [
                {"acc": Decimal("4.99999999999999999999999999999"), "time": 5.0},
                {"acc": Decimal("4.9999999999999999999999999999899999999999"), "time": 1.0},
                {"acc": Decimal("4.9999999999999999999999999999899999999998"), "time": 0.0},
            ],
            ["acc", "time"],
            ["max", "min"],
            {"acc": Decimal("1E-40"), "time": 0},
            1,
        ),
        # Negative Decimal "min" value beyond the context precision with a zero tolerance, as the last objective.
        (
            [{"time": 1.0, "loss": Decimal("-4.99999999999999999999999999999")}, {"time": 1.0, "loss": Decimal(-4)}],
            ["time", "loss"],
            ["min", "min"],
            {"time": 0, "loss": 0},
            0,
        ),
    ],
)
def test_lexico_best_absolute_tolerance_decimal_digits(results, metrics, modes, tolerances, best_index):
    with _decimal_context():
        analysis = _analysis(results, metrics, modes, tolerances)
        assert analysis.best_trial is analysis.trials[best_index]
        assert analysis.best_result == results[best_index]


def test_tune_run_max_objective_percentage_tolerance():
    def evaluate(config):
        x = config["x"]
        return {"acc": 10 + x, "time": (x - 0.5) ** 2}

    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(0, 1)},
        lexico_objectives={
            "metrics": ["acc", "time"],
            "modes": ["max", "min"],
            "tolerances": {"acc": "10%", "time": 0},
            "targets": {},
        },
        num_samples=10,
        use_ray=False,
        verbose=0,
    )
    # Every "acc" is in [10, 11], within 10% of the best one, so the lowest "time" wins.
    assert analysis.best_result["time"] == min(trial.last_result["time"] for trial in analysis.trials)


def test_lexico_better_percentage_boundary():
    # The search uses the same bound: 0.025 is within 75% of the best "max" value 0.1, so the lower "time" wins.
    objectives = {
        "metrics": ["score", "time"],
        "modes": ["max", "min"],
        "tolerances": {"score": "75%", "time": 0},
        "targets": {"score": float("inf"), "time": -float("inf")},
    }
    best = {"score": -0.1, "time": 1.0}
    candidate = {"score": -0.025, "time": 1.0}
    incumbent = {"score": -0.1, "time": 5.0}
    assert _lexico_better(candidate, incumbent, objectives, best)
    assert not _lexico_better(incumbent, candidate, objectives, best)


def test_lexico_better_mixed_integer_and_float():
    # 2**53 + 1 is worse than the best 2.0**53 on the first objective, although both round to the same float.
    objectives = {
        "metrics": ["loss", "time"],
        "modes": ["min", "min"],
        "tolerances": {"loss": 0, "time": 0},
        "targets": {"loss": -float("inf"), "time": -float("inf")},
    }
    best = {"loss": float(2**53), "time": 0}
    candidate = {"loss": 2**53 + 1, "time": 0}
    incumbent = {"loss": float(2**53), "time": 1}
    assert not _lexico_better(candidate, incumbent, objectives, best)
    assert _lexico_better(incumbent, candidate, objectives, best)


@pytest.mark.parametrize(
    "results, tolerance, best_index",
    [
        # Integer mixed with floats: 2**53 + 1 is not within a zero tolerance of 2.0**53.
        ([{"loss": float(2**53), "time": 1.0}, {"loss": 2**53 + 1, "time": 0.0}], 0, 0),
        # Fraction against a float best: just above 110% of 1.0 is outside "10%".
        ([{"loss": 1.0, "time": 1.0}, {"loss": Fraction(11, 10) + Fraction(1, 10**30), "time": 0.0}], "10%", 0),
        # Fraction exactly on "45%" of the stored 0.1 is kept.
        ([{"loss": 0.1, "time": 1.0}, {"loss": Fraction(0.1) * Fraction(29, 20), "time": 0.0}], "45%", 1),
    ],
)
def test_lexico_best_exact_values_against_float_best(results, tolerance, best_index):
    analysis = _analysis(results, ["loss", "time"], ["min", "min"], {"loss": tolerance, "time": 0})
    assert analysis.best_trial is analysis.trials[best_index]


def test_flow2_max_objective_keeps_decimal_digits():
    from flaml.tune.searcher.flow2 import FLOW2

    space = {"x": tune.uniform(0, 1)}
    objectives = {
        "metrics": ["acc", "time"],
        "modes": ["max", "min"],
        "tolerances": {"acc": 0, "time": 0},
        "targets": {"acc": float("inf"), "time": -float("inf")},
    }
    best = Decimal("4.99999999999999999999999999999")
    worse = Decimal("4.99999999999999999999999999998")
    initial = {"x": 0.5}
    with _decimal_context():
        searcher = FLOW2(initial, metric="acc", mode="max", space=space, lexico_objectives=objectives)
        searcher = searcher.create(initial, {"acc": best, "time": 5.0}, 1.0, space)
        assert searcher.best_obj["acc"] == best.copy_negate()
        searcher.suggest("first")
        searcher.on_trial_complete("first", {"acc": best, "time": 5.0, "time_total_s": 1.0})
        searcher.suggest("partial")
        searcher.on_trial_result("partial", {"acc": worse, "time": 0.0, "time_total_s": 1.0})
        searcher.suggest("worse")
        searcher.on_trial_complete("worse", {"acc": worse, "time": 0.0, "time_total_s": 1.0})
        assert searcher.best_obj == {"acc": best.copy_negate(), "time": 5.0}


class _ExactNumber(numbers.Number):
    """A number type that a float cannot hold, with only the arithmetic and comparisons the bound needs."""

    def __init__(self, value):
        self.value = Fraction(value)

    @staticmethod
    def _value(other):
        if isinstance(other, _ExactNumber):
            return other.value
        # Infinite targets stay floats, which compare with fractions.
        return other if isinstance(other, float) and not math.isfinite(other) else Fraction(other)

    def __float__(self):
        return float(self.value)

    def __abs__(self):
        return _ExactNumber(abs(self.value))

    def __neg__(self):
        return _ExactNumber(-self.value)

    def __add__(self, other):
        return _ExactNumber(self.value + self._value(other))

    __radd__ = __add__

    def __mul__(self, other):
        return _ExactNumber(self.value * self._value(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return _ExactNumber(self.value / self._value(other))

    def __lt__(self, other):
        return self.value < self._value(other)

    def __le__(self, other):
        return self.value <= self._value(other)

    def __gt__(self, other):
        return self.value > self._value(other)

    def __ge__(self, other):
        return self.value >= self._value(other)

    def __eq__(self, other):
        return self.value == self._value(other)

    __hash__ = None


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("tolerance", ["0%", "10%"])
def test_lexico_best_percentage_keeps_digits_of_other_numbers(mode, tolerance):
    # 1 + 2**-60 rounds to 1.0 as a float, which put the bound below the only trial.
    analysis = _analysis(
        [{"loss": _ExactNumber(1 + Fraction(1, 2**60)), "time": 1.0}],
        ["loss", "time"],
        [mode, "min"],
        {"loss": tolerance, "time": 0},
    )
    assert analysis.best_trial is analysis.trials[0]


@pytest.mark.parametrize("mode", ["min", "max"])
def test_lexico_best_percentage_is_exact_for_other_numbers(mode):
    # "0.1%" of 1 rounds to a float above 1/1000, which kept a trial just past the 1.001 boundary.
    sign = 1 if mode == "min" else -1
    boundary = Fraction(1001, 1000)
    results = [
        {"loss": _ExactNumber(sign), "time": 2.0},
        {"loss": _ExactNumber(sign * (boundary + Fraction(1, 10**30))), "time": 0.0},
        {"loss": _ExactNumber(sign * boundary), "time": 1.0},
    ]
    analysis = _analysis(results, ["loss", "time"], [mode, "min"], {"loss": "0.1%", "time": 0})
    assert analysis.best_trial is analysis.trials[2]


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant, reason="long double is not wider than float64 here"
)
@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("tolerance", ["0%", "10%", 0, np.int64(0)])
def test_lexico_best_keeps_long_double_digits(mode, tolerance):
    best = np.longdouble(1) + np.longdouble(2) ** -60
    worse = best + np.longdouble(2) ** -60 if mode == "min" else best - np.longdouble(2) ** -60
    results = [{"loss": best, "time": 1.0}, {"loss": worse, "time": 0.0}]
    # With "10%" both are kept and the lower "time" wins; otherwise only the best value is kept.
    best_index = 1 if tolerance == "10%" else 0
    analysis = _analysis(results, ["loss", "time"], [mode, "min"], {"loss": tolerance, "time": 0})
    assert analysis.best_trial is analysis.trials[best_index]


@pytest.mark.parametrize("value", ["4.5", "4.9999999999999999999999999999"])
@pytest.mark.parametrize("tolerance", [np.int64(0), 0.1, Fraction(1, 10)])
def test_lexico_best_decimal_with_other_tolerance_types(value, tolerance):
    with _decimal_context():
        analysis = _analysis(
            [{"acc": Decimal(value), "time": 1.0}], ["acc", "time"], ["max", "min"], {"acc": tolerance, "time": 0}
        )
        assert analysis.best_trial is analysis.trials[0]


@pytest.mark.parametrize(
    "results, mode, tolerance, best_index",
    [
        # Negating these NumPy integers overflows, which made the worst score the best one.
        ([{"score": np.int8(-128), "time": 0.0}, {"score": np.int8(1), "time": 1.0}], "max", 0, 1),
        ([{"score": np.uint8(0), "time": 0.0}, {"score": np.uint8(1), "time": 1.0}], "max", 0, 1),
        # NumPy rounds the integer to a float when comparing these two.
        ([{"score": np.int64(2**53 + 1), "time": 0.0}, {"score": np.float64(2**53), "time": 1.0}], "min", 0, 1),
        # 3/10 is above the stored 0.3, so "0%" does not keep it.
        ([{"score": 0.3, "time": 1.0}, {"score": Fraction(3, 10), "time": 0.0}], "min", "0%", 0),
        # An integer best must not be rounded to a float by NumPy, which would drop the best trial here.
        ([{"score": 2**60, "time": 1.0}, {"score": 2**60 + 1, "time": 0.0}], "min", 0.5, 0),
        # float32(1.1) prints as 1.1, which is on the "10%" boundary.
        ([{"score": np.float32(1.0), "time": 1.0}, {"score": np.float32(1.1), "time": 0.0}], "min", "10%", 1),
        ([{"score": np.float32(-1.0), "time": 1.0}, {"score": np.float32(-0.9), "time": 0.0}], "min", "10%", 1),
        # The best float32 keeps its printed number, so the bound is on the printed boundary too.
        ([{"score": np.float32(0.9), "time": 1.0}, {"score": np.float32(0.99), "time": 0.0}], "min", "10%", 1),
        ([{"score": np.float32(0.6), "time": 1.0}, {"score": np.float32(0.57), "time": 0.0}], "max", "5%", 1),
        # A float sum rounds to below these integer and fraction bests.
        ([{"score": 2**60 + 1, "time": 0.0}], "min", 0.0, 0),
        ([{"score": 2**60 + 1, "time": 1.0}, {"score": 2**60 + 2, "time": 0.0}], "min", 1.5, 1),
        ([{"score": Fraction(1, 3), "time": 0.0}], "min", 0.0, 0),
        # float32 values are compared as stored: equal to the same float, and worse than the float they print as.
        ([{"score": float(np.float32(0.7)), "time": 1.0}, {"score": np.float32(0.7), "time": 0.0}], "min", 0, 1),
        ([{"score": np.float32(1.1), "time": 0.0}, {"score": 1.1, "time": 1.0}], "min", 0, 1),
        ([{"score": np.float32(1.1), "time": 0.0}, {"score": 1.1, "time": 1.0}], "min", "0%", 1),
    ],
)
def test_lexico_best_numeric_types(results, mode, tolerance, best_index):
    analysis = _analysis(results, ["score", "time"], [mode, "min"], {"score": tolerance, "time": 0})
    assert analysis.best_trial is analysis.trials[best_index]


def test_lexico_better_prefers_the_value_within_the_bound():
    objectives = {
        "metrics": ["loss", "time"],
        "modes": ["min", "min"],
        "tolerances": {"loss": "10%", "time": 0},
        "targets": {"loss": -float("inf"), "time": -float("inf")},
    }
    best = {"loss": Fraction(1), "time": 0}
    # 1.1 is within 10% of 1 as printed. The fraction is smaller than the stored 1.1 but outside the bound.
    inside = {"loss": 1.1, "time": 0}
    outside = {"loss": Fraction(11, 10) + Fraction(1, 10**30), "time": 0}
    assert _lexico_better(inside, outside, objectives, best)
    assert not _lexico_better(outside, inside, objectives, best)


def test_lexico_better_float16_candidate():
    # 1.0009765625 is above "0.06%" of 1.0, but not once the bound is rounded to float16.
    objectives = {
        "metrics": ["loss", "time"],
        "modes": ["min", "min"],
        "tolerances": {"loss": "0.06%", "time": 0},
        "targets": {"loss": -float("inf"), "time": -float("inf")},
    }
    best = {"loss": 1.0, "time": 0}
    candidate = {"loss": np.float16(1.0009765625), "time": 0}
    incumbent = {"loss": 1.0, "time": 1}
    assert not _lexico_better(candidate, incumbent, objectives, best)


def test_lexico_best_does_not_depend_on_numpy_print_options():
    # With the legacy print options, both values print with the same 6 digits.
    results = [{"score": np.float32(1234570), "time": 0.0}, {"score": np.float32(1234567), "time": 1.0}]
    with np.printoptions(legacy="1.13"):
        analysis = _analysis(results, ["score", "time"], ["min", "min"], {"score": "0.0001%", "time": 0})
        assert analysis.best_trial is analysis.trials[1]


def test_lexico_best_integer_above_a_float_target():
    objectives = {
        "metrics": ["score", "time"],
        "modes": ["min", "min"],
        "tolerances": {"score": 0, "time": 0},
        "targets": {"score": np.float64(2**60), "time": -float("inf")},
    }
    # 2**60 + 1 is above the target, although NumPy rounds it onto the target.
    best = {"score": 2**60 - 1024, "time": 0}
    incumbent = {"score": 2**60 - 1024, "time": 1}
    candidate = {"score": 2**60 + 1, "time": 0}
    assert not _lexico_better(candidate, incumbent, objectives, best)


def test_lexico_better_all_within_keeps_integer_digits():
    objectives = {
        "metrics": ["loss", "time"],
        "modes": ["min", "min"],
        "tolerances": {"loss": 10, "time": 10},
        "targets": {"loss": -float("inf"), "time": -float("inf")},
    }
    best = {"loss": 2**53, "time": 0}
    candidate = {"loss": np.float64(2**53), "time": 1}
    incumbent = {"loss": np.int64(2**53 + 1), "time": 0}
    assert _lexico_better(candidate, incumbent, objectives, best)
