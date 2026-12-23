"""Shared metric constraint, score eligibility and lexicographic comparison rules."""

import math
import sys
from decimal import Decimal
from fractions import Fraction
from numbers import Number, Rational

import numpy as np


def _constraint_value(result, metric):
    """The value of ``metric`` in a trial result that a metric constraint checks, None if there isn't one.

    It is looked up in ``metric_for_logging`` first, where the metrics_to_log of a custom metric function
    are: one can log the validation loss, and return another "val_loss" to minimize. ``pred_time`` is only
    read from the result itself, which always has it. Ray Tune gives its searchers flattened results, with
    names such as "metric_for_logging/val_loss".
    """
    value = result.get(metric)
    if metric == "pred_time":
        return value
    logged = result.get("metric_for_logging")
    if isinstance(logged, dict):
        return logged.get(metric, value)
    return result.get(f"metric_for_logging/{metric}", value)


def _is_finite(value):
    # without converting to float: an int or Fraction beyond the float range is finite, and so is a large
    # Decimal or np.longdouble, which float() would round to inf
    if isinstance(value, Rational):
        return True
    is_finite = getattr(value, "is_finite", None)
    if callable(is_finite):
        return bool(is_finite())
    return bool(np.isfinite(value)) if isinstance(value, np.longdouble) else math.isfinite(value)


def _is_valid_score(value, *, finite=True, float_finite=False):
    """Whether ``value`` is a number that can be a score: a finite one, or with ``finite=False`` any.

    Finiteness is checked exactly, so selecting the best trial also accepts a finite score beyond the
    float range, such as an int of 10**400. The searchers compute with floats, so for them
    ``float_finite`` checks the float form instead, which such a score doesn't have.
    """
    if not isinstance(value, Number):
        return False
    try:
        return (math.isfinite(value) if float_finite else _is_finite(value)) or not finite
    except (TypeError, ValueError, OverflowError):
        return False


def _to_float(value):
    """``value`` as a float, where a finite one beyond the float range becomes the largest float of its sign."""
    try:
        number = float(value)
    except OverflowError:
        return sys.float_info.max if value > 0 else -sys.float_info.max
    # float() rounds a large Decimal to inf instead of raising
    return math.copysign(sys.float_info.max, number) if math.isinf(number) and _is_finite(value) else number


def _to_python_number(value):
    """A NumPy number as the equal Python one, and any other value unchanged.

    NumPy arithmetic can overflow, e.g. for np.int32(0) and the large denominator of 0.9, and raises for
    some Decimal and Fraction values. np.timedelta64 is an integer subclass, but must keep its unit.
    """
    if isinstance(value, np.longdouble):
        # on some platforms it has more digits than a float, and Python has no float type for them
        return Fraction(*value.as_integer_ratio()) if np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_, np.integer, np.floating)) and not isinstance(value, np.timedelta64):
        return value.item()
    return value


def _to_exact(value):
    """``value`` as an equal Python number that can be negated and added to a float: a Decimal as a Fraction."""
    value = _to_python_number(value)
    if isinstance(value, Decimal):
        if value.is_finite():
            return Fraction(value)
        # float() raises for a signaling NaN
        return math.nan if value.is_nan() else float(value)
    return value


def _compare(operation, left, right):
    """``operation(left, right)``, such as operator.le, for two numbers of any real types.

    The comparison is exact, except that NumPy 2 rounds a Python float to the type of a narrower NumPy float,
    so np.float32(0.9) >= 0.9 holds. A NaN compares as False, also with a Decimal, which would raise
    InvalidOperation. Values that can't be compared at all raise TypeError or ValueError.
    """
    # NumPy would also round 1e300 to inf, so an infinite value is compared in Python
    if any(isinstance(number, (np.float16, np.float32)) and np.isfinite(number) for number in (left, right)):
        try:
            return bool(operation(left, right))
        except (ArithmeticError, TypeError):
            pass  # e.g. for a Fraction or an int beyond the float range, which compare with a Python float
    try:
        return bool(operation(_to_python_number(left), _to_python_number(right)))
    except ArithmeticError:
        return False


def _minimized_objectives(result, objectives):
    # negating a Decimal rounds it to the current precision, and an unsigned NumPy integer wraps around
    values = {metric: _to_exact(result[metric]) for metric in objectives["metrics"]}
    return {
        metric: -values[metric] if mode == "max" else values[metric]
        for metric, mode in zip(objectives["metrics"], objectives["modes"])
    }


def _lexico_bound(best, metric, mode, objectives):
    """The largest value of the minimized ``metric`` that still counts as good as ``best``.

    For a float, it is computed with floats. For a score that can have more digits than a float, such as a
    Decimal, it is exact: a rounded bound could exclude ``best`` itself, or include a worse score although
    the tolerance is 0.
    """
    tolerance = _to_exact(objectives["tolerances"][metric])
    relative = isinstance(tolerance, str)
    if relative:
        if not tolerance.endswith("%"):
            raise ValueError(f"String tolerance of {metric} should use % as the suffix.")
        tolerance = float(tolerance[:-1])
    if isinstance(best, Fraction) or (isinstance(best, int) and abs(best) > 2**53):
        # 0.3 counts as 3/10, not as the slightly smaller float, so that Decimal("0.4") is within 0.3 of 0.1
        tolerance = Fraction(str(tolerance)) if _is_finite(tolerance) else tolerance
    if relative:
        tolerance = abs(best) * tolerance / 100 if _is_finite(best) else 0
    target = _to_exact(objectives["targets"][metric])
    return max(best + tolerance if _is_finite(tolerance) else tolerance, -target if mode == "max" else target)


def _lexico_feasible(histories, objectives):
    feasible = range(len(histories[objectives["metrics"][0]]))
    best = {}
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if not feasible:
            break
        # not as a NumPy array, which would round large integers to floats if there is a float among them
        values = [(index, histories[metric][index]) for index in feasible]
        # like np.min, a NaN if there is one
        best[metric] = min((value for _, value in values), key=lambda value: (value == value, value))
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        feasible = [index for index, value in values if value <= bound]
    return feasible, best


def _lexico_better(candidate, incumbent, objectives, best):
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if metric not in best:
            return False
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        if candidate[metric] <= bound and incumbent[metric] <= bound:
            continue
        return candidate[metric] < incumbent[metric]
    metrics = objectives["metrics"]
    return tuple(candidate[key] for key in metrics) < tuple(incumbent[key] for key in metrics)


def _lexico_best_index(results, objectives):
    values = [_minimized_objectives(result, objectives) for result in results]
    histories = {key: [value[key] for value in values] for key in objectives["metrics"]}
    feasible, _ = _lexico_feasible(histories, objectives)
    return min(feasible, key=lambda index: tuple(values[index][key] for key in objectives["metrics"]), default=None)
