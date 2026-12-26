"""Shared metric constraint, score eligibility and lexicographic comparison rules."""

import math
import sys
from decimal import Decimal
from fractions import Fraction
from numbers import Number, Rational, Real

import numpy as np


def _constraint_value(result, metric):
    """The value of ``metric`` in a trial result that a metric constraint checks, None if there isn't one.

    It is looked up in ``metric_for_logging`` first, where the metrics_to_log of a custom metric function
    are: one can log the validation loss, and return another "val_loss" to minimize. ``pred_time`` is only
    read from the result itself, which always has it. A nested metric is named like "group/metric". Ray Tune
    gives its searchers flattened results, with names such as "metric_for_logging/val_loss".
    """
    value = result.get(metric)
    if metric == "pred_time":
        return value
    logged = result.get("metric_for_logging")
    if isinstance(logged, dict):
        if metric in logged:
            return logged[metric]
        from .trial import flatten_dict  # trial.py imports this module

        result = flatten_dict({"metric_for_logging": logged})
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
    if isinstance(value, Real) and not isinstance(value, (float, Rational)):
        return float(value)  # a number type of another library
    return value


def _compare(operation, left, right):
    """``operation(left, right)``, such as operator.le, for two numbers of any real types.

    The comparison is exact, except that NumPy 2 rounds a Python float to the type of a narrower NumPy float,
    so np.float32(0.9) >= 0.9 holds. A NaN compares as False, also with a Decimal, which would raise
    InvalidOperation. Values that can't be compared at all raise TypeError or ValueError.
    """
    for number, other in ((left, right), (right, left)):
        # NumPy would also round an integer, and 1e300 to inf, so an infinite value is compared in Python
        if isinstance(number, (np.float16, np.float32)) and type(other) is float and np.isfinite(number):
            return bool(operation(left, right))
    try:
        return bool(operation(_to_python_number(left), _to_python_number(right)))
    except ArithmeticError:
        return False


def _with_lexico_defaults(lexico_objectives):
    """A copy of ``lexico_objectives`` with the default modes ("min"), tolerances (0) and
    targets (unbounded) filled in. None stays None."""
    if lexico_objectives is None:
        return None
    objectives = dict(lexico_objectives)
    objectives["metrics"] = list(objectives["metrics"])
    objectives["modes"] = list(objectives.get("modes") or ["min"] * len(objectives["metrics"]))
    objectives["tolerances"] = dict(objectives.get("tolerances") or {})
    objectives["targets"] = dict(objectives.get("targets") or {})
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        objectives["tolerances"].setdefault(metric, 0)
        objectives["targets"].setdefault(metric, -math.inf if mode == "min" else math.inf)
    return objectives


def _minimized_objectives(result, objectives):
    # negating a Decimal rounds it to the current precision, and an unsigned NumPy integer wraps around
    values = {metric: _to_exact(result[metric]) for metric in objectives["metrics"]}
    return {
        metric: -values[metric] if mode == "max" else values[metric]
        for metric, mode in zip(objectives["metrics"], objectives["modes"])
    }


def _is_float(value):
    """Whether a float holds the number ``value`` exactly, whatever its type."""
    return isinstance(value, float) or value == _to_float(value)


def _as_printed(value):
    """The number ``value`` as a Fraction. If a float holds it, that is the decimal it prints as: 1/10 for 0.1."""
    if not _is_finite(value):
        return value
    exact = Fraction(value)
    # a large float doesn't print all of its digits, but it is a whole number
    return Fraction(repr(_to_float(value))) if exact.denominator > 1 and _is_float(value) else exact


def _lexico_bound(values, metric, mode, objectives):
    """The largest of the minimized ``values`` of ``metric`` that counts as good as the best one.

    The sum of the best value and the tolerance is exact, with every number read as the decimal it prints
    as: 0.4 is within 0.3 of 0.1. Without a tolerance, all numbers are compared as they are. A single bound
    for values of all types makes sure that whatever is better than a value within the tolerance is within it too.
    """
    # like np.min, a NaN if there is one
    best = min(values, key=lambda value: (value == value, value))
    tolerance = _to_exact(objectives["tolerances"][metric])
    relative = isinstance(tolerance, str)
    if relative:
        if not tolerance.endswith("%"):
            raise ValueError(f"String tolerance of {metric} should use % as the suffix.")
        tolerance = float(tolerance[:-1])
    target = _to_exact(objectives["targets"][metric])
    target = -target if mode == "max" else target
    if tolerance == 0:
        # nothing to add: reading the best value and the target as the decimals they print as would only change them
        limit = float_limit = max(best, target)
    else:
        if _is_finite(best) and _is_finite(tolerance):
            best, tolerance = _as_printed(best), _as_printed(tolerance)
            limit = best + (abs(best) * tolerance / 100 if relative else tolerance)
        else:
            limit = best if _is_finite(tolerance) else tolerance
        limit = max(limit, _as_printed(target))
        # the largest float that prints as a number up to the limit
        float_limit = _to_float(limit)
        if _as_printed(float_limit) > limit:
            float_limit = math.nextafter(float_limit, -math.inf)
    return max((value for value in values if value <= (float_limit if _is_float(value) else limit)), default=limit)


def _lexico_feasible(histories, objectives):
    """The indices of the results as good as the best ones, and the bound of each objective for that."""
    feasible = range(len(histories[objectives["metrics"][0]]))
    bounds = {}
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if not feasible:
            break
        # not as a NumPy array, which would round large integers to floats if there is a float among them
        values = [histories[metric][index] for index in feasible]
        bounds[metric] = _lexico_bound(values, metric, mode, objectives)
        feasible = [index for index, value in zip(feasible, values) if value <= bounds[metric]]
    return feasible, bounds


def _lexico_better(candidate, incumbent, objectives, bounds):
    metrics = objectives["metrics"]
    for metric in metrics:
        if metric not in bounds:
            return False
        if candidate[metric] <= bounds[metric] and incumbent[metric] <= bounds[metric]:
            continue
        return candidate[metric] < incumbent[metric]
    return tuple(candidate[key] for key in metrics) < tuple(incumbent[key] for key in metrics)


def _lexico_best_index(results, objectives):
    values = [_minimized_objectives(result, objectives) for result in results]
    histories = {key: [value[key] for value in values] for key in objectives["metrics"]}
    feasible, _ = _lexico_feasible(histories, objectives)
    return min(feasible, key=lambda index: tuple(values[index][key] for key in objectives["metrics"]), default=None)
