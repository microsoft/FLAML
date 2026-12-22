"""Shared score eligibility and lexicographic comparison rules."""

import math
import sys
from decimal import Decimal
from numbers import Number, Rational

import numpy as np


def _is_finite(value):
    # without converting to float: an int or Fraction beyond the float range is finite, and so is a large
    # Decimal, which float() would round to inf
    if isinstance(value, Rational):
        return True
    is_finite = getattr(value, "is_finite", None)
    if callable(is_finite):
        return bool(is_finite())
    return math.isfinite(value)


def _is_valid_score(value, *, finite=True, float_finite=False):
    """Whether ``value`` is a number that can be a score: a finite one, or with ``finite=False`` any.

    Finiteness is checked exactly, so selecting the best trial also accepts a finite score beyond the
    float range, such as an int of 10**400. The searchers and the lexicographic bound compute with
    floats, so for them ``float_finite`` checks the float form instead, which such a score doesn't have.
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
    if isinstance(value, (np.bool_, np.integer, np.floating)) and not isinstance(value, np.timedelta64):
        value = value.item()
        # there is no Python type for np.longdouble
        return float(value) if isinstance(value, np.floating) else value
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
    # a Decimal doesn't mix with the float tolerances, and negating an unsigned NumPy integer wraps around
    values = {
        metric: float(result[metric]) if isinstance(result[metric], Decimal) else _to_python_number(result[metric])
        for metric in objectives["metrics"]
    }
    return {
        metric: -values[metric] if mode == "max" else values[metric]
        for metric, mode in zip(objectives["metrics"], objectives["modes"])
    }


def _lexico_bound(best, metric, mode, objectives):
    tolerance = objectives["tolerances"][metric]
    if isinstance(tolerance, str):
        if not tolerance.endswith("%"):
            raise ValueError(f"String tolerance of {metric} should use % as the suffix.")
        tolerance = abs(best) * float(tolerance[:-1]) / 100 if math.isfinite(best) else 0
    target = objectives["targets"][metric]
    return max(best + tolerance, -target if mode == "max" else target)


def _lexico_feasible(histories, objectives):
    feasible = np.arange(len(histories[objectives["metrics"][0]]))
    best = {}
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if not len(feasible):
            break
        values = np.asarray(histories[metric]).take(feasible)
        best[metric] = np.min(values)
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        feasible = feasible.take(np.flatnonzero(values <= bound))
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
    if not len(feasible):
        return None
    return min(feasible, key=lambda index: tuple(values[index][key] for key in objectives["metrics"]))
