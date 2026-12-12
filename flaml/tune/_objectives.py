"""Shared score eligibility and lexicographic comparison rules."""

import math
import numbers
import sys
from decimal import Decimal
from fractions import Fraction
from numbers import Number

import numpy as np


def _is_valid_score(value, *, finite=True):
    if not isinstance(value, Number):
        return False
    try:
        return math.isfinite(value) or not finite
    except (TypeError, ValueError, OverflowError):
        return False


def _negate(value):
    # Negating a Decimal rounds it to the context precision, copy_negate() keeps every digit.
    return value.copy_negate() if isinstance(value, Decimal) else -value


def _minimized_objectives(result, objectives):
    return {
        metric: _negate(result[metric]) if mode == "max" else result[metric]
        for metric, mode in zip(objectives["metrics"], objectives["modes"])
    }


def _absolute_tolerance_bound(best, tolerance):
    """Return best + tolerance for a minimized objective.

    Adding to a Decimal rounds the sum to the context precision, which can put the bound below a best value with
    more digits, such as a negated "max" value. A finite Decimal best gets the exact bound instead.
    """
    if isinstance(best, Decimal) and best.is_finite():
        if isinstance(tolerance, numbers.Integral):
            return Fraction(best) + int(tolerance)
        if isinstance(tolerance, Decimal) and tolerance.is_finite():
            return Fraction(best) + Fraction(tolerance)
    return best + tolerance


def _largest_float_within(exact_bound, to_fraction):
    """Return the largest float whose to_fraction(float) is at most exact_bound."""
    try:
        bound = float(exact_bound)
    except OverflowError:
        # Every finite float is within the bound.
        return sys.float_info.max if exact_bound > 0 else -math.inf
    if to_fraction(bound) > exact_bound:
        bound = math.nextafter(bound, -math.inf)
    return bound


def _percentage_tolerance_bounds(best, text):
    """Return the bounds of best + |best| * percentage / 100 for a minimized objective.

    The bound is computed exactly from the digits of the percentage, so no intermediate step overflows. A float is
    kept if it is within the bound either as stored or as printed, so exact boundaries such as 0.025 for "75%" of
    0.1 and 0.05151 for "1%" of 0.051 are both kept. Returns the bound for integer, fraction and decimal values and
    the bound for float values.
    """
    percentage = float(text)
    if isinstance(best, numbers.Integral):
        # Promote NumPy integers, so that abs() cannot overflow.
        best = int(best)
    elif not isinstance(best, numbers.Rational) and not (isinstance(best, Decimal) and best.is_finite()):
        best = float(best)
        if not math.isfinite(best):
            return best, best
    if not math.isfinite(percentage):
        bound = float(best) + abs(float(best)) * percentage / 100
        return bound, bound
    try:
        # Keep the digits of the percentage that a float cannot hold.
        ratio = Fraction(text) / 100
    except ValueError:
        ratio = Fraction(repr(percentage)) / 100
    to_fractions = (Fraction, lambda value: Fraction(repr(value)))
    if not isinstance(best, float):
        exact_bound = Fraction(best) + abs(Fraction(best)) * ratio
        return exact_bound, max(_largest_float_within(exact_bound, to_fraction) for to_fraction in to_fractions)
    # A float best counts both as stored and as printed, for exact values as well as for floats.
    exact_bounds = [to_fraction(best) + abs(to_fraction(best)) * ratio for to_fraction in to_fractions]
    float_bound = max(
        _largest_float_within(exact_bound, to_fraction) for exact_bound, to_fraction in zip(exact_bounds, to_fractions)
    )
    return max(exact_bounds), float_bound


def _lexico_bound(best, metric, mode, objectives):
    """Return the bounds for exact values and for float values of a minimized objective."""
    tolerance = objectives["tolerances"][metric]
    if isinstance(tolerance, str):
        if not tolerance.endswith("%"):
            raise ValueError(f"String tolerance of {metric} should use % as the suffix.")
        exact_bound, float_bound = _percentage_tolerance_bounds(best, tolerance[:-1])
    else:
        exact_bound = float_bound = _absolute_tolerance_bound(best, tolerance)
    target = objectives["targets"][metric]
    target = _negate(target) if mode == "max" else target
    return max(exact_bound, target), max(float_bound, target)


def _is_float(value):
    return isinstance(value, (float, np.floating))


def _within_bound(value, bound):
    """Return whether a value is within the bound returned by _lexico_bound."""
    exact_bound, float_bound = bound
    return value <= (float_bound if _is_float(value) else exact_bound)


def _as_array(values):
    """Convert values to an array without rounding integer, fraction or decimal values mixed with floats."""
    array = np.asarray(values)
    if array.dtype.kind in "fc" and not all(_is_float(value) for value in values):
        array = np.empty(len(values), dtype=object)
        array[:] = list(values)
    return array


def _lexico_feasible(histories, objectives):
    feasible = np.arange(len(histories[objectives["metrics"][0]]))
    best = {}
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if not len(feasible):
            break
        values = _as_array(histories[metric]).take(feasible)
        best[metric] = np.min(values)
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        feasible = feasible.take(np.flatnonzero([_within_bound(value, bound) for value in values]))
    return feasible, best


def _lexico_better(candidate, incumbent, objectives, best):
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if metric not in best:
            return False
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        if _within_bound(candidate[metric], bound) and _within_bound(incumbent[metric], bound):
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
