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


class _NarrowFloat(float):
    """The stored value of a float16 or float32, which also remembers the number it prints as.

    It orders and compares as the stored value. The printed number only lets a value on a percentage boundary,
    such as np.float32(1.1) for "10%" of 1.0, count as within the bound.
    """

    def __new__(cls, value, printed=None):
        self = super().__new__(cls, value)
        self.printed = float(value) if printed is None else printed
        return self

    def __neg__(self):
        return _NarrowFloat(-float(self), -self.printed)


def _plain(value):
    """Return a NumPy integer or a float of at most 64 bits as a Python number.

    NumPy scalars of fixed width overflow when negated, and round the other value to their own type in comparisons.
    """
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating) and _is_float(value):
        if isinstance(value, float):
            return float(value)
        # Unlike str(), this does not depend on the NumPy print options.
        return _NarrowFloat(value, float(np.format_float_positional(value, unique=True)))
    return value


def _negate(value):
    value = _plain(value)
    # Negating a Decimal rounds it to the context precision, copy_negate() keeps every digit.
    return value.copy_negate() if isinstance(value, Decimal) else -value


def _is_float(value):
    """Return whether a value is a float that a Python float holds exactly."""
    return isinstance(value, float) or (isinstance(value, np.floating) and np.finfo(value.dtype).nmant <= 52)


def _is_wide_float(value):
    """Return whether a value is a NumPy float with more digits than a Python float, such as a long double."""
    return isinstance(value, np.floating) and not _is_float(value)


def _as_fraction(value):
    """Return a finite value as an exact fraction, or None if it is not finite or has no exact fraction."""
    if isinstance(value, numbers.Integral):
        # A fraction of a NumPy integer keeps the NumPy type, which overflows in later arithmetic.
        return Fraction(int(value))
    if isinstance(value, numbers.Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, Decimal):
        return Fraction(value) if value.is_finite() else None
    if isinstance(value, (float, np.floating)):
        return Fraction(*value.as_integer_ratio()) if np.isfinite(value) else None
    return None


def _exact_value(value):
    """Return a NumPy float wider than a Python float as an exact fraction, so that no digits are lost."""
    if _is_wide_float(value):
        exact = _as_fraction(value)
        return float(value) if exact is None else exact
    return value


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
    return {
        metric: _negate(result[metric]) if mode == "max" else _plain(result[metric])
        for metric, mode in zip(objectives["metrics"], objectives["modes"])
    }


def _absolute_tolerance_bounds(best, tolerance):
    """Return the bounds of best + tolerance for a minimized objective, for exact values and for float values.

    A float sum can round to below an integer or fraction best, and adding to a Decimal rounds to the context
    precision, which can do the same. Integer, fraction, decimal and long double bests get the exact bound.
    """
    tolerance = _plain(tolerance)
    if isinstance(best, (numbers.Rational, Decimal)) or _is_wide_float(best):
        exact_best, exact_tolerance = _as_fraction(best), _as_fraction(tolerance)
        if exact_best is not None and exact_tolerance is not None:
            exact_bound = exact_best + exact_tolerance
            if isinstance(best, numbers.Rational) and isinstance(tolerance, float):
                # Float values are also kept if they are within the rounded sum.
                return exact_bound, max(exact_bound, best + tolerance)
            return exact_bound, exact_bound
    bound = best + tolerance
    return bound, bound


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
    if math.isfinite(percentage):
        try:
            # Keep the digits of the percentage that a float cannot hold.
            ratio = Fraction(text) / 100
        except ValueError:
            ratio = Fraction(repr(percentage)) / 100
    if isinstance(best, numbers.Integral):
        # Promote NumPy integers, so that abs() cannot overflow.
        best = int(best)
    elif _is_float(best):
        # float() would drop the printed number of a float16 or float32 best.
        best = best if isinstance(best, _NarrowFloat) else float(best)
        if not math.isfinite(best):
            return best, best
    else:
        best = _exact_value(best)
        if not isinstance(best, numbers.Rational) and not (isinstance(best, Decimal) and best.is_finite()):
            # Converting other numbers to a float could drop digits, so they use their own arithmetic, with the
            # exact numerator and denominator of the percentage.
            if not math.isfinite(best):
                bound = best
            elif math.isfinite(percentage):
                bound = best + abs(best) * ratio.numerator / ratio.denominator
            else:
                bound = best + abs(best) * percentage / 100
            return bound, bound
    if not math.isfinite(percentage):
        bound = float(best) + abs(float(best)) * percentage / 100
        return bound, bound
    if isinstance(best, float) and not ratio:
        # "0%" adds nothing, so the printed form must not move the bound away from the stored best.
        return Fraction(best), best
    to_fractions = (Fraction, lambda value: Fraction(repr(getattr(value, "printed", value))))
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
    """Return the bounds for exact, float and printed float values of a minimized objective.

    The bound for printed values is None unless the tolerance is a nonzero percentage.
    """
    tolerance = objectives["tolerances"][metric]
    if isinstance(tolerance, str):
        if not tolerance.endswith("%"):
            raise ValueError(f"String tolerance of {metric} should use % as the suffix.")
        exact_bound, float_bound = _percentage_tolerance_bounds(best, tolerance[:-1])
        printed = float(tolerance[:-1]) != 0
    else:
        exact_bound, float_bound = _absolute_tolerance_bounds(best, tolerance)
        printed = False
    target = objectives["targets"][metric]
    target = _negate(target) if mode == "max" else _plain(target)
    float_bound = max(float_bound, target)
    return max(exact_bound, target), float_bound, float_bound if printed else None


def _within_bound(value, bound):
    """Return whether a value is within the bound returned by _lexico_bound."""
    exact_bound, float_bound, printed_bound = bound
    value = _plain(value)
    if _is_float(value):
        if printed_bound is not None and isinstance(value, _NarrowFloat) and value.printed <= printed_bound:
            return True
        return value <= float_bound
    if isinstance(exact_bound, Fraction):
        return _exact_value(value) <= exact_bound
    return value <= exact_bound


def _as_array(values):
    """Convert values to an array without rounding integer, fraction, decimal or long double values to floats."""
    array = np.asarray(values)
    if array.dtype.kind in "fc" and not all(_is_float(value) for value in values):
        array = np.empty(len(values), dtype=object)
        array[:] = [_plain(value) for value in values]
    return array


def _lexico_feasible(histories, objectives):
    feasible = np.arange(len(histories[objectives["metrics"][0]]))
    best = {}
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if not len(feasible):
            break
        values = _as_array(histories[metric]).take(feasible)
        # Take the best value from the histories, not the array, so that it keeps its printed number.
        best[metric] = _plain(histories[metric][feasible[np.argmin(values)]])
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        # The array holds plain floats, so check the values themselves to keep their printed numbers.
        feasible = feasible.take(np.flatnonzero([_within_bound(histories[metric][i], bound) for i in feasible]))
    return feasible, best


def _lexico_better(candidate, incumbent, objectives, best):
    for metric, mode in zip(objectives["metrics"], objectives["modes"]):
        if metric not in best:
            return False
        bound = _lexico_bound(best[metric], metric, mode, objectives)
        candidate_within = _within_bound(candidate[metric], bound)
        incumbent_within = _within_bound(incumbent[metric], bound)
        if candidate_within and incumbent_within:
            continue
        if candidate_within or incumbent_within:
            # An exact value just outside the bound can be smaller than a float inside it.
            return candidate_within
        return _plain(candidate[metric]) < _plain(incumbent[metric])
    metrics = objectives["metrics"]
    return tuple(_plain(candidate[key]) for key in metrics) < tuple(_plain(incumbent[key]) for key in metrics)


def _lexico_best_index(results, objectives):
    values = [_minimized_objectives(result, objectives) for result in results]
    histories = {key: [value[key] for value in values] for key in objectives["metrics"]}
    feasible, _ = _lexico_feasible(histories, objectives)
    if not len(feasible):
        return None
    return min(feasible, key=lambda index: tuple(values[index][key] for key in objectives["metrics"]))
