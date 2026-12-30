"""Shared metric constraint, score eligibility and lexicographic comparison rules."""

import math
import numbers
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Number, Rational, Real

import numpy as np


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
    A one-element array, e.g. as the threshold of a constraint, is read as the number it holds.
    """
    if isinstance(value, np.ndarray):
        value = _as_python_number(value)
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


def _as_python_number(value):
    """A NumPy scalar or one-element array as the equivalent Python number, anything else unchanged."""
    # an object array hands back the object it holds, which is unwrapped in turn; an array may contain itself,
    # so the arrays seen are kept (their ids stay unique) and the walk stops at the first one met again
    seen = []
    while isinstance(value, np.ndarray) and value.size == 1:
        if np.ma.is_masked(value) or any(value is earlier for earlier in seen):
            # a masked (missing) value is not a zero: keep it masked
            return value
        seen.append(value)
        value = value.item()
    if isinstance(value, np.generic):
        # one conversion: a type with no Python equivalent (np.longdouble) hands back a NumPy scalar again
        value = value.item()
    return value


def _scalar(value):
    """``value``, or the number that a 0-d or one-element array holds. A masked value stays masked."""
    value = _as_python_number(value)
    if getattr(value, "shape", None) == () and hasattr(value, "item") and not np.ma.is_masked(value):
        value = value.item()
    if isinstance(value, np.longdouble):
        # it has no Python type and can't be compared with a Decimal or a Fraction, but on some
        # platforms it has more digits than a float, which only a Fraction keeps
        return Fraction(*value.as_integer_ratio()) if np.isfinite(value) else float(value)
    return value


def _real_kind(value):
    """ "number" or "nan" for a real number, else None. Integers, Fractions and Decimals of any size
    are checked without converting them to float, which would overflow."""
    if not isinstance(value, Number):
        return None
    if isinstance(value, (Integral, Fraction)):
        return "number"
    try:
        nan = value.is_nan() if isinstance(value, Decimal) else math.isnan(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return "nan" if nan else "number"


def _is_missing(value):
    """Whether ``value`` is None, masked, or an array holding only None."""
    value = _scalar(value)
    return value is None or np.ma.is_masked(value) and np.size(value) == 1


def _check_metric_constraints(metric_constraints):
    """Raise ValueError for a ``(metric, sign, threshold)`` constraint whose sign isn't "<=" or ">="
    or whose threshold isn't a number (``inf`` and ``-inf`` are allowed, NaN isn't; a 0-d array
    is read with ``.item()``). An optional fourth item must be "skip"."""
    for constraint in metric_constraints or ():
        if len(constraint) not in (3, 4):
            raise ValueError(
                f"Metric constraint {constraint!r} must be a (metric, sign, threshold) tuple, "
                "optionally with 'skip' as the fourth item."
            )
        if constraint[1] not in ("<=", ">="):
            raise ValueError(f"The sign of metric constraint {tuple(constraint)} must be '<=' or '>='.")
        if _real_kind(_scalar(constraint[2])) != "number":
            raise ValueError(
                f"The threshold of metric constraint {tuple(constraint)} must be a number other than NaN, "
                f"got {type(constraint[2]).__name__}."
            )
        if not _is_skip(constraint[3:]):
            raise ValueError(f"The fourth item of metric constraint {tuple(constraint)} must be 'skip'.")


def _is_skip(options):
    """Whether the items after the threshold of a constraint are valid: none, or "skip"."""
    return len(options) == 0 or isinstance(options[0], str) and options[0] == "skip"


_SMALLEST_POSITIVE = math.ulp(0.0)


def _same_metric_constraints(constraints, others):
    """Whether both have the same constraints, in any order. The thresholds are compared exactly, like
    the trials are checked against them: np.float32(0.1) isn't 0.1, but Fraction(1, 2) is 0.5."""

    def key(constraint):
        name, sign, threshold, *skip = constraint
        threshold = _scalar(threshold)
        exact = _as_fraction(threshold)
        # the exact value is None for an infinite threshold
        return name, sign, float(threshold) if exact is None else exact, bool(skip)

    return Counter(map(key, constraints or ())) == Counter(map(key, others or ()))


def _difference(a, b):
    """``a - b`` as a float, computed exactly for mixed int, float, Decimal and numpy values, and
    ``inf`` or ``-inf`` when it is too large for a float."""
    exact_a, exact_b = _as_fraction(a), _as_fraction(b)
    if exact_a is None or exact_b is None:
        # an infinite operand; a == b was handled by the caller, so the result is infinite
        return math.inf if a > b else -math.inf
    difference = exact_a - exact_b
    try:
        return float(difference)
    except OverflowError:
        return math.inf if difference > 0 else -math.inf


def _metric_constraint_violations(result, metric_constraints):
    """Return how much ``result`` violates each ``(metric, sign, threshold)`` constraint.

    A positive number is a violation and zero or less means the constraint holds.
    Nested results are looked up by their flattened ``a/b`` metric names. A name is first
    looked up under ``metric_for_logging``, where AutoML reports the metrics of a custom
    metric function, except for ``pred_time``, which it reports in the result itself. NaN
    can't satisfy a constraint, so its violation is ``inf``. The entry is None when the
    result has no numeric value for the metric: it is absent, None, masked or an array holding
    None. A 0-d or one-element array is read as the number it holds. A constraint with "skip" as
    its fourth item holds for NaN and for a missing value, but not for another one, e.g., a string.
    """
    from .trial import flatten_dict  # trial.py imports this module

    _check_metric_constraints(metric_constraints)
    result = flatten_dict(result or {})
    violations = []
    for name, sign, threshold, *skip in metric_constraints:
        threshold = _scalar(threshold)
        # a custom metric can log the validation loss, and return another "val_loss" to minimize
        names = [f"metric_for_logging/{name}", name]
        if name == "pred_time":
            names.reverse()
        value = _scalar(result.get(names[0], result.get(names[1])))
        kind = _real_kind(value)
        if skip and (kind == "nan" or _is_missing(value)):
            violations.append(0)
        elif kind is None:
            violations.append(None)
        elif kind == "nan":
            violations.append(math.inf)
        elif value == threshold:
            # also for an infinite threshold, where value - threshold is NaN
            violations.append(0)
        else:
            # whether the constraint holds comes from the exact comparison, the size of the gap from
            # an exact difference, as float subtraction can round it to zero or overflow
            holds = value <= threshold if sign == "<=" else value >= threshold
            gap = _difference(value, threshold) if sign == "<=" else _difference(threshold, value)
            if holds:
                violations.append(min(gap, 0))
            else:
                # the smallest positive float, if the gap underflows
                violations.append(max(gap, _SMALLEST_POSITIVE))
    return violations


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
