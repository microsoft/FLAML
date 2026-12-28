"""Shared score eligibility and lexicographic comparison rules."""

import math
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Number, Real

import numpy as np

from .trial import flatten_dict


def _is_valid_score(value, *, finite=True):
    if not isinstance(value, Number):
        return False
    try:
        return math.isfinite(value) or not finite
    except (TypeError, ValueError, OverflowError):
        return False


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


def _check_metric_constraints(metric_constraints):
    """Raise ValueError for a ``(metric, sign, threshold)`` constraint whose sign isn't "<=" or ">="
    or whose threshold isn't a number (``inf`` and ``-inf`` are allowed, NaN isn't; a 0-d array
    is read with ``.item()``)."""
    for constraint in metric_constraints or ():
        if len(constraint) != 3:
            raise ValueError(f"Metric constraint {constraint!r} must be a (metric, sign, threshold) tuple.")
        if constraint[1] not in ("<=", ">="):
            raise ValueError(f"The sign of metric constraint {tuple(constraint)} must be '<=' or '>='.")
        if _real_kind(_scalar(constraint[2])) != "number":
            raise ValueError(
                f"The threshold of metric constraint {tuple(constraint)} must be a number other than NaN, "
                f"got {type(constraint[2]).__name__}."
            )


_SMALLEST_POSITIVE = math.ulp(0.0)


def _exact(x):
    """``x`` as a Fraction, or None if it can't be represented exactly (infinite, or not a real number)."""
    try:
        if isinstance(x, (Integral, Fraction)):
            return Fraction(int(x)) if not isinstance(x, Fraction) else x
        if isinstance(x, Decimal):
            return Fraction(x)
        if isinstance(x, Real):
            return Fraction(float(x))
    except (OverflowError, TypeError, ValueError):
        pass
    return None


def _same_metric_constraints(constraints, others):
    """Whether both have the same constraints, in any order. The thresholds are compared exactly, like
    the trials are checked against them: np.float32(0.1) isn't 0.1, but Fraction(1, 2) is 0.5."""

    def key(constraint):
        name, sign, threshold = constraint
        threshold = _scalar(threshold)
        exact = _exact(threshold)
        return name, sign, float(threshold) if exact is None else exact  # None for an infinite one

    return Counter(map(key, constraints or ())) == Counter(map(key, others or ()))


def _difference(a, b):
    """``a - b`` as a float, computed exactly for mixed int, float, Decimal and numpy values, and
    ``inf`` or ``-inf`` when it is too large for a float."""
    exact_a, exact_b = _exact(a), _exact(b)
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
    None. A 0-d or one-element array is read as the number it holds.
    """
    _check_metric_constraints(metric_constraints)
    result = flatten_dict(result or {})
    violations = []
    for name, sign, threshold in metric_constraints:
        threshold = _scalar(threshold)
        # a custom metric can log the validation loss, and return another "val_loss" to minimize
        names = [f"metric_for_logging/{name}", name]
        if name == "pred_time":
            names.reverse()
        value = _scalar(result.get(names[0], result.get(names[1])))
        kind = _real_kind(value)
        if kind is None:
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
        metric: -result[metric] if mode == "max" else result[metric]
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
