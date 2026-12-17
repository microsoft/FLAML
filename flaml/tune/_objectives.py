"""Shared score eligibility and lexicographic comparison rules."""

import math
import sys
from numbers import Number

import numpy as np

from .trial import flatten_dict


def _is_valid_score(value, *, finite=True):
    if not isinstance(value, Number):
        return False
    try:
        return math.isfinite(value) or not finite
    except (TypeError, ValueError, OverflowError):
        return False


def _scalar(value):
    """``value``, or its ``.item()`` if it is a 0-d array."""
    if getattr(value, "shape", None) == () and hasattr(value, "item"):
        return value.item()
    return value


def _check_metric_constraints(metric_constraints):
    """Raise ValueError for a ``(metric, sign, threshold)`` constraint whose sign isn't "<=" or ">="
    or whose threshold isn't a number (``inf`` and ``-inf`` are allowed, NaN isn't; a 0-d array
    is read with ``.item()``)."""
    for constraint in metric_constraints or ():
        if len(constraint) != 3:
            raise ValueError(f"Metric constraint {constraint!r} must be a (metric, sign, threshold) tuple.")
        if constraint[1] not in ("<=", ">="):
            raise ValueError(f"The sign of metric constraint {tuple(constraint)} must be '<=' or '>='.")
        threshold = _scalar(constraint[2])
        if not _is_valid_score(threshold, finite=False) or math.isnan(threshold):
            raise ValueError(
                f"The threshold of metric constraint {tuple(constraint)} must be a number other than NaN, "
                f"got {type(constraint[2]).__name__}."
            )


def _metric_constraint_violations(result, metric_constraints):
    """Return how much ``result`` violates each ``(metric, sign, threshold)`` constraint.

    A positive number is a violation and zero or less means the constraint holds.
    Nested results are looked up by their flattened ``a/b`` metric names. A name that
    isn't in the result is also looked up under ``metric_for_logging``, where AutoML
    reports the metrics of a custom metric function. NaN can't satisfy a constraint,
    so its violation is ``inf``. The entry is None when the result has no numeric value
    for the metric. A 0-d array value is read with ``.item()``.
    """
    _check_metric_constraints(metric_constraints)
    result = flatten_dict(result or {})
    violations = []
    for name, sign, threshold in metric_constraints:
        threshold = _scalar(threshold)
        value = _scalar(result.get(name, result.get(f"metric_for_logging/{name}")))
        if not _is_valid_score(value, finite=False):
            violations.append(None)
        elif math.isnan(value):
            violations.append(math.inf)
        elif value == threshold:
            # also for an infinite threshold, where value - threshold is NaN
            violations.append(0)
        else:
            # whether the constraint holds comes from the exact comparison, the difference only
            # gives the size, which can round to zero as a float
            holds = value <= threshold if sign == "<=" else value >= threshold
            violation = float((value - threshold) * (1 if sign == "<=" else -1))
            if holds:
                violations.append(min(violation, 0))
            else:
                # e.g. float(2**60) against 2**60 + 1
                violations.append(max(violation, sys.float_info.min))
    return violations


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
