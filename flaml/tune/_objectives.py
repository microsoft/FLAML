"""Shared score eligibility and lexicographic comparison rules."""

import math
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


def _metric_constraint_violations(result, metric_constraints):
    """Return how much ``result`` violates each ``(metric, sign, threshold)`` constraint.

    A positive number is a violation and zero or less means the constraint holds.
    Nested results are looked up by their flattened ``a/b`` metric names. The entry is
    None when the result has no finite value for the metric, so the constraint can't
    be shown to hold.
    """
    result = flatten_dict(result or {})
    violations = []
    for name, sign, threshold in metric_constraints:
        value = result.get(name)
        if _is_valid_score(value):
            violations.append((value - threshold) * (1 if sign == "<=" else -1))
        else:
            violations.append(None)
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
