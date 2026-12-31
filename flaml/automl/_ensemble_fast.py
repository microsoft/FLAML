# Copyright (c) FLAML authors. All rights reserved.
# Licensed under the MIT License.

"""Screen greedy additions without a metric call per candidate."""

from hashlib import blake2b

import numpy as np
from numpy.lib import NumpyVersion
from sklearn import __version__ as sklearn_version

_FLOAT = np.finfo(float)
_BATCH_ELEMENTS = 1 << 20


def _fold_targets(metric, folds, classes):
    start = 0
    targets = []
    for target, weight in folds:
        target = np.asarray(target)
        if weight is not None or target.ndim != 1 or not target.size:
            return []
        rows = slice(start, start + target.size)
        if metric == "rmse":
            if target.dtype.kind not in "bifu" or target.dtype.itemsize > 8 or not np.isfinite(target).all():
                return []
            target = target.astype(float, copy=False)
        else:
            if target.dtype.kind not in "biu" or not np.isin(target, classes).all():
                return []
            target = np.searchsorted(classes, target)
            if metric == "roc_auc" and target.min() == target.max():
                return []
        targets.append((rows, target))
        start = rows.stop
    return targets


def distinct_predictions(predictions, ranked):
    """Choose one representative per duplicate, preserving rank and tie order."""
    buckets = {}
    representatives = []
    position = {}
    for index in ranked:
        bits = np.ascontiguousarray(predictions[index]).view(np.uint64)
        digest = blake2b(bits, digest_size=16).digest()
        matches = buckets.setdefault(digest, [])
        for previous in matches:
            if np.array_equal(bits, predictions[previous].view(np.uint64)):
                position[index] = position[previous]
                break
        else:
            matches.append(index)
            position[index] = len(representatives)
            representatives.append(index)
    return representatives, position


def _auc_loss(probabilities, target):
    """Match the backend ROC curve, including its rounding at collinear points."""
    order = np.argsort(-probabilities, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probabilities, order, axis=1)
    true = np.cumsum(target[order], axis=1)
    ends = np.ones(probabilities.shape, dtype=bool)
    ends[:, :-1] = sorted_p[:, :-1] != sorted_p[:, 1:]
    losses = np.empty(len(probabilities))
    for index, (row, mask) in enumerate(zip(true, ends)):
        tp = row[mask]
        fp = np.flatnonzero(mask) + 1 - tp
        keep = np.ones(len(fp), dtype=bool)
        keep[1:-1] = (np.diff(tp, n=2) != 0) | (np.diff(fp, n=2) != 0)
        tpr, fpr = np.zeros(keep.sum() + 1), np.zeros(keep.sum() + 1)
        tpr[1:] = tp[keep] / tp[-1]
        fpr[1:] = fp[keep] / fp[-1]
        losses[index] = 1 - np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return losses


def _batches(library):
    batch_size = max(1, _BATCH_ELEMENTS // library[0].size)
    for start in range(0, len(library), batch_size):
        yield slice(start, start + batch_size), library[start : start + batch_size]


def _auc_candidates(library, folds):
    def candidates(total, size, counts):
        losses = np.zeros(len(library))
        for indices, batch in _batches(library):
            averaged = (total + batch) / size
            averaged /= averaged.sum(axis=2, keepdims=True)
            if not np.isfinite(averaged).all():
                return np.arange(len(library))
            for rows, target in folds:
                losses[indices] += _auc_loss(averaged[:, rows, 1], target)
        # Shortlist near ties for native evaluation, including scores that
        # round to the same value after averaging folds.
        error = 8 * _FLOAT.eps * (max(len(target) for _, target in folds) + len(folds) + 1)
        return _contenders(losses - error, losses + error)

    return candidates


def _contenders(lower, upper):
    """Include every candidate whose loss interval can contain the minimum."""
    if np.isfinite(lower).all() and np.isfinite(upper).all():
        return np.flatnonzero(lower <= upper.min())
    return np.arange(len(lower))


def _log_candidates(library, folds):
    true_columns = np.concatenate([target for _, target in folds])
    rows = np.arange(len(true_columns))
    true_probabilities = np.ascontiguousarray(library[:, rows, true_columns])
    masses = library.sum(axis=2)
    # The projected denominator changes the order of sums and divisions.
    # With nonnegative probabilities this perturbs log loss only by roundoff.
    reduction_depth = max(len(target) for _, target in folds).bit_length()
    error = 32 * _FLOAT.eps * (library.shape[2] + reduction_depth + len(folds) + 1)

    def candidates(total, size, counts):
        probabilities = (total[rows, true_columns] + true_probabilities) / (total.sum(axis=1) + masses)
        np.clip(probabilities, _FLOAT.eps, 1 - _FLOAT.eps, out=probabilities)
        np.log(probabilities, out=probabilities)
        losses = np.zeros(len(library))
        for rows_in_fold, _ in folds:
            losses -= probabilities[:, rows_in_fold].mean(axis=1)
        losses /= len(folds)
        return _contenders(losses - error, losses + error)

    return candidates


def _rmse_candidates(library, folds, iterations):
    if len(library) > min(128, max(24, 4 * iterations)):
        return _direct_rmse_candidates(library, folds)

    products = []
    for rows, target in folds:
        values = library[:, rows]
        scale = max(abs(values.min()), abs(values.max()), abs(target.min()), abs(target.max()))
        # Avoid overflow in products of residuals, including intermediate sums.
        if scale > np.sqrt(_FLOAT.max / len(target)) / (4 * iterations):
            return None
        residuals = values - target
        gram = (residuals @ residuals.T) / len(target)
        norms = np.sqrt(gram.diagonal())
        products.append((gram, norms, scale, len(target)))

    def candidates(total, size, counts):
        lower, upper = np.zeros(len(library)), np.zeros(len(library))
        for gram, norms, scale, rows in products:
            cross = gram @ counts
            mse = (counts @ cross + 2 * cross + gram.diagonal()) / size**2
            # Bound dot product roundoff using residual norms. Near cancellation
            # the interval can reach zero, so score those contenders directly.
            norm = (counts @ norms + norms) / size
            product_error = 8 * _FLOAT.eps * (rows + len(library) + 4) * norm**2 + _FLOAT.tiny
            # The direct scorer averages the original predictions before
            # subtracting the target. Bound this separate source of roundoff.
            average_error = 8 * _FLOAT.eps * (size + len(folds) + 4) * scale
            lower += np.sqrt(np.maximum(mse - product_error, 0)) - average_error
            upper += np.sqrt(np.maximum(mse + product_error, 0)) + average_error
        return _contenders(lower, upper)

    return candidates


def _direct_rmse_candidates(library, folds):
    """Batch direct arithmetic when the number of Gram products is too high."""
    reduction_error = 8 * _FLOAT.eps * (max(len(target) for _, target in folds) + len(folds) + 1)

    def candidates(total, size, counts):
        losses = np.zeros(len(library))
        for indices, batch in _batches(library):
            averaged = (total + batch) / size
            for rows, target in folds:
                residuals = averaged[:, rows] - target
                np.square(residuals, out=residuals)
                losses[indices] += np.sqrt(residuals.mean(axis=1))
        error = reduction_error * losses + np.sqrt(_FLOAT.tiny)
        return _contenders(losses - error, losses + error)

    return candidates


def candidate_screen(predictions, metric, folds, classes, iterations):
    """Return a shortlist function, or use ordinary metric calls."""
    if metric not in {"roc_auc", "log_loss", "rmse"}:
        return None
    if metric == "log_loss":
        # Earlier scikit-learn versions use other clipping and normalization rules.
        try:
            if NumpyVersion(sklearn_version) < "1.7.0":
                return None
        except ValueError:
            return None
    if metric == "rmse":
        if classes is not None:
            return None
    elif (
        classes is None
        or classes.dtype.kind not in "biu"
        or len(classes) < 2
        or (metric == "roc_auc" and len(classes) != 2)
        or np.any(classes[1:] <= classes[:-1])
    ):
        return None
    targets = _fold_targets(metric, folds, classes)
    if not targets:
        return None
    shape = (targets[-1][0].stop,)
    if classes is not None:
        shape += (len(classes),)
    for prediction in predictions:
        if prediction.shape != shape or prediction.dtype != np.float64 or not np.isfinite(prediction).all():
            return None
        if classes is not None and (
            prediction.min() < 0
            or prediction.max() > 1
            or not np.allclose(prediction.sum(axis=1), 1, atol=1e-8, rtol=1e-8)
        ):
            return None
    library = np.stack(predictions)
    if metric == "roc_auc":
        return _auc_candidates(library, targets)
    if metric == "log_loss":
        return _log_candidates(library, targets)
    return _rmse_candidates(library, targets, iterations)
