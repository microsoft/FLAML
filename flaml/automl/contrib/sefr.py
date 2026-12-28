"""SEFR: a linear-time, closed-form classifier.

Reference:
    Keshavarz, Saniee Abadeh, Rawassizadeh (2020).
    "SEFR: A Fast Linear-Time Classifier for Ultra-Low Power Devices".
    https://arxiv.org/abs/2006.04620

SEFR derives one weight per feature plus a bias from class-conditional feature
means. Fitting is a closed form with no iterative optimization, and takes three
passes over the data whatever the number of classes: the feature range, the
per-class feature sums (one sparse one-hot matrix product), and the spread of
the training scores (in row chunks). Every one-vs-rest head and its Eq. 9 bias
follow from the per-class sums. Beyond the scaled input, fitting needs
O(n_samples + n_classes * n_features) auxiliary memory plus bounded score chunks;
it does not retain a full n_samples * n_classes score matrix.
The optional "platt" calibration adds an iterative fit of n_classes + 1
parameters on at most ``_CALIBRATION_MAX_ENTRIES`` training margins.

A binary SEFR head is ``n_features + 1`` floats; the fitted classifier also
stores the per-feature scaling parameters, one head per class for multiclass
targets, and the calibration (one scale, plus one bias per class).

It is implemented here in NumPy rather than pulled in as a dependency: the whole
algorithm is a handful of array operations, and FLAML's only required dependency
is NumPy.
"""

from __future__ import annotations

import inspect
import numbers
import threading
import time
import warnings
from contextlib import contextmanager

import numpy as np

try:
    from scipy.sparse import issparse
except ImportError:

    def issparse(X):
        return False


try:
    from sklearn.base import BaseEstimator as SKLearnBaseEstimator
    from sklearn.base import ClassifierMixin, clone
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.utils.multiclass import check_classification_targets
    from sklearn.utils.validation import check_is_fitted

    try:
        from sklearn.utils.validation import validate_data as _validate_data  # scikit-learn >= 1.6
    except ImportError:

        def _validate_data(estimator, **kwargs):
            return estimator._validate_data(**kwargs)

except ImportError as e:
    print(f"scikit-learn is required for SEFREstimator. Please install it; error: {e}")

from flaml import tune
from flaml.automl.model import SKLearnEstimator
from flaml.automl.task import Task

_EPS = 1e-7
# Platt calibration fits n_classes + 1 parameters on the training margins. Past
# this many margin entries it uses a reproducible weighted stratified row subsample, which
# bounds its memory (two float64 arrays of this size) and barely changes the fit;
# with too many classes for even one row each, it keeps the sigmoid calibration.
_CALIBRATION_MAX_ENTRIES = 10_000_000
# Strength of the pull of the Platt slope (relative to the closed form) towards the
# closed form, against the weighted mean log loss; keeps separable data finite.
_CALIBRATION_PENALTY = 1e-3
# entries per chunk when scoring rows: the chunk's scores, and the feature values it
# copies (see _row_chunks)
_CHUNK_ENTRIES = 1_000_000
# created on first use: building a controller inspects the loaded libraries, while
# applying a limit through it is cheap, and SEFR-boost applies one per round
_BLAS_CONTROLLER = []
# BLAS thread counts are process-wide and threadpoolctl restores the count it found on
# entry, so overlapping limits in two threads could restore each other's counts
_BLAS_LOCK = threading.RLock()


@contextmanager
def _limit_blas(n_jobs):
    """Limit BLAS to ``n_jobs`` threads (joblib's convention) inside the block.

    None and -1 leave BLAS at its default. Limited blocks in different threads run one
    at a time. A no-op without threadpoolctl or joblib, which scikit-learn installs.
    """
    try:
        import threadpoolctl
        from joblib import effective_n_jobs
    except ImportError:
        threadpoolctl = None
    if n_jobs is None or n_jobs == -1 or threadpoolctl is None:
        yield
        return
    limits = effective_n_jobs(n_jobs)
    with _BLAS_LOCK:
        if hasattr(threadpoolctl, "ThreadpoolController"):  # threadpoolctl >= 3
            if not _BLAS_CONTROLLER:
                _BLAS_CONTROLLER.append(threadpoolctl.ThreadpoolController())
            limiter = _BLAS_CONTROLLER[0].limit(limits=limits, user_api="blas")
        else:  # threadpoolctl 2.x, which scikit-learn 1.0 allows
            limiter = threadpoolctl.threadpool_limits(limits=limits, user_api="blas")
        with limiter:
            yield


def _row_chunks(X, n_heads, rows=None):
    """``(start, end)`` bounds of the row chunks for scoring ``X``, or ``X[rows]``, against ``n_heads`` heads.

    A chunk holds at most about ``_CHUNK_ENTRIES`` scores, and copies at most about as many
    feature values: a sparse row slice copies its rows' stored entries, which are counted
    row by row because rows can differ a lot, and gathering dense rows by index (``rows``)
    copies them whole, while a dense row slice is a view. A single sparse row with more
    stored entries than that is a chunk of its own.
    """
    n = X.shape[0] if rows is None else rows.size
    per_row = n_heads if issparse(X) or rows is None else max(n_heads, X.shape[1])
    max_rows = max(1, _CHUNK_ENTRIES // max(1, per_row))
    if not issparse(X):
        return [(start, min(n, start + max_rows)) for start in range(0, n, max_rows)]
    lengths = np.diff(X.tocsr().indptr)
    if rows is not None:
        lengths = lengths[rows]
    ends = np.concatenate(([0], np.cumsum(lengths)))
    bounds, start = [], 0
    while start < n:
        # the last row whose entries still fit, at least one row, at most max_rows
        fit = int(np.searchsorted(ends, ends[start] + _CHUNK_ENTRIES, side="right")) - 1
        end = min(n, start + max_rows, max(start + 1, fit))
        bounds.append((start, end))
        start = end
    return bounds


def _class_sums(X, y_index, sample_weight, n_classes):
    """Weighted per-class feature sums, shape (n_classes, n_features), in one pass over ``X``."""
    from scipy.sparse import csr_matrix

    onehot = csr_matrix((sample_weight, (y_index, np.arange(X.shape[0]))), shape=(n_classes, X.shape[0]))
    sums = onehot @ X
    return sums.toarray() if issparse(sums) else np.asarray(sums)


def _to_dense_row(values):
    """Collapse the result of a column-wise reduction to a 1-D ndarray."""
    if issparse(values):
        values = values.toarray()
    return np.asarray(values).ravel()


def _fit_multinomial(margins, y_index, sample_weight, scale, bias):
    """Fit ``softmax(a * margins + b)`` to the labels by weighted maximum likelihood.

    Optimizes ``(a / scale, b)``, starting from the closed form ``(1, bias)``;
    ``a`` stays positive. The objective is the weighted mean log loss plus
    ``0.5 * _CALIBRATION_PENALTY * (a / scale - 1)^2``. Only the slope can diverge
    (on separable data); with it bounded the biases have a finite optimum, and
    leaving them unpenalized keeps rare classes' biases free. The objective does
    not change when the weights are rescaled (AdaBoost normalizes them to sum to
    1). Each step is
    O(n_samples * n_classes), with ``margins`` and one more array of its size in
    memory.
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    rows = np.arange(margins.shape[0])
    total = sample_weight.sum()
    start = np.concatenate([[1.0], bias])

    def loss_and_grad(theta):
        logits = margins * (theta[0] * scale)
        logits += theta[1:]
        norm = logsumexp(logits, axis=1)
        stretch = theta[0] - 1.0
        loss = np.dot(sample_weight, norm - logits[rows, y_index]) / total
        loss += 0.5 * _CALIBRATION_PENALTY * stretch * stretch
        # reuse the buffer for the weighted residuals w * (softmax - onehot)
        residual = logits
        residual -= norm[:, None]
        np.exp(residual, out=residual)
        residual[rows, y_index] -= 1.0
        residual *= sample_weight[:, None]
        grad = np.empty_like(theta)
        grad[0] = scale * np.einsum("ij,ij->", residual, margins)
        grad[1:] = residual.sum(axis=0)
        grad /= total
        grad[0] += _CALIBRATION_PENALTY * stretch
        return loss, grad

    bounds = [(1e-8, None)] + [(None, None)] * bias.size
    theta = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B", bounds=bounds).x
    return float(theta[0] * scale), theta[1:]


def _fit_binary(margins, is_positive, sample_weight, scale, bias):
    """Fit ``sigmoid(a * margins + b)``: the two-class case of ``_fit_multinomial``, same objective."""
    from scipy.optimize import minimize
    from scipy.special import expit

    target = is_positive.astype(np.float64)
    total = sample_weight.sum()

    def loss_and_grad(theta):
        logits = margins * (theta[0] * scale) + theta[1]
        stretch = theta[0] - 1.0
        loss = np.dot(sample_weight, np.logaddexp(0.0, logits) - target * logits) / total
        loss += 0.5 * _CALIBRATION_PENALTY * stretch * stretch
        residual = sample_weight * (expit(logits) - target)
        grad = np.array([scale * np.dot(residual, margins), residual.sum()]) / total
        grad[0] += _CALIBRATION_PENALTY * stretch
        return loss, grad

    theta = minimize(
        loss_and_grad, np.array([1.0, bias]), jac=True, method="L-BFGS-B", bounds=[(1e-8, None), (None, None)]
    ).x
    return float(theta[0] * scale), np.array([theta[1]])


def _summed_duplicates(X):
    """Validated ``X`` with each stored feature in a single entry.

    A CSR row may store one feature as several entries; its value is their sum, and
    the column maxima, the clip in ``_scale`` and a dense copy all use that sum.
    Finite entries can sum to infinity, which validation does not see and which
    would turn the spread and the scaled values into NaN, so the sums are checked
    here. Duplicates are summed on a private copy; canonical input is returned as is.
    """
    if not issparse(X) or X.has_canonical_format:
        return X
    X = X.copy()
    X.sum_duplicates()
    if not np.all(np.isfinite(X.data)):
        raise ValueError(
            "Input X has duplicate sparse entries whose sum overflows float64. "
            "Rescale the affected features so that each feature's total is finite."
        )
    return X


def _min_value(X):
    if issparse(X):
        return X.data.min() if X.nnz else 0.0
    return X.min() if X.size else 0.0


class SEFRClassifier(ClassifierMixin, SKLearnBaseEstimator):
    """Scalable, Efficient and Fast classifieR (SEFR).

    Binary targets are fit with the closed form of the paper (Eqs. 3-9);
    multiclass targets use the one-vs-rest scheme of Sec. 3.4.

    SEFR's weight formula is only meaningful for non-negative features, so every
    input reaches the SEFR heads in that domain or is rejected.

    Parameters
    ----------
    scaling : {"minmax", "none"}, default="minmax"
        "minmax" maps each feature to [0, 1] using the range seen in training,
        and clips values outside that range at prediction time. Sparse input is
        scaled by the column maximum instead, which preserves sparsity; that is
        only a valid [0, 1] map for non-negative data, so sparse input with
        negative entries is rejected at fit time. "none" uses the features as
        given and requires them to be non-negative.
    class_weight : dict, "balanced" or "none", default="none"
        Per-class misclassification costs c. They would cancel in the class
        means of Eq. 3-4, so they act on the calibrated decision instead: the
        closed-form calibration adds log(c) to each class's logit, and "platt"
        weights each sample's likelihood by the cost of its class. "balanced"
        sets c inversely proportional to each class's total sample weight.
        None is accepted as an alias of "none".
    threshold : {"sefr", "balanced"}, default="sefr"
        "sefr" is the class-count-weighted score average of Eq. 9. "balanced"
        is the unweighted midpoint of the two class score means.
    threshold_shift : float, default=0.0
        Shifts the bias by this many standard deviations of the training scores.
    calibration : {"sigmoid", "platt"}, default="sigmoid"
        SEFR produces margins, not probabilities. Margins m map to calibrated
        logits a * m + b, with one scale a > 0 shared by all heads and one bias
        b per head; probabilities are their sigmoid (binary) or softmax
        (multiclass). `decision_function` returns these logits and `predict`
        thresholds them at 0 (binary) or takes their argmax (multiclass), so
        `predict`, `decision_function` and `predict_proba` always agree.
        "sigmoid" is closed form: a is the inverse standard deviation of the
        training margins; b is log(c_1 / c_0) for binary targets, which keeps
        SEFR's Eq. 9 threshold unless class_weight is set, and the log of the
        cost-weighted class prior for multiclass targets.
        "platt" fits a and b by weighted maximum likelihood on the training
        margins, so the fitted intercept replaces the Eq. 9 threshold. It is
        iterative, so it gives up the closed form, but it usually gives a much
        better log_loss.
    eps : float, default=1e-7
        Stabilizer for the denominator of Eq. 5.
    n_jobs : int, default=None
        Number of BLAS threads for the matrix products of `fit` and
        `decision_function`, with joblib's convention (-1 is every core).
        None leaves the BLAS default. SEFR runs no other parallel work.
    """

    def __init__(
        self,
        scaling="minmax",
        class_weight="none",
        threshold="sefr",
        threshold_shift=0.0,
        calibration="sigmoid",
        eps=_EPS,
        n_jobs=None,
    ):
        self.scaling = scaling
        self.class_weight = class_weight
        self.threshold = threshold
        self.threshold_shift = threshold_shift
        self.calibration = calibration
        self.eps = eps
        self.n_jobs = n_jobs

    def _more_tags(self):  # scikit-learn < 1.6
        return {"requires_positive_X": self.scaling == "none", "X_types": ["2darray", "sparse"]}

    def __sklearn_tags__(self):  # scikit-learn >= 1.6
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.positive_only = self.scaling == "none"
        return tags

    def _check_params(self):
        if not (self.class_weight in (None, "none", "balanced") or isinstance(self.class_weight, dict)):
            raise ValueError(f"class_weight must be a dict, 'balanced' or 'none', got {self.class_weight!r}")
        for name, allowed in (
            ("scaling", ("minmax", "none")),
            ("threshold", ("sefr", "balanced")),
            ("calibration", ("sigmoid", "platt")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        for name, positive in (("eps", True), ("threshold_shift", False)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
            if positive and value <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        if self.n_jobs is not None and (
            isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, numbers.Integral) or self.n_jobs == 0
        ):
            raise ValueError(f"n_jobs must be None or a nonzero integer, got {self.n_jobs!r}")

    @staticmethod
    def _check_sample_weight(sample_weight, n_samples):
        if sample_weight is None:
            return np.ones(n_samples, dtype=np.float64)
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.ndim == 0:
            sample_weight = np.full(n_samples, float(sample_weight))
        if sample_weight.shape != (n_samples,):
            raise ValueError(f"sample_weight.shape == {sample_weight.shape}, expected {(n_samples,)}!")
        if not np.all(np.isfinite(sample_weight)):
            raise ValueError("sample_weight must be finite")
        if np.any(sample_weight < 0):
            raise ValueError("sample_weight must be non-negative")
        return sample_weight

    def _check_non_negative(self, X, reason):
        if _min_value(X) < 0:
            raise ValueError(
                f"Negative values in data passed to SEFRClassifier: SEFR requires non-negative features {reason}. "
                "Use dense input with scaling='minmax', or shift the features to be non-negative."
            )

    def _class_totals(self, y_index, sample_weight):
        """Per-class weight totals; a class with none would divide by zero in Eq. 3-4."""
        totals = np.bincount(y_index, weights=sample_weight, minlength=self.classes_.size)
        if np.any(totals <= 0):
            raise ValueError(
                f"Sample weights sum to zero for classes {self.classes_[totals <= 0].tolist()}; "
                "every class needs a positive total weight"
            )
        return totals

    def _fit_scaler(self, X):
        if issparse(X):
            self._check_non_negative(X, "for sparse input")
        if self.scaling == "none":
            self._check_non_negative(X, "when scaling='none'")
            self.offset_, self.spread_ = None, None
            return
        if issparse(X):
            # the input is non-negative, so dividing by the column maximum maps
            # it into [0, 1]; subtracting a column minimum would densify it
            self.offset_ = None
            spread = _to_dense_row(X.max(axis=0))
        else:
            self.offset_ = X.min(axis=0)
            spread = X.max(axis=0) - self.offset_
        spread[spread == 0] = 1.0
        self.spread_ = spread

    def _scale(self, X, copy=True):
        """``X`` scaled into ``[0, 1]``. ``copy=False`` scales a sparse ``X`` in place;
        pass it only for a matrix the caller owns, such as the private copy made by
        ``_summed_duplicates``."""
        if self.spread_ is None:
            self._check_non_negative(X, "when scaling='none'")
            return X
        if issparse(X) and self.offset_ is not None and np.any(self.offset_):
            # fitted on dense data with a nonzero minimum: subtracting it densifies
            # the input anyway, and skipping it would score sparse input differently
            X = X.toarray()
        if issparse(X):
            # divide each stored entry by its column's spread: this keeps X sparse, and
            # unlike multiplying by 1 / spread it cannot overflow for a tiny spread.
            # fit and decision_function have already summed duplicate entries
            # (_summed_duplicates), so the clip sees each feature's value.
            X = X.tocsr(copy=copy)
            # gather the spreads a block of entries at a time, so the only temporary
            # is a block, not another array as long as X.data
            for start in range(0, X.nnz, _CHUNK_ENTRIES):
                block = slice(start, start + _CHUNK_ENTRIES)
                X.data[block] /= self.spread_[X.indices[block]]
            np.clip(X.data, 0.0, 1.0, out=X.data)
            return X
        if copy:
            X = X.copy()
        if self.offset_ is not None:
            X -= self.offset_
        X /= self.spread_
        return np.clip(X, 0.0, 1.0, out=X)

    def _class_costs(self, class_totals):
        """Per-class costs, up to a common factor: only their ratios are used.

        They are scaled to a maximum of 1, so the inverse of a tiny class total
        ("balanced") or a huge cost cannot overflow.
        """
        if self.class_weight == "balanced":
            # proportional to class_totals.sum() / (n_classes * class_totals)
            return class_totals.min() / class_totals
        if isinstance(self.class_weight, dict):
            costs = np.array([self.class_weight.get(label, 1.0) for label in self.classes_], dtype=np.float64)
            if not np.all(np.isfinite(costs)) or np.any(costs < 0):
                raise ValueError("class_weight values must be finite and non-negative")
            largest = costs.max()
            return costs / largest if largest > 0 else costs
        return np.ones(self.classes_.size)

    def _fit_heads(self, X, y_index, sample_weight, class_totals):
        """Closed-form coef and Eq. 9 bias of every one-vs-rest head, from one pass over ``X``."""
        sums = _class_sums(X, y_index, sample_weight, self.classes_.size)
        if self.classes_.size == 2:
            pos_sums, pos_totals = sums[[1]], class_totals[[1]]
            neg_sums, neg_totals = sums[[0]], class_totals[[0]]
        else:
            pos_sums, pos_totals = sums, class_totals
            neg_sums = np.zeros_like(sums)
            neg_sums[1:] = np.cumsum(sums[:-1], axis=0)
            neg_sums[:-1] += np.cumsum(sums[:0:-1], axis=0)[::-1]
            neg_totals = np.zeros_like(class_totals)
            neg_totals[1:] = np.cumsum(class_totals[:-1])
            neg_totals[:-1] += np.cumsum(class_totals[:0:-1])[::-1]
        avg_pos = pos_sums / pos_totals[:, None]
        avg_neg = neg_sums / neg_totals[:, None]
        coef = (avg_pos - avg_neg) / (avg_pos + avg_neg + self.eps)

        # scores are linear in x, so each class's mean score is its mean row times coef
        score_pos = np.einsum("hd,hd->h", avg_pos, coef)
        score_neg = np.einsum("hd,hd->h", avg_neg, coef)
        if self.threshold == "balanced":
            bias = 0.5 * (score_pos + score_neg)
        else:
            bias = (neg_totals * score_pos + pos_totals * score_neg) / (neg_totals + pos_totals)
        score_mean = (sums.sum(axis=0) / class_totals.sum()) @ coef.T
        return coef, bias, score_mean

    def _score_std(self, X, sample_weight, score_mean):
        """Weighted standard deviation of each head's training scores, in row chunks."""
        bounds = _row_chunks(X, self.coef_.shape[0])
        second = np.zeros(self.coef_.shape[0])
        for start, end in bounds:
            # a sparse row slice is a copy, so take X itself when it is a single chunk
            rows = X if len(bounds) == 1 else X[start:end]
            centered = np.asarray(rows @ self.coef_.T) - score_mean
            second += sample_weight[start:end] @ (centered * centered)
        return np.sqrt(second / sample_weight.sum())

    def _calibration_sample(self, y_index, weights):
        """All rows, or a reproducible stratified subsample of the weighted training rows.

        Within each class, rows are drawn by systematic sampling proportional to their
        weight, and each draw carries an equal share of the class's total weight, so the
        subsample represents the weighted rows of every class and keeps its total.
        Returns ``(rows, weights)``, or ``(None, None)`` when one row per class is
        already past ``_CALIBRATION_MAX_ENTRIES``.
        """
        n_classes = self.classes_.size
        max_rows = _CALIBRATION_MAX_ENTRIES // (2 if n_classes == 2 else n_classes)
        if y_index.size <= max_rows:
            return np.arange(y_index.size), weights
        if max_rows < n_classes:
            return None, None
        positive = np.flatnonzero(weights > 0)
        counts = np.bincount(y_index[positive], minlength=n_classes)
        # every class gets its share of the draws and at least one, max_rows in all
        quota = np.maximum(1, counts * (max_rows - n_classes) // positive.size)
        # positive-weight rows grouped by class, in random order within a class so that
        # the evenly spaced draws cannot alias with the order of the rows
        rng = np.random.default_rng(0)
        order = positive[np.lexsort((rng.random(positive.size), y_index[positive]))]
        offsets = rng.random(n_classes)
        hits = np.zeros(order.size, dtype=np.int64)
        totals = np.empty(n_classes)
        end = 0
        for k in range(n_classes):
            start, end = end, end + counts[k]
            # the draws sit at offsets[k] + 0, 1, ..., quota[k] - 1 on the class's
            # cumulative weight scaled to [0, quota[k]]; a row is hit once per draw in
            # its interval, so a row heavier than one draw's share is always kept
            edges = np.cumsum(weights[order[start:end]])
            totals[k] = edges[-1]
            # normalize before scaling: quota / total overflows for subnormal weights
            edges = edges / edges[-1] * quota[k]
            edges[-1] = quota[k]
            hits[start:end] = np.diff(np.floor(edges - offsets[k]), prepend=np.floor(-offsets[k]))
        picked = hits > 0
        rows, hits = order[picked], hits[picked]
        row_weights = hits * (totals / quota)[y_index[rows]]
        by_row = np.argsort(rows)
        return rows[by_row], row_weights[by_row]

    def _fit_calibration(self, X, y_index, sample_weight, costs, score_mean, score_std):
        """Return the scale ``a`` and per-head biases ``b`` of the calibrated logits."""
        # pooled spread of the margins (scores - intercept) over every head and sample
        margin_mean = score_mean - self.intercept_
        spread = np.sqrt(np.mean(score_std**2 + (margin_mean - margin_mean.mean()) ** 2))
        scale = 1.0 / (spread or 1.0)
        weights = sample_weight * costs[y_index]
        # the calibration only depends on the weights' ratios; large costs could
        # otherwise overflow their sums
        weights /= weights.max()
        if self.classes_.size == 2:
            # a difference of logs: the ratio itself can overflow when it is huge
            bias = np.log(costs[[1]]) - np.log(costs[[0]])
        else:
            bias = np.log(np.bincount(y_index, weights=weights, minlength=self.classes_.size) / weights.sum())
        if self.calibration == "sigmoid":
            return scale, bias

        rows, row_weights = self._calibration_sample(y_index, weights)
        if rows is None:
            warnings.warn(
                f"Platt calibration of {self.classes_.size} classes exceeds _CALIBRATION_MAX_ENTRIES "
                "with one row per class; using sigmoid calibration instead",
                UserWarning,
            )
            return scale, bias
        if rows.size == X.shape[0]:
            # every row: score X in place, since indexing it would copy it whole
            margins = np.asarray(X @ self.coef_.T)
        else:
            # gather the subsample in row chunks, so the copied features stay bounded
            margins = np.empty((rows.size, self.coef_.shape[0]))
            for start, end in _row_chunks(X, self.coef_.shape[0], rows):
                margins[start:end] = np.asarray(X[rows[start:end]] @ self.coef_.T)
        margins -= self.intercept_
        if self.classes_.size == 2:
            return _fit_binary(margins[:, 0], y_index[rows] == 1, row_weights, scale, bias[0])
        return _fit_multinomial(margins, y_index[rows], row_weights, scale, bias)

    def fit(self, X, y, sample_weight=None):
        self._check_params()
        with _limit_blas(self.n_jobs):
            return self._fit(X, y, sample_weight)

    def _fit(self, X, y, sample_weight):
        X, y = _validate_data(self, X=X, y=y, accept_sparse="csr", dtype=np.float64)
        validated = X
        X = _summed_duplicates(X)
        check_classification_targets(y)
        self.classes_, y_index = np.unique(y, return_inverse=True)
        if self.classes_.size < 2:
            raise ValueError(
                "SEFR needs samples of at least 2 classes in the data, "
                f"but the data contains only one class: {self.classes_[0]}"
            )

        sample_weight = self._check_sample_weight(sample_weight, X.shape[0])
        # the fit only depends on the weights' ratios; rescaling them to a maximum of 1
        # keeps their sums from overflowing and the score variance from underflowing
        largest = sample_weight.max(initial=0.0)
        if largest > 0:
            sample_weight = sample_weight / largest
        class_totals = self._class_totals(y_index, sample_weight)
        costs = self._class_costs(class_totals)
        self._class_totals(y_index, sample_weight * costs[y_index])

        # Zero-weight rows must not reach scaling, scoring, or calibration.
        positive = sample_weight > 0
        if not np.all(positive):
            X, y_index, sample_weight = X[positive], y_index[positive], sample_weight[positive]
        self._fit_scaler(X)
        # X is a private copy once duplicates were summed or zero-weight rows dropped,
        # so scaling can reuse it; otherwise it may share the caller's arrays
        copy = X is validated
        del validated
        X = self._scale(X, copy=copy)

        self.coef_, self.intercept_, score_mean = self._fit_heads(X, y_index, sample_weight, class_totals)
        score_std = self._score_std(X, sample_weight, score_mean)
        if self.threshold_shift:
            self.intercept_ = self.intercept_ + self.threshold_shift * np.where(score_std > 0, score_std, 1.0)
        self.calibration_scale_, self.calibration_bias_ = self._fit_calibration(
            X, y_index, sample_weight, costs, score_mean, score_std
        )
        return self

    def decision_function(self, X):
        check_is_fitted(self)
        validated = _validate_data(self, X=X, accept_sparse="csr", dtype=np.float64, reset=False)
        X = _summed_duplicates(validated)
        with _limit_blas(self.n_jobs):
            scores = self._raw_scores(X, private=X is not validated) - self.intercept_
        scores = scores * self.calibration_scale_ + self.calibration_bias_
        return scores.ravel() if self.coef_.shape[0] == 1 else scores

    def _raw_scores(self, X, private=False):
        """``scale(X) @ coef.T`` for validated input; ``private`` means ``X`` may be scaled in place."""
        if not (issparse(X) and self.offset_ is not None and np.any(self.offset_)):
            return np.asarray(self._scale(X, copy=not private) @ self.coef_.T)
        # fitted on dense data with a nonzero minimum: subtracting it densifies a
        # sparse batch, so densify and score a bounded block of rows at a time
        scores = np.empty((X.shape[0], self.coef_.shape[0]))
        chunk = max(1, _CHUNK_ENTRIES // max(1, X.shape[1], self.coef_.shape[0]))
        for start in range(0, X.shape[0], chunk):
            scores[start : start + chunk] = self._scale(X[start : start + chunk].toarray()) @ self.coef_.T
        return scores

    def predict(self, X):
        scores = self.decision_function(X)
        if self.coef_.shape[0] == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        if self.coef_.shape[0] == 1:
            from scipy.special import expit

            # each column from its own logit, so neither loses precision near 0
            return np.column_stack([expit(-scores), expit(scores)])
        proba = np.exp(scores - scores.max(axis=1, keepdims=True))
        return proba / proba.sum(axis=1, keepdims=True)


def _adaboost_estimator_param():
    """AdaBoostClassifier's ``base_estimator`` was renamed ``estimator`` in scikit-learn 1.2."""
    params = inspect.signature(AdaBoostClassifier.__init__).parameters
    return "estimator" if "estimator" in params else "base_estimator"


class _BudgetedAdaBoostClassifier(AdaBoostClassifier):
    """AdaBoostClassifier that stops adding rounds when the next one would pass a deadline.

    ``SEFRBoostEstimator`` sets ``_deadline`` (a ``time.time()`` value) for the length of
    one fit. It is not a constructor parameter, so ``get_params`` and ``clone`` are
    AdaBoostClassifier's. Stopping goes through AdaBoost's own early termination, which
    keeps the rounds already fitted. The first round always runs.
    """

    _deadline = None

    def _boost(self, iboost, X, y, sample_weight, random_state):
        if iboost == 0:
            self._boost_start = time.time()
        elif self._deadline is not None:
            now = time.time()
            # assume the next round takes as long as the average one so far. A round
            # that would end exactly at the deadline is not started either: with a
            # budget of 0 and a clock that has not ticked since the fit began, both
            # sides are equal, and only the first round may run.
            if now + (now - self._boost_start) / iboost >= self._deadline:
                return None, None, None
        return super()._boost(iboost, X, y, sample_weight, random_state)


class SEFREstimator(SKLearnEstimator):
    """The class for tuning SEFR."""

    @classmethod
    def search_space(cls, **params) -> dict:
        return {
            "class_weight": {
                "domain": tune.choice(["none", "balanced"]),
                "init_value": "none",
            },
            "threshold": {
                "domain": tune.choice(["sefr", "balanced"]),
                "init_value": "sefr",
            },
            "threshold_shift": {
                "domain": tune.uniform(lower=-1.0, upper=1.0),
                "init_value": 0.0,
            },
            "calibration": {
                "domain": tune.choice(["sigmoid", "platt"]),
                "init_value": "sigmoid",
            },
        }

    @classmethod
    def cost_relative2lgbm(cls) -> float:
        return 1.0

    def config2params(self, config: dict) -> dict:
        params = super().config2params(config)
        params.pop("random_state", None)
        return params

    def __init__(self, task: Task = "binary", **config):
        super().__init__(task, **config)
        assert self._task.is_classification(), "SEFR is for classification tasks only"
        self.estimator_class = SEFRClassifier


class SEFRBoostEstimator(SKLearnEstimator):
    """The class for tuning AdaBoost over SEFR base learners.

    SEFR has no hyperparameters of its own to trade accuracy against cost, so on
    its own it gives the search very little to do. Boosting it keeps the
    closed-form base learner while giving FLAML a real, cheap-to-traverse search
    space.
    """

    ITER_HP = "n_estimators"
    DEFAULT_ITER = 50

    @classmethod
    def search_space(cls, data_size, **params) -> dict:
        upper = max(5, min(1024, int(data_size[0])))
        space = {
            "n_estimators": {
                "domain": tune.lograndint(lower=4, upper=upper),
                "init_value": 4,
                "low_cost_init_value": 4,
            },
            "learning_rate": {
                "domain": tune.loguniform(lower=1 / 1024, upper=1.0),
                "init_value": 0.1,
            },
        }
        base_space = SEFREstimator.search_space(**params)
        # no class_weight: AdaBoost reweights the rows itself and scores each base
        # learner by its plain weighted error, which a cost-shifted decision can push
        # past chance on imbalanced data (then the first round fails to fit).
        # SAMME.R (scikit-learn < 1.6) weights the base learners by their probabilities,
        # so fitted calibration pays off more here than for a single SEFR model
        space["calibration"] = dict(base_space["calibration"], init_value="platt")
        return space

    @classmethod
    def cost_relative2lgbm(cls) -> float:
        return 5.0

    def config2params(self, config: dict) -> dict:
        params = super().config2params(config)
        # every SEFRClassifier option configures the base learners, n_jobs included
        # (AdaBoost runs no parallel work); the two estimators share no parameter name
        base_params = {key: params.pop(key) for key in SEFRClassifier().get_params() if key in params}
        params.setdefault(_adaboost_estimator_param(), SEFRClassifier(**base_params))
        if "random_state" not in params:
            params["random_state"] = 24092023
        return params

    def __init__(self, task: Task = "binary", **config):
        super().__init__(task, **config)
        assert self._task.is_classification(), "SEFR is for classification tasks only"
        self.estimator_class = _BudgetedAdaBoostClassifier
        # _fit records the rounds it kept in params[ITER_HP]; every fit (each CV fold
        # reuses this object) still asks for the rounds the config requested
        self._requested_rounds = self.params.get(self.ITER_HP)
        self._kept_rounds = 0

    def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
        # stop adding rounds once the next one would overrun the budget, keeping the
        # rounds fitted so far, as FLAML does for LightGBM and XGBoost. A budget of 0 or
        # less (time already used up) keeps only the first round; None is no budget.
        self._deadline = time.time() + budget if budget is not None else None
        try:
            return super().fit(X_train, y_train, budget, free_mem_ratio, **kwargs)
        finally:
            self._deadline = None

    def _fit(self, X_train, y_train, **kwargs):
        start = time.time()
        # like the parent, keep group metadata away from the classifier's fit
        kwargs.pop("groups", None)
        X_train = self._preprocess(X_train)
        params = dict(self.params)
        if self._requested_rounds is None:
            params.pop(self.ITER_HP, None)
        else:
            params[self.ITER_HP] = self._requested_rounds
        model = self.estimator_class(**params)
        model._deadline = getattr(self, "_deadline", None)
        try:
            model.fit(X_train, y_train, **kwargs)
        except ValueError as e:
            # SAMME (the only algorithm from scikit-learn 1.6) refuses a first base learner
            # that is no better than chance; there is nothing to boost, so fit that learner
            if "worse than random" not in str(e):
                raise
            model = clone(self.params[_adaboost_estimator_param()]).fit(X_train, y_train, **kwargs)
            rounds = 1
        else:
            del model._deadline  # back to the class default: the fitted model has no deadline
            rounds = len(model.estimators_)
        # FLAML saves params[ITER_HP] as the trial's config, and the final model is retrained
        # from it (usually without a budget), so record the rounds that were kept: across
        # CV folds, the most any fold kept, so one fold that stops early (a deadline, or
        # a perfect fit) does not truncate the retrained model
        self._kept_rounds = max(self._kept_rounds, rounds)
        self.params[self.ITER_HP] = self._kept_rounds
        self._model = model
        return time.time() - start
