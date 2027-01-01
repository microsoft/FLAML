# Copyright (c) FLAML authors. All rights reserved.
# Licensed under the MIT License.

"""Caruana ensemble selection for local tabular AutoML searches."""

from collections import Counter
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import Bunch

from flaml.automl._ensemble_fast import candidate_screen, distinct_predictions
from flaml.automl.logger import logger
from flaml.automl.ml import _align_class_probabilities, _eval_estimator, is_min_metric, metric_loss_score

_LABEL_METRICS = {"accuracy", "f1", "micro_f1", "macro_f1"}
_BINARY_METRICS = {"roc_auc", "ap", "roc_auc_weighted"}


def caruana_options(ensemble):
    """Return a fresh set of options, or None for the existing stacking and single-model modes."""
    if isinstance(ensemble, str):
        ensemble = {"method": ensemble}
    if not isinstance(ensemble, dict) or "method" not in ensemble:
        return None
    if ensemble["method"] != "caruana":
        raise ValueError("Use ensemble='caruana' for weighted voting, True for stacking or False for a single model.")
    unknown = ensemble.keys() - {"method", "iterations", "max_candidates"}
    if unknown:
        raise ValueError(f"Unsupported Caruana ensemble options: {sorted(unknown)}")
    options = {key: ensemble.get(key, default) for key, default in (("iterations", 15), ("max_candidates", 50))}
    for key, value in options.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
    return options


@dataclass
class _Candidate:
    learner: str
    config: dict
    loss: float
    predictions: np.ndarray


def _select(predictions, score, iterations, *, metric=None, folds=(), classes=None):
    """Maximize a signed score, breaking ties by individual rank, then trial order."""
    scores = [score(prediction) for prediction in predictions]
    ranked = sorted((i for i, value in enumerate(scores) if np.isfinite(value)), key=scores.__getitem__, reverse=True)
    if not ranked:
        raise ValueError("Caruana selection requires at least one finite validation score.")
    best = scores[ranked[0]]
    # Azure-style initialization of Caruana et al.'s forward selection with replacement.
    threshold = best * (0.95 if best > 0 else 1.05)
    within_margin = sum(scores[index] >= threshold for index in ranked)
    size = min(5, max(1, iterations // 2), within_margin)
    picks = ranked[:size]
    total = sum(predictions[index] for index in picks)

    def evaluate(values, count):
        average = values / count
        if average.ndim == 2:
            average /= average.sum(axis=1, keepdims=True)
        return score(average)

    best_score = evaluate(total, size)
    best_size = size
    representatives, screen = ranked, None
    if (
        metric in {"roc_auc", "log_loss", "rmse"}
        and size < iterations
        and len(ranked) > 1
        and all(weight is None for _, weight in folds)
        and all(predictions[i].dtype == np.float64 and predictions[i].flags.c_contiguous for i in ranked)
    ):
        representatives, positions = distinct_predictions(predictions, ranked)
        screen = candidate_screen([predictions[i] for i in representatives], metric, folds, classes, iterations)
        if screen is not None:
            counts = np.zeros(len(representatives))
            for index in picks:
                counts[positions[index]] += 1
        else:
            representatives = ranked
    for count in range(size + 1, iterations + 1):
        next_score, choice = -np.inf, ranked[0]
        contenders = range(len(representatives)) if screen is None else screen(total, count, counts)
        for position in contenders:
            index = representatives[position]
            value = evaluate(total + predictions[index], count)
            if value > next_score:
                next_score, choice = value, index
        picks.append(choice)
        if screen is not None:
            counts[positions[choice]] += 1
        total += predictions[choice]
        if next_score > best_score:
            best_score, best_size = next_score, count

    counts = Counter(picks[:best_size])
    return {index: count / best_size for index, count in counts.items()}, best_score


def _metric_input(prediction, metric, classes):
    if metric in _LABEL_METRICS:
        return classes[prediction.argmax(axis=1)]
    if metric in _BINARY_METRICS:
        return prediction[:, 1]
    return prediction


class _Vote:
    @property
    def model(self):
        return self

    def score(self, X, y, sample_weight=None, metric=None):
        if metric is None:
            return super().score(X, y, sample_weight=sample_weight)
        classes = getattr(self, "classes_", None)
        prediction = self.predict_proba(X) if classes is not None else self.predict(X)
        loss = metric_loss_score(metric, _metric_input(prediction, metric, classes), y, classes, sample_weight)
        return loss if is_min_metric(metric) else 1 - loss


def _probabilities(estimator, X, classes):
    """Align before selecting the positive column and use the same clipping precision throughout."""
    raw = np.asarray(estimator.predict_proba(X))
    if raw.ndim == 1 and len(classes) == 2:
        raw = np.column_stack((1 - raw, raw))
    probabilities = np.asarray(_align_class_probabilities(raw, estimator, classes), dtype=float)
    if probabilities.shape != (X.shape[0], len(classes)):
        return np.full((X.shape[0], len(classes)), np.nan)
    mass = probabilities.sum(axis=1, keepdims=True)
    # Invalid rows must stay invalid when scored or used for prediction.
    mass[(probabilities < 0).any(axis=1) | (mass[:, 0] <= 0)] = np.nan
    with np.errstate(invalid="ignore"):
        return probabilities / mass


class _ProbabilityView:
    """Give FLAML's metric evaluator the same probabilities used by the final vote."""

    def __init__(self, estimator, classes, X_val):
        self.estimator = estimator
        self.classes_ = classes
        self.X_val = X_val
        self.validation = None
        self._supports_in_sample_prediction = getattr(estimator, "_supports_in_sample_prediction", True)

    def predict_proba(self, X):
        prediction = _probabilities(self.estimator, X, self.classes_)
        if X is self.X_val:
            # The native binary scorer returns only the positive column.
            self.validation = prediction
        return prediction


class _Classifier(_Vote, VotingClassifier):
    def predict_proba(self, X):
        probabilities = [_probabilities(model, X, self.classes_) for model in self.estimators_]
        prediction = np.average(probabilities, axis=0, weights=self.weights)
        return prediction / prediction.sum(axis=1, keepdims=True)


class _Regressor(_Vote, VotingRegressor):
    pass


def check_caruana_metric(metric, task):
    """Reject metrics that cannot score a vote from the stored predictions."""
    if task.is_classification():
        supported = _LABEL_METRICS | {"log_loss"}
        if task.is_binary():
            supported |= _BINARY_METRICS
        else:
            supported |= {"roc_auc_ovr", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr_weighted"}
    else:
        supported = {"r2", "mse", "rmse", "mae", "mape"}
    if not isinstance(metric, str) or metric not in supported:
        raise ValueError(f"Caruana voting requires a built-in metric for the task. Choose from {sorted(supported)}.")


def _partitions(state, split_type):
    """Replay only the built-in deterministic splits supported by Caruana."""
    if state.kf is None:
        yield "holdout", state.y_train, state.y_val, state.weight_val
        return
    y = np.asarray(state.y_train)
    weights = state.sample_weight_all
    folds = state.kf.split(state.X_train, y, getattr(state.kf, "groups", None))
    for index, (train, validation) in enumerate(folds, 1):
        weight = None if weights is None else np.asarray(weights)[validation]
        yield f"{split_type} fold {index}", y[train], y[validation], weight


def check_caruana_partitions(state, split_type, estimators):
    """Reject unsupported partitions before opening the training log or running any trial."""
    metric = state.metric
    if not state.task.is_classification():
        if metric == "r2":
            for partition, _, validation, _ in _partitions(state, split_type):
                if len(validation) < 2:
                    raise ValueError(
                        f"Caruana voting with metric='r2' requires at least two validation rows in {partition}. "
                        "Increase the validation size, use fewer folds or choose 'rmse'."
                    )
        return

    classes, counts = np.unique(state.y_train_all, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Caruana classification requires at least two classes in the training data.")
    ranking = metric.startswith("roc_auc") or metric == "ap"
    needs_two = sorted({"lrl1", "lrl2", "sgd", "svc"}.intersection(estimators))
    if not ranking and not needs_two:
        return

    if state.kf is not None and split_type == "stratified":
        n_splits = state.kf.get_n_splits()
        if ranking and counts.min() < n_splits:
            raise ValueError(
                f"Caruana voting with metric='{metric}' requires at least {n_splits} rows per class for "
                f"{n_splits}-fold stratified cross-validation. Use fewer folds if each class has at least "
                "two rows, choose metric='log_loss' with a compatible learner, or collect more observations."
            )
        # Class counts guarantee coverage here. Other splits and zero weights need individual checks.
        if counts.min() >= n_splits and state.sample_weight_all is None:
            return

    for partition, train, validation, weight in _partitions(state, split_type):
        if not ranking:
            if len(np.unique(train)) < 2:
                raise ValueError(
                    f"Caruana voting with {', '.join(needs_two)} requires at least two training classes in {partition}. "
                    "Change the split or use a learner that can fit a single class, such as 'rf'."
                )
            continue
        if metric.startswith("roc_auc_ovo") and (
            weight is not None or (state.log_training_metric and state.sample_weight_all is not None)
        ):
            raise ValueError(
                f"Caruana voting with metric='{metric}' cannot score sample_weight. Use 'roc_auc_ovr' or omit weights."
            )
        if weight is not None:
            validation = np.asarray(validation)[np.asarray(weight) > 0]
        for side, labels in (("training", train), ("validation", validation)):
            missing = np.setdiff1d(classes, labels)
            if missing.size:
                qualifier = " with positive weight" if side == "validation" and weight is not None else ""
                raise ValueError(
                    f"Caruana voting with metric='{metric}' requires every class{qualifier} in the {side} data "
                    f"of {partition}. Missing classes: {missing.tolist()}. "
                    "Change the split or consider 'log_loss' if the learner supports the training classes."
                )


class CaruanaSelection:
    """Collect a bounded trial library through FLAML's local validation metric callback."""

    def __init__(self, state, iterations, max_candidates):
        self.metric = state.metric
        self.task = state.task
        self.log_training_metric = state.log_training_metric
        self.iterations = iterations
        self.max_candidates = max_candidates
        self.n_folds = state.kf.get_n_splits() if state.kf is not None else 1
        self.classes = np.unique(state.y_train_all) if self.task.is_classification() else None
        self.folds = []
        self.pending = []
        self.candidates = []

    def __call__(
        self,
        X_val,
        y_val,
        estimator,
        labels,
        X_train,
        y_train,
        weight_val,
        weight_train,
        config,
        groups_val,
        groups_train,
    ):
        # Align probabilities before FLAML scores the trial and applies the candidate limit.
        view = None
        if self.classes is not None and self.metric not in _LABEL_METRICS:
            view = _ProbabilityView(estimator, self.classes, X_val)
        loss, metrics, _, prediction = _eval_estimator(
            config,
            view or estimator,
            X_train,
            y_train,
            X_val,
            y_val,
            weight_val,
            groups_val,
            self.metric,
            self.task,
            self.classes,
            self.log_training_metric,
            {"sample_weight": weight_train, "groups": groups_train},
        )
        position = len(self.pending)
        if position == len(self.folds):
            self.folds.append((np.asarray(y_val), weight_val))
        else:
            target, weight = self.folds[position]
            if not np.array_equal(target, y_val) or not np.array_equal(weight, weight_val):
                raise ValueError("Validation targets or weights changed between Caruana trials.")
        if np.isfinite(loss):
            if self.metric in _LABEL_METRICS:
                try:
                    prediction = _probabilities(estimator, X_val, self.classes)
                except (AttributeError, NotImplementedError):
                    logger.warning("Skipping a Caruana candidate without predict_proba.")
                    self.pending.append(None)
                    return loss, metrics
            elif view is not None:
                prediction = view.validation
            prediction = np.asarray(prediction, dtype=float)
            shape = (len(y_val),) if self.classes is None else (len(y_val), len(self.classes))
            if prediction.shape != shape or not np.isfinite(prediction).all():
                prediction = None
        else:
            prediction = None
        self.pending.append(prediction)
        return loss, metrics

    def add_trial(self, learner, config, loss):
        """Keep effective parameters after SearchState.update has recorded early stopping."""
        pending, self.pending = self.pending, []
        if not np.isfinite(loss) or len(pending) != self.n_folds or any(p is None for p in pending):
            return
        if len(self.candidates) == self.max_candidates and loss >= self.candidates[-1].loss:
            return
        self.candidates.append(_Candidate(learner, config, loss, np.concatenate(pending)))
        self.candidates.sort(key=lambda candidate: candidate.loss)
        del self.candidates[self.max_candidates :]

    def _score(self, predictions):
        # Match FLAML's mean of the per-fold losses, also for nonlinear metrics like RMSE.
        start = 0
        total = 0.0
        for y, weight in self.folds:
            end = start + len(y)
            values = _metric_input(predictions[start:end], self.metric, self.classes)
            total += metric_loss_score(self.metric, values, y, self.classes, weight)
            start = end
        loss = total / self.n_folds
        return -loss if is_min_metric(self.metric) else 1 - loss

    def fit(self, state):
        """Refit each distinct selected configuration once and combine the weights of repeated trials."""
        weights, score = _select(
            [candidate.predictions for candidate in self.candidates],
            self._score,
            self.iterations,
            metric=self.metric,
            folds=self.folds,
            classes=self.classes,
        )
        members = [(self.candidates[i].learner, self.candidates[i].config) for i in weights]
        self.candidates.clear()
        self.folds.clear()
        state.time_budget = -1
        estimators = []
        merged_weights = {}
        for i, ((learner, config), weight) in enumerate(zip(members, weights.values())):
            first = members.index((learner, config))
            if first != i:
                merged_weights[first] += weight
                continue
            estimator, _ = state._train_with_config(learner, config, state.data_size_full, is_retrain=True)
            estimators.append((f"{learner}_{i}", estimator))
            merged_weights[i] = weight

        # VotingClassifier.fit would clone and train every member a second time.
        vote_weights = list(merged_weights.values())
        if self.classes is not None:
            vote = _Classifier(estimators, voting="soft", weights=vote_weights)
            vote.le_ = LabelEncoder().fit(self.classes)
            vote.classes_ = vote.le_.classes_
        else:
            vote = _Regressor(estimators, weights=vote_weights)
        vote.estimators_ = [estimator for _, estimator in estimators]
        vote.named_estimators_ = Bunch(**dict(estimators))
        vote.validation_loss_ = -score if is_min_metric(self.metric) else 1 - score
        logger.info(f"Caruana ensemble validation loss: {vote.validation_loss_}, weights: {vote.weights}")
        return vote
