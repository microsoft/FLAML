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


class _Classifier(_Vote, VotingClassifier):
    def predict_proba(self, X):
        probabilities = [
            _align_class_probabilities(model.predict_proba(X), model, self.classes_) for model in self.estimators_
        ]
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
        # Use the same search metric, logging and prediction timing as a single-model search.
        loss, metrics, _, prediction = _eval_estimator(
            config,
            estimator,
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
                    prediction = estimator.predict_proba(X_val)
                except (AttributeError, NotImplementedError):
                    logger.warning("Skipping a Caruana candidate without predict_proba.")
                    self.pending.append(None)
                    return loss, metrics
            elif self.metric in _BINARY_METRICS:
                prediction = np.column_stack((1 - prediction, prediction))
            if self.classes is not None and self.metric != "log_loss":
                # The native evaluation path has already aligned log-loss probabilities.
                prediction = _align_class_probabilities(prediction, estimator, self.classes)
            prediction = np.asarray(prediction, dtype=float)
            shape = (len(y_val),) if self.classes is None else (len(y_val), len(self.classes))
            if prediction.shape != shape or not np.isfinite(prediction).all():
                prediction = None
            elif self.classes is not None:
                mass = prediction.sum(axis=1, keepdims=True)
                if (prediction < 0).any() or (mass <= 0).any():
                    prediction = None
                elif not np.allclose(mass, 1, atol=1e-8, rtol=0):
                    # Float32 probabilities can lose unit mass when promoted for accumulation.
                    prediction = prediction / mass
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
        """Refit each distinct selected configuration once, using the usual FLAML training path."""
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
        for i, (learner, config) in enumerate(members):
            first = members.index((learner, config))
            if first == i:
                estimator, _ = state._train_with_config(learner, config, state.data_size_full, is_retrain=True)
            else:
                estimator = estimators[first][1]
            estimators.append((f"{learner}_{i}", estimator))

        # VotingClassifier.fit would clone and train every member a second time.
        if self.classes is not None:
            vote = _Classifier(estimators, voting="soft", weights=list(weights.values()))
            vote.le_ = LabelEncoder().fit(self.classes)
            vote.classes_ = vote.le_.classes_
        else:
            vote = _Regressor(estimators, weights=list(weights.values()))
        vote.estimators_ = [estimator for _, estimator in estimators]
        vote.named_estimators_ = Bunch(**dict(estimators))
        vote.validation_loss_ = -score if is_min_metric(self.metric) else 1 - score
        logger.info(f"Caruana ensemble validation loss: {vote.validation_loss_}, weights: {vote.weights}")
        return vote
