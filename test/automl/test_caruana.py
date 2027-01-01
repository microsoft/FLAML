"""Tests for weighted voting over FLAML validation predictions."""

import pickle
from unittest.mock import Mock, call

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_iris, make_classification
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

from flaml import AutoML
from flaml.automl.ensemble import CaruanaSelection, _select
from flaml.automl.model import RandomForestEstimator
from flaml.automl.state import AutoMLState
from flaml.automl.task.factory import task_factory


def test_replacement_and_earliest_best_prefix():
    # The first perfect prediction occurs at 1, -2, 1. Later multiples of three tie.
    predictions = [np.array([value], dtype=float) for value in (1, -2, -2)]
    weights, score = _select(predictions, lambda p: -abs(p[0]), 8)
    assert score == 0
    assert weights == {0: 2 / 3, 1: 1 / 3}
    np.testing.assert_array_equal(predictions[0], [1])


def test_initial_group_respects_margin_and_limit():
    predictions = [np.array([value]) for value in (1, 0.96, 0.96, 0.96, 0.96, 0.96, 0.94)]
    weights, _ = _select(predictions, lambda p: p[0], 15)
    assert list(weights) == list(range(5))
    assert _select(predictions, lambda p: p[0], 1) == ({0: 1.0}, 1.0)


@pytest.mark.parametrize("task, metric", [("classification", "log_loss"), ("regression", "rmse")])
def test_fitted_vote_combines_weights_for_duplicate_configurations(monkeypatch, task, metric):
    state = AutoMLState()
    state.task = task_factory(task, None, None)
    state.log_training_metric = False
    state.metric = metric
    state.kf = None
    X = np.arange(6).reshape(3, 2)
    state.data_size_full = len(X)
    classification = task == "classification"
    state.y_train_all = np.array(["a", "b", "c"]) if classification else np.arange(len(X))
    library = CaruanaSelection(state, iterations=10, max_candidates=4)

    first = {"n_estimators": 4, "max_depth": 2}
    second = {"n_estimators": 6, "max_depth": 2}
    duplicate = {"max_depth": 2, "n_estimators": 4}
    members = [("rf", first), ("rf", second), ("rf", duplicate), ("extra_tree", first)]
    original_weights = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}
    if classification:
        probabilities = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.3, 0.6]])
        predictions = [np.roll(probabilities, i, axis=1) for i in range(3)]
    else:
        predictions = [np.array([0.0, 3.1, 1.4]), np.array([-1.0, 2.2, 0.7]), np.array([4.3, 1.6, -0.5])]
    member_indices = [0, 1, 0, 2]
    for (learner, config), index in zip(members, member_indices):
        library.pending = [predictions[index]]
        library.add_trial(learner, config, loss=0.25)

    monkeypatch.setattr("flaml.automl.ensemble._select", lambda *args, **kwargs: (original_weights, -0.25))
    models = [
        Mock(
            classes_=library.classes, predict_proba=Mock(return_value=prediction), predict=Mock(return_value=prediction)
        )
        for prediction in predictions
    ]
    retrain = Mock(side_effect=[(model, 0) for model in models])
    monkeypatch.setattr(state, "_train_with_config", retrain)

    vote = library.fit(state)

    assert retrain.call_args_list == [
        call("rf", first, len(X), is_retrain=True),
        call("rf", second, len(X), is_retrain=True),
        call("extra_tree", first, len(X), is_retrain=True),
    ]
    assert list(vote.named_estimators_) == ["rf_0", "rf_1", "extra_tree_3"]
    assert vote.estimators_ == models
    assert vote.weights == pytest.approx([0.4, 0.2, 0.4])
    assert vote.validation_loss_ == pytest.approx(0.25)

    expected = np.average([predictions[i] for i in member_indices], axis=0, weights=list(original_weights.values()))
    if classification:
        np.testing.assert_allclose(vote.predict_proba(X), expected, rtol=1e-14, atol=1e-14)
        for model in models:
            model.predict_proba.assert_called_once_with(X)
            model.predict_proba.reset_mock()
        np.testing.assert_array_equal(vote.predict(X), vote.classes_[expected.argmax(axis=1)])
        for model in models:
            model.predict_proba.assert_called_once_with(X)
    else:
        np.testing.assert_allclose(vote.predict(X), expected, rtol=1e-14, atol=1e-14)
        for model in models:
            model.predict.assert_called_once_with(X)


def test_mean_of_weighted_fold_losses_and_invalid_trials():
    state = AutoMLState()
    state.task = task_factory("regression", None, None)
    state.log_training_metric = False
    state.metric = "rmse"
    state.kf = None
    library = CaruanaSelection(state, iterations=4, max_candidates=1)
    library.n_folds = 2
    library.folds = [(np.array([0, 0]), np.array([3, 1])), (np.array([0, 0]), None)]
    library.pending = [np.zeros(2), None]
    library.add_trial("rf", {}, np.inf)
    assert library.candidates == []
    library.pending = [np.array([0, 2]), np.array([3, 3])]
    library.add_trial("rf", {}, 2)
    # Fold RMSEs are 1 and 3. Pooling all rows would give a different result.
    assert library._score(library.candidates[0].predictions) == pytest.approx(-2)


def test_failed_trial_does_not_contribute_stale_folds(monkeypatch):
    from flaml import tune

    original = tune.run
    calls = 0

    def fail_first(*args, **kwargs):
        nonlocal calls
        analysis = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            analysis.trials[-1].status = "ERROR"
        return analysis

    monkeypatch.setattr(tune, "run", fail_first)
    X, y = load_diabetes(return_X_y=True)
    model = AutoML()
    model.fit(
        X,
        y,
        task="regression",
        eval_method="cv",
        n_splits=3,
        estimator_list=["rf", "extra_tree"],
        max_iter=5,
        n_jobs=1,
        verbose=0,
        ensemble="caruana",
    )
    assert model.modelcount == 4
    assert np.isfinite(model.model.validation_loss_)


def test_label_only_learner_falls_back_to_search_winner(monkeypatch):
    def unavailable(self, X):
        raise NotImplementedError

    monkeypatch.setattr(RandomForestEstimator, "predict_proba", unavailable)
    X, y = load_iris(return_X_y=True)
    model = AutoML()
    model.fit(
        X,
        y,
        task="classification",
        metric="accuracy",
        max_iter=3,
        ensemble="caruana",
        estimator_list=["rf"],
        eval_method="holdout",
        n_jobs=1,
        verbose=0,
    )
    assert isinstance(model.model, RandomForestEstimator)
    assert model.predict(X).shape == y.shape


@pytest.mark.parametrize("split_type", ["uniform", "stratified"])
def test_internal_caruana_holdout_rejects_singleton_class(split_type):
    features = np.arange(82).reshape(41, 2)
    labels = np.r_[np.tile([0, 1], 20), 2]
    with pytest.raises(ValueError, match="Caruana voting requires at least two rows per class"):
        AutoML().fit(
            features,
            labels,
            task="classification",
            metric="log_loss",
            ensemble="caruana",
            split_type=split_type,
            eval_method="holdout",
            estimator_list=["rf"],
            max_iter=3,
            n_jobs=1,
            verbose=0,
        )


@pytest.mark.parametrize(
    "metric, class_counts",
    [("auto", [199, 1]), ("auto", [197, 3]), ("ap", [197, 3]), ("roc_auc_ovr", [98, 99, 3])],
)
def test_caruana_stratified_cv_rejects_insufficient_class_support(metric, class_counts):
    features = np.arange(400).reshape(200, 2)
    labels = np.repeat(np.arange(len(class_counts)), class_counts)
    with pytest.raises(ValueError, match="requires at least 5 rows per class for 5-fold stratified cross-validation"):
        AutoML().fit(
            features,
            labels,
            task="classification",
            metric=metric,
            ensemble="caruana",
            eval_method="cv",
            n_splits=5,
            estimator_list=["rf"],
            max_iter=2,
            n_jobs=1,
            verbose=0,
        )


@pytest.mark.parametrize("metric, rare_count", [("auto", 5), ("log_loss", 1)])
def test_caruana_stratified_cv_accepts_supported_class_counts(metric, rare_count):
    features = np.arange(400).reshape(200, 2)
    labels = np.repeat([0, 1], [200 - rare_count, rare_count])
    automl = AutoML()
    automl.fit(
        features,
        labels,
        task="classification",
        metric=metric,
        ensemble="caruana",
        eval_method="cv",
        n_splits=5,
        estimator_list=["rf"],
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert np.isfinite(automl.model.validation_loss_)


@pytest.mark.parametrize("ensemble", [False, "caruana"])
def test_singleton_class_with_existing_single_model_or_explicit_validation(ensemble):
    features = np.arange(82).reshape(41, 2)
    labels = np.r_[np.tile([0, 1], 20), 2]
    validation = {}
    if ensemble == "caruana":
        validation = {"X_val": np.arange(100, 136).reshape(18, 2), "y_val": np.tile([0, 1, 2], 6)}
    automl = AutoML()
    automl.fit(
        features,
        labels,
        task="classification",
        metric="log_loss",
        ensemble=ensemble,
        split_type="uniform",
        eval_method="holdout",
        estimator_list=["rf"],
        max_iter=3,
        n_jobs=1,
        verbose=0,
        auto_augment=False,
        **validation,
    )
    assert automl.modelcount == 3
    if ensemble == "caruana":
        assert np.isfinite(automl.model.validation_loss_)
    else:
        assert isinstance(automl.model, RandomForestEstimator)


def test_reversed_probability_columns(monkeypatch):
    original = RandomForestEstimator.predict_proba
    monkeypatch.setattr(RandomForestEstimator, "classes_", property(lambda self: self.model.classes_[::-1]))
    monkeypatch.setattr(RandomForestEstimator, "predict_proba", lambda self, X: original(self, X)[:, ::-1])
    X, y = load_iris(return_X_y=True)
    y = np.array(["c", "a", "b"])[y]
    model = AutoML()
    model.fit(
        X,
        y,
        task="classification",
        metric="log_loss",
        max_iter=4,
        ensemble="caruana",
        estimator_list=["rf"],
        n_jobs=1,
        skip_transform=True,
        verbose=0,
    )
    expected = np.average([original(m, X) for m in model.model.estimators_], axis=0, weights=model.model.weights)
    np.testing.assert_allclose(model.predict_proba(X), expected)
    np.testing.assert_array_equal(model.predict(X), np.unique(y)[expected.argmax(axis=1)])


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("metric", ["roc_auc", "log_loss", "accuracy"])
def test_classifier_vote_and_export(eval_method, metric):
    if metric == "roc_auc":
        X, y = make_classification(n_samples=180, n_features=6, random_state=17)
    else:
        X, y = load_iris(return_X_y=True, as_frame=True)
    y = np.array(["zebra", "ant", "fox"])[y]
    automl = AutoML(ensemble="caruana")
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=["rf", "extra_tree"],
        max_iter=7,
        n_jobs=1,
        eval_method=eval_method,
        n_splits=3,
        seed=42,
        verbose=0,
        sample_weight=np.linspace(1, 2, len(y)),
        log_training_metric=True,
    )
    vote = automl.model
    assert sum(vote.weights) == pytest.approx(1)
    assert len(vote.estimators_) == len(vote.weights)
    assert automl._state.metric == metric
    assert automl.modelcount == 7
    expected = np.average(
        [model.predict_proba(automl.preprocess(X)) for model in vote.estimators_], axis=0, weights=vote.weights
    )
    np.testing.assert_allclose(automl.predict_proba(X), expected)
    np.testing.assert_allclose(expected.sum(axis=1), 1)
    np.testing.assert_array_equal(automl.predict(X), np.unique(y)[expected.argmax(axis=1)])
    assert automl.score(X, y) == pytest.approx(accuracy_score(y, automl.predict(X)))
    if metric == "log_loss":
        assert automl.score(X, y, metric=metric) == pytest.approx(log_loss(y, expected))
    if metric == "roc_auc":
        assert automl.score(X, y, metric=metric) == pytest.approx(roc_auc_score(y, expected[:, 1]))
    restored = pickle.loads(pickle.dumps(automl))
    np.testing.assert_allclose(restored.predict_proba(X), expected)
    assert not hasattr(restored.model, "candidates")


@pytest.mark.parametrize("metric", ["rmse", "r2"])
def test_regression_reuses_validation_rows_and_refits_selected_trials(monkeypatch, metric):
    X, y = load_diabetes(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=42)
    fits = []
    original = AutoMLState._train_with_config

    def record(state, name, config, sample_size, is_retrain):
        assert is_retrain and sample_size == len(X_train)
        fits.append((name, config))
        return original(state, name, config, sample_size, is_retrain)

    monkeypatch.setattr(AutoMLState, "_train_with_config", record)
    options = {"method": "caruana", "iterations": 6, "max_candidates": 3}
    automl = AutoML()
    automl.fit(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        ensemble=options,
        task="regression",
        metric=metric,
        estimator_list=["extra_tree"],
        n_jobs=1,
        eval_method="holdout",
        max_iter=10,
        verbose=0,
        seed=42,
    )
    vote = automl.model
    assert 1 <= len(fits) <= len(vote.estimators_) <= 3
    assert all(learner == "extra_tree" for learner, _ in fits)
    assert options == {"method": "caruana", "iterations": 6, "max_candidates": 3}
    predictions = [model.predict(automl.preprocess(X_val)) for model in vote.estimators_]
    expected = np.average(predictions, weights=vote.weights, axis=0)
    np.testing.assert_allclose(automl.predict(X_val), expected)
    assert automl.score(X_val, y_val, metric="mse") == pytest.approx(mean_squared_error(y_val, expected))
    assert np.isfinite(vote.validation_loss_)


def test_same_search_with_one_candidate_and_repeated_fit():
    X, y = load_diabetes(return_X_y=True)
    settings = dict(
        task="regression",
        estimator_list=["rf", "extra_tree"],
        learner_selector="roundrobin",
        eval_method="holdout",
        max_iter=8,
        seed=42,
        n_jobs=1,
        verbose=0,
    )
    automl = AutoML()
    automl.fit(X, y, **settings, ensemble={"method": "caruana", "max_candidates": 1})
    assert automl.model.weights == [1.0]
    assert automl.model.validation_loss_ == pytest.approx(automl.best_loss)
    result = automl.predict(X)
    automl.fit(X, y, **settings)
    np.testing.assert_allclose(automl.predict(X), result)
    assert not hasattr(automl.model, "weights")
    automl.fit(X, y, **settings, ensemble={"passthrough": False, "n_jobs": 1})
    assert automl.model.passthrough is False


@pytest.mark.parametrize(
    "options, message",
    [
        ({"ensemble": "unknown"}, "ensemble"),
        ({"ensemble": {"method": "caruana", "passthrough": True}}, "passthrough"),
        ({"ensemble": {"method": "caruana", "max_candidates": 0}}, "max_candidates"),
        ({"ensemble": {"method": "caruana", "iterations": True}}, "iterations"),
        ({"max_iter": 1}, "max_iter"),
        ({"retrain_full": False}, "retrain_full"),
        ({"n_concurrent_trials": 2}, "sequential"),
        ({"metric": lambda *args: 0}, "built-in metric"),
        ({"cv_score_agg_func": np.mean}, "aggregation"),
        ({"pred_time_limit": 0.1}, "pred_time_limit"),
        ({"fit_kwargs_by_estimator": {"rf": {"sample_weight": np.ones(150)}}}, "sample_weight"),
    ],
)
def test_incompatible_settings(options, message):
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match=message):
        AutoML(ensemble="caruana", max_iter=5, estimator_list=["rf"], verbose=0).fit(X, y, **options)


def test_rejected_caruana_metric_preserves_training_log(tmp_path):
    X, y = load_iris(return_X_y=True)
    log_path = tmp_path / "training.log"
    automl = AutoML(ensemble="caruana", max_iter=2, estimator_list=["rf"], n_jobs=1, verbose=0)
    automl.fit(X, y, metric="accuracy", log_file_name=str(log_path))
    original_log = log_path.read_bytes()
    assert original_log

    with pytest.raises(ValueError, match="Caruana voting requires a built-in metric"):
        automl.fit(X, y, metric="mae", log_file_name=str(log_path))

    assert log_path.read_bytes() == original_log


@pytest.mark.parametrize("metric,n_classes", [("log_loss", 4), ("roc_auc", 2), ("rmse", 0)])
@pytest.mark.parametrize("n_trials", [18, 68])
def test_accelerated_selection_matches_native_scoring(metric, n_classes, n_trials):
    from flaml.automl.ml import is_min_metric, metric_loss_score

    rng = np.random.default_rng(42)
    classes = np.arange(n_classes) if n_classes else None
    size = 194
    if n_classes:
        y = rng.integers(n_classes, size=size)
        library = rng.integers(0, 5, size=(n_trials, size, n_classes)).astype(float)
        library[:, :, 0] += 1
        library /= library.sum(axis=2, keepdims=True)
    else:
        y = rng.normal(size=size)
        library = y + rng.normal(size=(n_trials, size))
    # Keep duplicate candidates in the initial group, even though their later
    # additions can be scored together. Use uneven validation folds.
    library[:2] = library[2]
    folds = [(y[:69], None), (y[69:], None)]

    def score(p):
        values = p[:, 1] if metric == "roc_auc" else p
        a = metric_loss_score(metric, values[:69], y[:69], classes, None)
        b = metric_loss_score(metric, values[69:], y[69:], classes, None)
        loss = (a + b) / 2
        return -loss if is_min_metric(metric) else 1 - loss

    predictions = list(library)
    actual = _select(predictions, score, 15, metric=metric, folds=folds, classes=classes)
    expected = _select(predictions, score, 15)
    assert actual == expected
    assert list(actual[0]) == list(expected[0])


def test_rmse_acceleration_checks_fewer_candidates():
    predictions = [np.full(200, value, dtype=float) for value in range(1, 21)]
    target = np.zeros(200)
    calls = 0

    def score(p):
        nonlocal calls
        calls += 1
        return -np.sqrt(((p - target) ** 2).mean())

    expected = _select(predictions, score, 15)
    reference_calls, calls = calls, 0
    assert _select(predictions, score, 15, metric="rmse", folds=[(target, None)]) == expected
    assert calls < reference_calls // 2


@pytest.mark.parametrize(
    "labels, options, message",
    [
        (np.repeat([0, 1], [199, 1]), {"split_type": "uniform"}, "fold"),
        (np.repeat([0, 1], [180, 20]), {"split_type": "time"}, "fold"),
        (
            np.repeat([0, 1], [180, 20]),
            {"split_type": "group", "groups": np.repeat(np.arange(10), 20)},
            "fold",
        ),
        (
            np.r_[np.tile([0, 2], 90), np.tile([0, 1], 10)],
            {"split_type": "time", "eval_method": "holdout", "metric": "roc_auc_ovr"},
            "holdout",
        ),
        (np.tile([0, 1], 100), {"y_val": np.zeros(20, dtype=int)}, "validation"),
        (np.tile([0, 1], 100), {"y_val": np.ones(20, dtype=int), "metric": "ap"}, "validation"),
        (np.tile([0, 1], 100), {"sample_weight": np.tile([1.0, 0.0], 100)}, "positive weight"),
        (
            np.tile([0, 1], 100),
            {"y_val": np.tile([0, 1], 10), "sample_weight_val": np.tile([0.0, 1.0], 10)},
            "positive weight",
        ),
        (np.tile([0, 1, 2], 60), {"sample_weight": np.ones(180), "metric": "roc_auc_ovo"}, "sample_weight"),
        (
            np.tile([0, 1, 2], 60),
            {"sample_weight": np.ones(180), "metric": "roc_auc_ovo_weighted"},
            "sample_weight",
        ),
        (np.zeros(200, dtype=int), {"metric": "log_loss"}, "two classes"),
        (
            np.repeat([0, 1], [199, 1]),
            {"estimator_list": ["lrl2"], "metric": "log_loss"},
            "lrl2",
        ),
        (np.arange(7.0), {"task": "regression", "metric": "r2"}, "two validation"),
        (np.arange(30.0), {"task": "regression", "y_val": np.array([3.0])}, "two validation"),
    ],
)
def test_caruana_invalid_partitions_preserve_log(tmp_path, labels, options, message):
    log = tmp_path / "training.log"
    log.write_text("previous search")
    settings = dict(task="classification", estimator_list=["rf"], eval_method="cv", n_splits=5)
    settings.update(options)
    if "y_val" in settings:
        settings.update(eval_method="holdout", X_val=np.arange(500, 500 + 2 * len(settings["y_val"])).reshape(-1, 2))
    with pytest.raises(ValueError, match=f"Caruana.*{message}"):
        AutoML(ensemble="caruana", max_iter=2, n_jobs=1, verbose=0).fit(
            np.arange(2 * len(labels)).reshape(-1, 2), labels, log_file_name=str(log), **settings
        )
    assert log.read_text() == "previous search"


@pytest.mark.parametrize("split", ["time", "group"])
def test_caruana_valid_weighted_auc_folds(split):
    X = np.arange(360).reshape(-1, 2)
    y = np.tile([0, 1, 2], 60)
    model = AutoML()
    model.fit(
        X,
        y,
        task="classification",
        metric="roc_auc_ovr_weighted",
        ensemble="caruana",
        estimator_list=["rf"],
        split_type=split,
        eval_method="cv",
        n_splits=3,
        groups=np.repeat(np.arange(6), 30) if split == "group" else None,
        sample_weight=np.linspace(1, 2, len(y)),
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert np.isfinite(model.model.validation_loss_)


@pytest.mark.parametrize("metric", ["roc_auc", "roc_auc_weighted", "ap", "log_loss"])
def test_caruana_probability_ranking_before_candidate_limit(metric):
    class Fixed(RandomForestEstimator):
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    class Reversed(RandomForestEstimator):
        @property
        def classes_(self):
            return self.model.classes_[::-1]

        def predict_proba(self, X):
            # One confident mistake in 30 rows costs more than a constant
            # prediction with float64 clipping, but less with float32 clipping.
            positive = np.arange(len(X)) % 2
            if metric == "log_loss":
                positive[0] = 1
            return np.column_stack((positive, 1 - positive)).astype(np.float32)

    model = AutoML()
    model.add_learner("reversed_rf", Reversed)
    model.add_learner("flat", Fixed)
    X = np.arange(240).reshape(-1, 2)
    y = np.tile([0, 1], 60)
    model.fit(
        X[:-30],
        y[:-30],
        X_val=X[-30:],
        y_val=y[-30:],
        task="classification",
        metric=metric,
        ensemble={"method": "caruana", "max_candidates": 1},
        estimator_list=["reversed_rf", "flat"],
        learner_selector="roundrobin",
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    expected = "flat" if metric == "log_loss" else "reversed_rf"
    assert model.best_estimator == expected
    assert list(model.model.named_estimators_) == [expected + "_0"]
    assert model.best_loss == pytest.approx(model.model.validation_loss_)
    assert model.score(X[-30:], y[-30:], metric=metric) == pytest.approx(np.log(2) if metric == "log_loss" else 1)


def test_caruana_float32_log_loss_matches_refitted_member(monkeypatch):
    def predict_proba(self, X):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(X), 1))

    monkeypatch.setattr(RandomForestEstimator, "predict_proba", predict_proba)
    X = np.arange(240).reshape(-1, 2)
    y = np.tile([0, 1], 60)
    model = AutoML()
    model.fit(
        X[:-30],
        y[:-30],
        X_val=X[-30:],
        y_val=y[-30:],
        task="classification",
        metric="log_loss",
        ensemble={"method": "caruana", "max_candidates": 1},
        estimator_list=["rf"],
        log_training_metric=True,
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    expected = log_loss(y[-30:], model.predict_proba(X[-30:]))
    assert model.best_loss == pytest.approx(expected)
    assert model.model.validation_loss_ == pytest.approx(expected)
