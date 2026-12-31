import json
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from flaml import AutoML
from flaml.automl.training_log import training_log_reader, training_log_writer
from flaml.fabric.autofe import Featurization


@pytest.mark.parametrize("with_featurization", [False, True])
def test_logged_estimator_preserves_unfitted_featurization(tmp_path, with_featurization):
    config = {"n_estimators": 4, "max_features": 1.0}
    if with_featurization:
        config["fe.numerical"] = "scaler_standard"
    path = str(tmp_path / "training.log")
    with training_log_writer(path) as writer:
        writer.append(0, 0.1, 0.1, 0.1, 0.1, config, "rf", 40)

    estimator = AutoML().get_estimator_from_log(path, 0, "regression")
    if with_featurization:
        assert isinstance(estimator, Pipeline)
        featurization = estimator.named_steps["autofe"]
        assert isinstance(featurization, Featurization)
        assert featurization.params == {"fe.numerical": "scaler_standard"}
        assert not featurization.__sklearn_is_fitted__()
    else:
        assert isinstance(estimator, RandomForestRegressor)

    X = pd.DataFrame(np.random.RandomState(0).normal(size=(40, 3)) + 100, columns=["a", "b", "c"])
    y = X["a"] - X["b"]
    estimator.fit(X, y)
    assert len(estimator.predict(X)) == len(X)
    if with_featurization:
        assert featurization.__sklearn_is_fitted__()
        np.testing.assert_allclose(featurization.transform(X).mean(), 0, atol=1e-12)


@pytest.mark.parametrize("previous_fit", [False, True])
@pytest.mark.parametrize("record_id", [-1, 0])
def test_retrain_from_log_sets_best_properties(tmp_path, previous_fit, record_id):
    X = np.random.RandomState(0).normal(size=(80, 3))
    y = X[:, 0] - X[:, 1]
    settings = {"task": "regression", "n_jobs": 1, "verbose": 0, "mlflow_logging": False}
    path = str(tmp_path / "training.log")
    source = AutoML()
    source.fit(X, y, max_iter=4, estimator_list=["rf"], log_file_name=path, log_type="all", **settings)

    retrained = AutoML()
    if previous_fit:
        retrained.fit(X, y, max_iter=2, estimator_list=["lgbm", "extra_tree"], **settings)
    retrained.retrain_from_log(path, X_train=X, y_train=y, task="regression", n_jobs=1, record_id=record_id)

    if record_id == -1:
        assert retrained.best_loss == source.best_loss
        assert retrained.best_config == source.best_config
        assert retrained.best_config_per_estimator == source.best_config_per_estimator
    with training_log_reader(path) as reader:
        records = list(reader.records())
    record = records[0] if record_id == 0 else min(records, key=lambda r: r.validation_loss)
    assert retrained.best_estimator == "rf"
    assert retrained.best_config == record.config
    assert retrained.best_loss == record.validation_loss
    assert retrained.best_loss_per_estimator == {"rf": record.validation_loss}
    assert retrained.metrics_for_best_config == (record.validation_loss, record.logged_metric)
    assert retrained.best_iteration is None
    assert retrained.best_model_for_estimator("rf") is retrained.model
    assert retrained.search_space["learner"] == "rf"
    assert retrained.best_config_train_time >= 0
    assert retrained._selected is retrained._search_states["rf"]

    saved = tmp_path / "best.json"
    retrained.save_best_config(str(saved))
    assert json.loads(saved.read_text())["class"] == "rf"
    retrained.pickle(str(tmp_path / "automl.pkl"))
    assert AutoML.load_pickle(str(tmp_path / "automl.pkl")).best_config == record.config


@pytest.mark.parametrize("model_history", [True, False])
@pytest.mark.parametrize("retrain_full", [True, False])
def test_replay_updates_retained_model(tmp_path, model_history, retrain_full):
    X = np.random.RandomState(0).normal(size=(80, 3))
    y = X[:, 0] - X[:, 1]
    automl = AutoML(task="regression", estimator_list=["rf", "extra_tree"], max_iter=2, n_jobs=1, verbose=0)
    automl.fit(X, y, eval_method="holdout", model_history=model_history, retrain_full=retrain_full)
    previous = automl.model
    previous_predictions = previous.predict(X)
    path = str(tmp_path / "training.log")
    with training_log_writer(path) as writer:
        writer.append(0, 0.1, 0.1, 0.1, 0.1, {"n_estimators": 7}, "rf", 80)
        writer.append(1, 0.1, 0.1, 0.2, 0.1, {"n_estimators": 5}, "extra_tree", 80)

    automl.retrain_from_log(path, X, y, task="regression", record_id=0, n_jobs=1)
    np.testing.assert_array_equal(previous.predict(X), previous_predictions)
    replayed = automl.model
    replayed_predictions = replayed.predict(X)
    automl.retrain_from_log(path, X, y, task="regression", record_id=1, n_jobs=1)

    retained = automl.best_model_for_estimator("rf")
    assert automl.best_config_per_estimator["rf"]["n_estimators"] == 7
    assert retained.get_params()["n_estimators"] == 7
    if model_history:
        assert retained is replayed
    else:
        assert retained.model is None

    automl.retrain_from_log(path, X, y, task="regression", record_id=0, n_jobs=1)
    np.testing.assert_array_equal(replayed.predict(X), replayed_predictions)


class _SparkModel:
    def write(self):
        return Mock()


def test_pickle_after_replay_preserves_shared_spark_model(tmp_path):
    log = str(tmp_path / "training.log")
    path = str(tmp_path / "automl.pkl")
    y = np.arange(40.0)
    X = y.reshape(-1, 1)
    automl = AutoML(model_history=True, estimator_list=["rf"], max_iter=2, n_jobs=1, verbose=0)
    automl.fit(X, y, task="regression", log_file_name=log)
    automl.retrain_from_log(log, X, y, task="regression", n_jobs=1)

    # Replay retains the same estimator as both the current model and the history entry.
    spark_model = _SparkModel()
    automl.model.estimator_baseclass = "spark"
    automl.model._model = spark_model
    automl.pickle(path)
    assert automl.model._model is spark_model
    with patch.object(_SparkModel, "load", create=True) as load:
        loaded = AutoML.load_pickle(path)
    load.assert_called_once()
    assert loaded.model._model is load.return_value


def test_replay_then_fit_same_learner_for_another_task(tmp_path):
    path = str(tmp_path / "training.log")
    with training_log_writer(path) as writer:
        writer.append(0, 0.1, 0.1, 0.1, 0.1, {"n_estimators": 4}, "rf", 40)
    automl = AutoML()
    y = np.arange(40, dtype=float)
    automl.retrain_from_log(path, X_train=y.reshape(-1, 1), y_train=y, task="regression", n_jobs=1)
    frame = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=40), "y": y})
    automl.fit(
        dataframe=frame, label="y", task="ts_forecast", period=3, estimator_list=["rf"], max_iter=1, n_jobs=1, verbose=0
    )
    assert automl.best_estimator == "rf"


def test_replay_forecast_without_rebuilding_search_space(tmp_path):
    path = str(tmp_path / "training.log")
    config = {"n_estimators": 4, "lags": 1}
    with training_log_writer(path) as writer:
        writer.append(0, 0.1, 0.1, 0.1, 0.1, config, "rf", 6)
    frame = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=9), "y": np.arange(9, dtype=float)})
    automl = AutoML()
    automl.retrain_from_log(
        path, dataframe=frame.iloc[:6], label="y", task="ts_forecast", period=3, n_jobs=1, train_full=True
    )
    assert automl.best_config == config
    assert len(automl.predict(frame.iloc[6:][["ds"]])) == 3


def test_retrain_from_log_without_eligible_record_has_no_best(tmp_path):
    path = str(tmp_path / "training.log")
    with training_log_writer(path) as writer:
        writer.append(0, 0.1, 0.1, 5.0, 0.1, {"n_estimators": 4}, "rf", 40)
    automl = AutoML()
    automl.retrain_from_log(path, X_train=np.ones((40, 2)), y_train=np.ones(40), task="regression", time_budget=1)
    assert automl.best_estimator is None and automl.best_config is None and automl.best_iteration is None
    assert automl.best_loss == np.inf and automl.best_config_per_estimator == {}


def test_unsuccessful_retrain_from_log_keeps_search_states(tmp_path):
    X = np.random.RandomState(0).normal(size=(80, 3))
    y = X[:, 0] - X[:, 1]
    path = str(tmp_path / "training.log")
    automl = AutoML()
    automl.fit(X, y, task="regression", max_iter=3, estimator_list=["rf"], n_jobs=1, verbose=0, log_file_name=path)
    names = ["best_estimator", "best_config", "best_loss", "best_iteration", "best_config_per_estimator"]
    fitted = {name: getattr(automl, name) for name in names}
    search_space = automl.search_space

    with pytest.raises(Exception):
        automl.retrain_from_log(path, X_train=X, y_train=y[:5], task="regression", n_jobs=1)
    assert {name: getattr(automl, name) for name in names} == fitted
    assert automl.search_space.keys() == search_space.keys()

    automl.retrain_from_log(path, X_train=X, y_train=y, task="regression", n_jobs=1, time_budget=1e-9)
    assert automl.best_estimator is None and automl.best_config is None and automl.best_iteration is None
    assert automl.best_loss == np.inf and automl.best_config_train_time is None
    assert automl.search_space.keys() == search_space.keys()
    assert automl.best_config_per_estimator == fitted["best_config_per_estimator"]
