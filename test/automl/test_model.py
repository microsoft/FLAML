from contextlib import contextmanager
from datetime import datetime
from test.conftest import CatBoostClassifier

import numpy as np
import pytest
from pandas import DataFrame
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier

from flaml.automl.contrib.histgb import HistGradientBoostingEstimator
from flaml.automl.model import (
    BaseEstimator,
    CatBoostEstimator,
    KNeighborsEstimator,
    LGBMEstimator,
    LRL1Classifier,
    LRL2Classifier,
    RandomForestEstimator,
    XGBoostEstimator,
)
from flaml.automl.time_series import ARIMA, LGBM_TS, Prophet, TimeSeriesDataset


def test_lrl1():
    BaseEstimator.search_space(1, "")
    assert LRL1Classifier.limit_resource is True
    X, y = make_classification(100, 10, random_state=0)
    lr = LRL1Classifier()
    lr.predict(X)
    lr.fit(X, y, budget=1e-5)


def test_lrl1_resource_limit_called(monkeypatch):
    import flaml.automl.model as model_mod

    if model_mod.resource is None:
        pytest.skip("resource module is not available on this platform")

    called = []
    orig = model_mod.limit_resource

    def mock_limit_resource(*args, **kwargs):
        called.append((args, kwargs))
        return orig(*args, **kwargs)

    monkeypatch.setattr(model_mod, "limit_resource", mock_limit_resource)
    X, y = make_classification(50, 5, random_state=0)
    lr = LRL1Classifier()
    lr.fit(X, y, budget=1.0)
    assert len(called) > 0, "limit_resource was not invoked for LRL1Classifier"


def test_lrl2():
    BaseEstimator.search_space(1, "")
    X, y = make_classification(n_samples=200, n_features=8, class_sep=2.0, random_state=7)
    lr = LRL2Classifier(max_iter=100, n_jobs=1)
    lr.predict(X)
    lr.fit(X, y)
    assert np.mean(lr.predict(X) == y) > 0.8


@pytest.mark.parametrize(
    "version, new_api",
    [("1.7.2", False), ("1.8.0", True), ("1.10.0", True), ("1.10.0rc1", True), ("2.0.dev0", True)],
)
def test_logistic_regression_params_follow_sklearn_release(monkeypatch, version, new_api):
    import flaml.automl.model as model_module

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", model_module._release(version))
    l1 = LRL1Classifier(n_jobs=1).params
    l2 = LRL2Classifier(n_jobs=1).params
    if new_api:
        assert "n_jobs" not in l1 and "n_jobs" not in l2
        assert "penalty" not in l1 and "penalty" not in l2
        assert l1["l1_ratio"] == 1.0
    else:
        assert (l1["penalty"], l2["penalty"]) == ("l1", "l2")
    for classifier, ratio in ((LRL1Classifier, 1.0), (LRL2Classifier, 0.0)):
        assert classifier(l1_ratio=None).params["l1_ratio"] == (ratio if new_api else None)


@pytest.mark.parametrize(
    "classifier, penalty, options, ratio",
    [
        (LRL1Classifier, "l1", {}, 1.0),
        (LRL2Classifier, "l2", {}, 0.0),
        (LRL1Classifier, "l2", {}, 0.0),
        (LRL2Classifier, "elasticnet", {"solver": "saga", "l1_ratio": 0.3}, 0.3),
        (LRL2Classifier, None, {"C": 2.0}, 0.0),
    ],
)
def test_explicit_logistic_regression_penalty(classifier, penalty, options, ratio):
    import flaml.automl.model as model_module

    lr = classifier(penalty=penalty, **options)
    if model_module._SKLEARN_RELEASE < (1, 8):
        assert lr.params["penalty"] == penalty
        return
    assert "penalty" not in lr.params
    assert lr.params["l1_ratio"] == ratio
    if penalty is None:
        if model_module._SKLEARN_RELEASE >= (1, 10):
            assert lr.params["alpha"] == 0 and "C" not in lr.params
        else:
            assert lr.params["C"] == np.inf
    X, y = make_classification(n_samples=80, n_features=5, random_state=7)
    lr.fit(X, y)
    assert isinstance(lr.estimator, lr.estimator_class)


@pytest.mark.parametrize("penalty", ["elasticnet", "invalid"])
def test_invalid_logistic_regression_penalty(monkeypatch, penalty):
    import flaml.automl.model as model_module

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", (1, 10))
    with pytest.raises(ValueError, match="penalty"):
        LRL1Classifier(penalty=penalty)


@pytest.mark.parametrize("error_type", [MemoryError, TimeoutError])
def test_lrl2_resource_failure_uses_fitted_fallback(monkeypatch, error_type):
    import flaml.automl.model as model_module

    limits = []

    @contextmanager
    def limit_resource(memory_limit, time_limit):
        limits.append((memory_limit, time_limit))
        yield

    def fail_fit(X_train, y_train, **kwargs):
        raise error_type("forced resource limit")

    monkeypatch.setattr(model_module, "resource", object())
    monkeypatch.setattr(model_module, "psutil", None)
    monkeypatch.setattr(model_module, "limit_resource", limit_resource)
    lr = LRL2Classifier()
    monkeypatch.setattr(lr, "_fit", fail_fit)
    X = np.arange(20).reshape(10, 2)
    y = np.array([0] * 8 + [1] * 2)
    lr.fit(X, y, budget=1e-5)
    assert limits == [(-1, 1e-5)]
    assert isinstance(lr.estimator, DummyClassifier)
    np.testing.assert_array_equal(lr.predict(X), np.zeros(len(y)))


def test_prep():
    from xgboost import Booster

    X = np.array(
        list(
            zip(
                [
                    3.0,
                    16.0,
                    10.0,
                    12.0,
                    3.0,
                    14.0,
                    11.0,
                    12.0,
                    5.0,
                    14.0,
                    20.0,
                    16.0,
                    15.0,
                    11.0,
                ],
                [
                    "a",
                    "b",
                    "a",
                    "c",
                    "c",
                    "b",
                    "b",
                    "b",
                    "b",
                    "a",
                    "b",
                    1.0,
                    1.0,
                    "a",
                ],
            )
        ),
        dtype=object,
    )
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    lr = LRL2Classifier()
    lr.fit(X, y)
    assert isinstance(lr.estimator, lr.estimator_class)
    assert len(lr.predict(X)) == len(y)
    print(lr.feature_names_in_)
    print(lr.feature_importances_)
    lgbm = LGBMEstimator(n_estimators=4)
    lgbm.fit(X, y)
    assert isinstance(lgbm.estimator, lgbm.estimator_class)
    print(lgbm.feature_names_in_)
    print(lgbm.feature_importances_)
    if CatBoostClassifier is not None:
        cat = CatBoostEstimator(n_estimators=4)
        cat.fit(X, y)
        assert isinstance(cat.estimator, cat.estimator_class)
        print(cat.feature_names_in_)
        print(cat.feature_importances_)
    knn = KNeighborsEstimator(task="regression")
    knn.fit(X, y)
    assert isinstance(knn.estimator, knn.estimator_class)
    print(knn.feature_names_in_)
    print(knn.feature_importances_)
    xgb = XGBoostEstimator(n_estimators=4, max_leaves=4)
    xgb.fit(X, y)
    assert isinstance(xgb.estimator, Booster)
    assert len(xgb.predict(X)) == len(y)
    print(xgb.feature_names_in_)
    print(xgb.feature_importances_)
    rf = RandomForestEstimator(task="regression", n_estimators=4, criterion="gini")
    rf.fit(X, y)
    assert isinstance(rf.estimator, rf.estimator_class)
    print(rf.feature_names_in_)
    print(rf.feature_importances_)
    hgb = HistGradientBoostingEstimator(task="regression", n_estimators=4, max_leaves=4)
    hgb.fit(X, y)
    assert isinstance(hgb.estimator, hgb.estimator_class)
    assert len(hgb.predict(X)) == len(y)
    print(hgb.feature_names_in_)
    print(hgb.feature_importances_)

    prophet = Prophet()
    try:
        prophet.predict(4)
    except ValueError:
        # predict() with steps is only supported for arima/sarimax.
        pass
    prophet.predict(X)

    # What's the point of callin ARIMA without parameters, or calling predict before fit?
    arima = ARIMA(p=1, q=1, d=0)
    arima.predict(X)
    arima._model = False
    try:
        arima.predict(X)
    except ValueError:
        # X_test needs to be either a pandas Dataframe with dates as the first column or an int number of periods for predict().
        pass
    lgbm = LGBM_TS(lags=1)
    X = DataFrame(
        {
            "A": [
                datetime(1900, 3, 1),
                datetime(1900, 3, 2),
                datetime(1900, 3, 3),
                datetime(1900, 3, 4),
                datetime(1900, 3, 4),
                datetime(1900, 3, 4),
                datetime(1900, 3, 5),
                datetime(1900, 3, 6),
            ],
        }
    )
    y = np.array([0, 1, 0, 1, 1, 1, 0, 0])
    lgbm.predict(X[:2])
    df = X.copy()
    df["y"] = y
    tsds = TimeSeriesDataset(df, time_col="A", target_names="y")
    lgbm.fit(tsds, period=2)
    assert len(lgbm.estimator.models) == 2
    assert all(isinstance(model.estimator, model.estimator_class) for model in lgbm.estimator.models)
    assert np.isfinite(lgbm.predict(X[:2])).all()
    print(lgbm.feature_names_in_)
    print(lgbm.feature_importances_)


if __name__ == "__main__":
    test_lrl2()
    test_prep()
