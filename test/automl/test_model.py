import inspect
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from test.conftest import CatBoostClassifier

import numpy as np
import pytest
import scipy.sparse
from pandas import DataFrame
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDRegressor
from sklearn.metrics import log_loss, mean_squared_error, r2_score
from sklearn.preprocessing import Normalizer
from sklearn.utils.estimator_checks import check_estimator

from flaml.automl.contrib.histgb import HistGradientBoostingEstimator
from flaml.automl.contrib.sefr import SEFRBoostEstimator, SEFRClassifier, SEFREstimator
from flaml.automl.model import (
    BaseEstimator,
    CatBoostEstimator,
    KNeighborsEstimator,
    LGBMEstimator,
    LRL1Classifier,
    LRL2Classifier,
    RandomForestEstimator,
    SGDEstimator,
    XGBoostEstimator,
)
from flaml.automl.time_series import ARIMA, LGBM_TS, Prophet, TimeSeriesDataset


def test_lrl2():
    BaseEstimator.search_space(1, "")
    X, y = make_classification(n_samples=200, n_features=8, class_sep=2.0, random_state=7)
    lr = LRL2Classifier(max_iter=100, n_jobs=1)
    lr.predict(X)
    lr.fit(X, y)
    assert np.mean(lr.predict(X) == y) > 0.8


class _FakeClock:
    """Stands in for the time module in flaml.automl.model."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now


def _slow_logistic_regression(clock, seconds_per_epoch, calls):
    """A LogisticRegression whose fit moves the fake clock on by max_iter epochs."""

    class SlowLogisticRegression(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            calls.append((self.max_iter, self.warm_start, sample_weight is not None))
            clock.now += seconds_per_epoch * self.max_iter
            return super().fit(X, y, sample_weight=sample_weight)

    return SlowLogisticRegression


@pytest.mark.parametrize("budget, epochs", [(2.0, 19), (0.35, 3), (0.05, 1), (-1.0, 1)])
def test_lrl1_keeps_to_budget(monkeypatch, budget, epochs):
    """saga ignores the SIGALRM until it returns, so lrl1 must stop itself (#1612)."""
    import flaml.automl.model as model_module

    clock, calls = _FakeClock(), []
    monkeypatch.setattr(model_module, "time", clock)
    X, y = make_classification(n_samples=200, n_features=8, random_state=0)
    weight = np.linspace(0.5, 2.0, len(y))
    lr = LRL1Classifier(task="classification")
    lr.estimator_class = _slow_logistic_regression(clock, 0.1, calls)
    train_time = lr.fit(X, y, budget=budget, sample_weight=weight)

    # One timed epoch, then as many more as fit in the budget, never over it
    # by more than that first epoch. Training costs 10 s without a budget here.
    assert calls[0] == (1, True, True)
    assert sum(max_iter for max_iter, _, _ in calls) == epochs
    assert all(warm_start and has_weight for _, warm_start, has_weight in calls)
    assert train_time == pytest.approx(0.1 * epochs)
    assert train_time <= max(budget, 0.1) + 1e-9
    # A real, fitted model comes out, with the parameters it was given.
    assert type(lr.model).__name__ == "SlowLogisticRegression"
    assert lr.model.max_iter == 100 and lr.model.warm_start is False
    assert lr.predict(X).shape == y.shape


def test_lrl1_budget_that_fits_trains_as_without_one(monkeypatch):
    """When the whole fit fits in the budget, the model doesn't depend on timing."""
    import flaml.automl.model as model_module

    clock, calls = _FakeClock(), []
    monkeypatch.setattr(model_module, "time", clock)
    X, y = make_classification(n_samples=200, n_features=8, n_classes=3, n_informative=4, random_state=0)
    budgeted = LRL1Classifier(task="classification")
    budgeted.estimator_class = _slow_logistic_regression(clock, 0.1, calls)
    budgeted.fit(X, y, budget=20.0)
    assert [max_iter for max_iter, _, _ in calls] == [1, 100]
    assert calls[1][1] is False  # trained from scratch

    plain = LRL1Classifier(task="classification")
    plain.fit(X, y)
    np.testing.assert_array_equal(budgeted.model.coef_, plain.model.coef_)
    np.testing.assert_array_equal(budgeted.model.intercept_, plain.model.intercept_)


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


@pytest.mark.parametrize("original", [-1, 5000])
@pytest.mark.parametrize("first_done", [0, 1])
def test_limit_resource_in_overlapping_threads(monkeypatch, original, first_done):
    import flaml.automl.model as model_module

    # the limit of the process, which Windows doesn't have
    limit = [(original, -1)]

    class Resource:
        RLIMIT_AS = 9
        getrlimit = staticmethod(lambda which: limit[0])
        setrlimit = staticmethod(lambda which, value: limit.__setitem__(0, value))

    monkeypatch.setattr(model_module, "resource", Resource)
    memory_limits = (2000, 1000)
    entered, done = ([threading.Event() for _ in memory_limits] for _ in range(2))

    def fit(i):
        with model_module.limit_resource(memory_limits[i], None):
            entered[i].set()
            assert done[i].wait(30)

    threads = [threading.Thread(target=fit, args=(i,), daemon=True) for i in range(2)]
    try:
        for thread, event in zip(threads, entered):
            thread.start()
            assert event.wait(30)
        # both are fitting: the lower limit counts
        assert limit[0] == (1000, -1)
        for i, expected in ((first_done, memory_limits[1 - first_done]), (1 - first_done, original)):
            done[i].set()
            threads[i].join(30)
            assert limit[0] == (expected, -1)
    finally:
        # they use the fake limit, so they must end before it is removed
        for event, thread in zip(done, threads):
            event.set()
            if thread.ident:
                thread.join(30)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_process_does_not_keep_the_memory_limit():
    resource = pytest.importorskip("resource")
    from flaml.automl.model import limit_resource

    def current():
        return resource.getrlimit(resource.RLIMIT_AS)

    original = current()
    with limit_resource(2**45, None):
        if current() == original:
            pytest.skip("the memory limit can't be set here")
        inherited = limit_resource(2**45, None)
        inherited.__enter__()
        pid = os.fork()
        if pid == 0:
            status = 1  # also if a step raises an exception
            try:
                assert current() == original
                with limit_resource(2**45, None):
                    limited = current()
                    assert limited != original
                    # leaving a context of the parent doesn't end the limit of a fit in the child
                    inherited.__exit__(None, None, None)
                    assert current() == limited
                assert current() == original
                status = 0
            finally:
                os._exit(status)
        inherited.__exit__(None, None, None)
        assert os.waitpid(pid, 0)[1] == 0
    assert current() == original


@pytest.mark.skipif(CatBoostClassifier is None, reason="catboost is not installed")
def test_catboost_fits_at_the_same_time_use_different_directories(monkeypatch):
    import flaml.automl.model as model_module

    # before Python 3.13, time.time() has steps of about 16 ms on Windows
    monkeypatch.setattr(model_module.time, "time", lambda: 1.0)
    X = np.arange(40.0).reshape(20, 2)
    y = np.arange(20) % 2
    train_dirs = set()
    for _ in range(2):
        estimator = CatBoostEstimator(task="binary", n_estimators=1, n_jobs=1)
        estimator.fit(X, y)
        train_dirs.add(estimator.estimator.get_params()["train_dir"])
    assert len(train_dirs) == 2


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


def test_sefr_matches_closed_form():
    """SEFR is a closed form; check the fitted model against it directly."""
    X, y = make_classification(200, 8, random_state=0)
    X = np.abs(X)
    clf = SEFRClassifier(scaling="none").fit(X, y)

    avg_pos = X[y == 1].mean(axis=0)
    avg_neg = X[y == 0].mean(axis=0)
    expected_coef = (avg_pos - avg_neg) / (avg_pos + avg_neg + 1e-7)
    scores = X @ expected_coef
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    expected_bias = (n_neg * scores[y == 1].mean() + n_pos * scores[y == 0].mean()) / (n_pos + n_neg)

    np.testing.assert_allclose(clf.coef_.ravel(), expected_coef)
    np.testing.assert_allclose(clf.intercept_[0], expected_bias)
    # a binary head is n_features + 1 floats
    assert clf.coef_.size + clf.intercept_.size == 9


def test_sefr_multiclass_matches_one_vs_rest():
    """The one-pass multiclass fit equals fitting each one-vs-rest head separately."""
    X, y = make_classification(300, 8, n_classes=4, n_informative=6, random_state=0)
    X = np.abs(X)
    w = np.random.RandomState(0).uniform(0.1, 3.0, len(y))
    clf = SEFRClassifier(scaling="none", threshold_shift=0.3).fit(X, y, sample_weight=w)
    for k in range(4):
        pos, neg = y == k, y != k
        avg_pos = np.average(X[pos], axis=0, weights=w[pos])
        avg_neg = np.average(X[neg], axis=0, weights=w[neg])
        coef = (avg_pos - avg_neg) / (avg_pos + avg_neg + 1e-7)
        scores = X @ coef
        w_pos, w_neg = w[pos].sum(), w[neg].sum()
        bias = (w_neg * np.average(scores[pos], weights=w[pos]) + w_pos * np.average(scores[neg], weights=w[neg])) / (
            w_pos + w_neg
        )
        std = np.sqrt(np.average((scores - np.average(scores, weights=w)) ** 2, weights=w))
        np.testing.assert_allclose(clf.coef_[k], coef)
        np.testing.assert_allclose(clf.intercept_[k], bias + 0.3 * std)


def test_sefr_sample_weight():
    X, y = make_classification(200, 8, random_state=0)
    for calibration in ("sigmoid", "platt"):
        base = SEFRClassifier(calibration=calibration).fit(X, y)
        uniform = SEFRClassifier(calibration=calibration).fit(X, y, sample_weight=np.full(len(y), 3.0))
        # a constant weight rescales both class means identically, so it is a no-op
        np.testing.assert_allclose(base.coef_, uniform.coef_)
        np.testing.assert_allclose(base.intercept_, uniform.intercept_)

        weights = np.random.RandomState(0).uniform(0.1, 5.0, len(y))
        weighted = SEFRClassifier(calibration=calibration).fit(X, y, sample_weight=weights)
        assert not np.allclose(base.coef_, weighted.coef_)
        # the weights reach the calibration too, not only the SEFR head
        assert base.calibration_scale_ != weighted.calibration_scale_

        # a zero weight is the same as dropping the sample, feature range included
        weights[:50] = 0
        zeroed = SEFRClassifier(calibration=calibration).fit(X, y, sample_weight=weights)
        dropped = SEFRClassifier(calibration=calibration).fit(X[50:], y[50:], sample_weight=weights[50:])
        np.testing.assert_allclose(zeroed.coef_, dropped.coef_)
        np.testing.assert_allclose(zeroed.calibration_scale_, dropped.calibration_scale_, rtol=1e-5)


def test_sefr_invalid_sample_weight():
    X, y = make_classification(200, 8, random_state=0)
    weights = np.ones(len(y))
    weights[y == 0] = 0
    with pytest.raises(ValueError, match="sum to zero"):
        SEFRClassifier(class_weight="balanced").fit(X, y, sample_weight=weights)
    with pytest.raises(ValueError, match="non-negative"):
        SEFRClassifier().fit(X, y, sample_weight=-np.ones(len(y)))
    with pytest.raises(ValueError, match="finite"):
        SEFRClassifier().fit(X, y, sample_weight=np.full(len(y), np.nan))


def test_sefr_invalid_params():
    X, y = make_classification(200, 8, random_state=0)
    for eps in (0, -1e-7, np.nan, np.inf, "1e-7", True):
        with pytest.raises(ValueError, match="eps must be"):
            SEFRClassifier(eps=eps).fit(X, y)
    for shift in (np.nan, np.inf, -np.inf, "0.5", None):
        with pytest.raises(ValueError, match="threshold_shift must be"):
            SEFRClassifier(threshold_shift=shift).fit(X, y)
    # numpy scalars, which FLAML's search passes, are accepted
    SEFRClassifier(eps=np.float64(1e-6), threshold_shift=np.float64(-0.3)).fit(X, y)


def test_sefr_multiclass_and_proba():
    X, y = make_classification(300, 8, n_classes=3, n_informative=5, random_state=0)
    for calibration in ("sigmoid", "platt"):
        clf = SEFRClassifier(calibration=calibration).fit(X, y)
        assert clf.coef_.shape == (3, 8)
        proba = clf.predict_proba(X)
        assert proba.shape == (300, 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_array_equal(clf.classes_[proba.argmax(axis=1)], clf.predict(X))
        np.testing.assert_array_equal(clf.decision_function(X).argmax(axis=1), proba.argmax(axis=1))


def test_sefr_multiclass_calibration():
    X, y = make_classification(600, 8, n_classes=4, n_informative=6, weights=[0.55, 0.25, 0.15], random_state=0)
    closed = SEFRClassifier().fit(X, y)
    fitted = SEFRClassifier(calibration="platt").fit(X, y)
    # the closed form uses the log class prior as the per-class bias
    prior = np.bincount(y) / len(y)
    np.testing.assert_allclose(closed.calibration_bias_, np.log(prior))
    # maximum likelihood starts from the closed form, so it can only improve on it
    assert log_loss(y, fitted.predict_proba(X)) < log_loss(y, closed.predict_proba(X))
    assert fitted.calibration_scale_ > 0

    # sample weights reach the fitted biases
    weights = np.where(y == 0, 5.0, 1.0)
    weighted = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=weights)
    assert weighted.calibration_bias_[0] - weighted.calibration_bias_[1] > (
        fitted.calibration_bias_[0] - fitted.calibration_bias_[1]
    )


def test_sefr_binary_platt_intercept():
    """Binary Platt fits a slope and an intercept, like a (nearly unregularized) logistic regression."""
    from sklearn.linear_model import LogisticRegression

    # noisy labels keep the data far from separable, where the weak penalty is negligible
    X, y = make_classification(5000, 8, weights=[0.8], flip_y=0.2, class_sep=0.5, random_state=0)
    w = np.random.RandomState(0).uniform(0.1, 3.0, len(y))
    closed = SEFRClassifier().fit(X, y, sample_weight=w)
    fitted = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=w)
    margins = (closed.decision_function(X) / closed.calibration_scale_).reshape(-1, 1)
    reference = LogisticRegression(C=1e12, tol=1e-10, max_iter=10000).fit(margins, y, sample_weight=w)
    # the only difference is the weak pull of the slope towards the closed form
    np.testing.assert_allclose(fitted.calibration_scale_, reference.coef_[0, 0], rtol=5e-3)
    np.testing.assert_allclose(fitted.calibration_bias_[0], reference.intercept_[0], rtol=5e-3, atol=1e-3)
    assert fitted.calibration_bias_[0] != 0
    # rescaling the weights (AdaBoost normalizes them) does not change the calibration
    rescaled = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=w / w.sum())
    np.testing.assert_allclose(rescaled.calibration_scale_, fitted.calibration_scale_, rtol=1e-6)
    np.testing.assert_allclose(rescaled.calibration_bias_, fitted.calibration_bias_, rtol=1e-6, atol=1e-8)
    # predict follows the calibrated score, which includes the intercept
    np.testing.assert_array_equal(fitted.predict(X), fitted.classes_[(fitted.decision_function(X) > 0).astype(int)])


def test_sefr_class_weight():
    X, y = make_classification(600, 8, weights=[0.8], random_state=0)
    base = SEFRClassifier().fit(X, y)
    costly = SEFRClassifier(class_weight={0: 1.0, 1: 4.0}).fit(X, y)
    # class weights cancel in the class means, and act as costs on the calibrated logit
    np.testing.assert_allclose(costly.coef_, base.coef_)
    np.testing.assert_allclose(costly.decision_function(X), base.decision_function(X) + np.log(4.0))
    assert (costly.predict(X) == 1).sum() > (base.predict(X) == 1).sum()

    # "balanced" favours the minority class, with either calibration
    for calibration in ("sigmoid", "platt"):
        plain = SEFRClassifier(calibration=calibration).fit(X, y)
        balanced = SEFRClassifier(calibration=calibration, class_weight="balanced").fit(X, y)
        recall = lambda clf: (clf.predict(X)[y == 1] == 1).mean()  # noqa: E731
        assert recall(balanced) > recall(plain)

    # multiclass: the closed-form bias is the log of the cost-weighted prior
    X, y = make_classification(600, 8, n_classes=3, n_informative=6, random_state=0)
    costs = {0: 2.0, 1: 1.0, 2: 0.5}
    clf = SEFRClassifier(class_weight=costs).fit(X, y)
    weighted = np.bincount(y) * np.array([2.0, 1.0, 0.5])
    np.testing.assert_allclose(clf.calibration_bias_, np.log(weighted / weighted.sum()))
    with pytest.raises(ValueError, match="sum to zero"):
        SEFRClassifier(class_weight={0: 0.0}).fit(X, y)


def test_sefr_calibration_subsample(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    X, y = make_classification(2000, 8, n_classes=4, n_informative=6, random_state=0)
    full = SEFRClassifier(calibration="platt").fit(X, y)
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 1000)
    sub = SEFRClassifier(calibration="platt").fit(X, y)
    np.testing.assert_allclose(full.coef_, sub.coef_)
    assert np.all(np.isfinite(sub.calibration_bias_))
    assert abs(log_loss(y, sub.predict_proba(X)) - log_loss(y, full.predict_proba(X))) < 0.05

    # the first row of every class and every other row weigh zero: the subsample
    # must still reach a positive-weight row of every class, and keep class totals
    weights = np.ones(len(y))
    weights[::2] = 0
    weights[[np.flatnonzero(y == k)[0] for k in range(4)]] = 0
    zeroed = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=weights)
    assert np.all(np.isfinite(zeroed.calibration_bias_))
    picked, picked_weights = zeroed._calibration_sample(y, weights)
    assert len(picked) * 4 <= 1000 and np.all(weights[picked] > 0)
    np.testing.assert_allclose(np.bincount(y[picked], weights=picked_weights), np.bincount(y, weights=weights))


def test_sefr_calibration_subsample_heavy_rows(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    # one heavy row per class carries most of its weight; the subsample must keep it,
    # and its calibration must match the full-data fit on the weighted log loss
    y = np.arange(1000) % 2
    X = (1 - y).astype(float).reshape(-1, 1)
    X[:2, 0] = y[:2]
    w = np.ones(1000)
    w[:2] = 10000.0
    full = SEFRClassifier(calibration="platt", scaling="none").fit(X, y, sample_weight=w)
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 200)
    sub = SEFRClassifier(calibration="platt", scaling="none").fit(X, y, sample_weight=w)
    rows, row_weights = sub._calibration_sample(y, w)
    assert {0, 1} <= set(rows) and len(rows) * 2 <= 200
    np.testing.assert_allclose(np.bincount(y[rows], weights=row_weights), np.bincount(y, weights=w))
    full_loss = log_loss(y, full.predict_proba(X), sample_weight=w)
    assert log_loss(y, sub.predict_proba(X), sample_weight=w) < full_loss + 0.02

    # heterogeneous weights: the subsample's weighted mean margin tracks the full data's
    rng = np.random.default_rng(1)
    X, y = make_classification(4000, 8, n_classes=3, n_informative=5, random_state=0)
    w = rng.lognormal(sigma=2.0, size=len(y))
    model = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=w)
    rows, row_weights = model._calibration_sample(y, w)
    margins = model._scale(X) @ model.coef_.T - model.intercept_
    np.testing.assert_allclose(
        np.average(margins[rows], axis=0, weights=row_weights),
        np.average(margins, axis=0, weights=w),
        atol=0.05 * margins.std(),
    )


def test_sefr_calibration_subsample_tiny_weights(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    # subnormal weights: the sampler must still draw every class and keep its total
    X, y = make_classification(1000, 4, random_state=0)
    w = np.full(len(y), 1e-310)
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 200)
    model = SEFRClassifier(calibration="platt").fit(X, y, sample_weight=w)
    rows, row_weights = model._calibration_sample(y, w)
    assert set(y[rows]) == {0, 1} and len(rows) * 2 <= 200
    np.testing.assert_allclose(np.bincount(y[rows], weights=row_weights), np.bincount(y, weights=w))
    assert np.all(np.isfinite(model.predict_proba(X)))


def test_sefr_platt_does_not_copy_features(monkeypatch):
    import tracemalloc

    # with every row kept, Platt calibration must not copy the feature matrix
    X, y = make_classification(20000, 100, random_state=0)
    fit_calibration = SEFRClassifier._fit_calibration
    extra = []

    def traced(self, *args):
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = fit_calibration(self, *args)
        extra.append(tracemalloc.get_traced_memory()[1] - before)
        return result

    monkeypatch.setattr(SEFRClassifier, "_fit_calibration", traced)
    tracemalloc.start()
    try:
        SEFRClassifier(calibration="platt").fit(X, y)
    finally:
        tracemalloc.stop()
    assert extra[0] < X.nbytes / 2


def test_sefr_calibration_subsample_periodic_labels(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    # labels cycling in order would alias with a fixed-stride subsample, which then
    # keeps every even-class row and a single odd-class row
    rng = np.random.default_rng(0)
    X, y = rng.random((4000, 8)), np.arange(4000) % 4
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 8000)
    model = SEFRClassifier(calibration="platt").fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X).mean(axis=0), 0.25, atol=0.02)


def test_sefr_calibration_too_many_classes(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    X, y = make_classification(300, 8, n_classes=4, n_informative=6, random_state=0)
    sigmoid = SEFRClassifier(calibration="sigmoid").fit(X, y)
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 12)
    with pytest.warns(UserWarning, match="sigmoid calibration"):
        platt = SEFRClassifier(calibration="platt").fit(X, y)
    np.testing.assert_allclose(platt.calibration_scale_, sigmoid.calibration_scale_)
    np.testing.assert_allclose(platt.calibration_bias_, sigmoid.calibration_bias_)


def test_sefr_sparse():
    X, y = make_classification(200, 8, random_state=0)
    X = np.where(np.abs(X) > 0.5, np.abs(X), 0.0)
    # every column holds a zero, so dense min-max scaling and sparse max scaling agree
    dense = SEFRClassifier().fit(X, y)
    sparse = SEFRClassifier().fit(scipy.sparse.csr_matrix(X), y)
    np.testing.assert_allclose(dense.coef_, sparse.coef_)
    np.testing.assert_allclose(dense.decision_function(X), sparse.decision_function(scipy.sparse.csr_matrix(X)))

    # a model fitted on dense data scores dense and sparse input identically, both
    # when its fitted minimum is zero and when it is not
    for data in (X, X + 1.0):
        fitted = SEFRClassifier().fit(data, y)
        for probe in (data, data - 0.5, data * 2):
            np.testing.assert_allclose(
                fitted.decision_function(scipy.sparse.csr_matrix(probe)), fitted.decision_function(probe)
            )

    # sparse input cannot be shifted into [0, 1] without densifying, so negatives are rejected
    signed = scipy.sparse.csr_matrix(np.where(y[:, None] == 1, X, -X))
    with pytest.raises(ValueError, match="Negative values"):
        SEFRClassifier().fit(signed, y)
    with pytest.raises(ValueError, match="Negative values"):
        SEFRClassifier(scaling="none").fit(-X, y)
    # out-of-range values at prediction time are clipped into [0, 1]
    assert np.all(sparse._scale(-signed).data >= 0)
    assert np.all(dense._scale(X * 3 - 1) >= 0) and np.all(dense._scale(X * 3 - 1) <= 1)


def test_sefr_sklearn_estimator_checks():
    for estimator in (SEFRClassifier(), SEFRClassifier(calibration="platt")):
        if "on_fail" in inspect.signature(check_estimator).parameters:  # scikit-learn >= 1.6
            results = check_estimator(estimator, on_fail=None)
            failed = [r["check_name"] for r in results if r["status"] == "failed"]
        else:
            failed = []
            for est, check in check_estimator(estimator, generate_only=True):
                try:
                    check(est)
                except Exception:
                    failed.append(getattr(check, "func", check).__name__)
        assert not failed, failed
    # sparse support is declared to scikit-learn < 1.6 too
    assert "sparse" in SEFRClassifier()._more_tags()["X_types"]


def test_sefr_estimators():
    X, y = make_classification(200, 8, random_state=0)
    assert set(SEFREstimator.search_space()) == {
        "class_weight",
        "threshold",
        "threshold_shift",
        "calibration",
    }
    assert set(SEFRBoostEstimator.search_space(data_size=(200, 8))) == {"n_estimators", "learning_rate", "calibration"}

    sefr = SEFREstimator(task="binary")
    sefr.fit(X, y)
    assert sefr.predict(X).shape == (200,)
    assert sefr.predict_proba(X).shape == (200, 2)
    assert sefr.feature_importances_ is not None

    boost = SEFRBoostEstimator(task="binary", n_estimators=4)
    boost.fit(X, y)
    assert boost.predict_proba(X).shape == (200, 2)

    # stacking clones the wrapper, which must keep its configured base learner
    from sklearn.base import clone

    boost = SEFRBoostEstimator(task="binary", n_estimators=4, calibration="sigmoid", class_weight="balanced")
    base = clone(boost).params["estimator" if "estimator" in boost.params else "base_estimator"]
    assert (base.calibration, base.class_weight) == ("sigmoid", "balanced")


def test_sefr_extreme_uniform_weights():
    # the fit only depends on the weights' ratios; huge weights used to overflow the
    # class totals into NaN probabilities
    X, y = np.array([[0.0], [0.25], [0.75], [1.0]]), np.array([0, 0, 1, 1])
    for calibration in ("sigmoid", "platt"):
        unit = SEFRClassifier(calibration=calibration).fit(X, y).predict_proba(X)
        for weight in (1e308, 1e-310):
            model = SEFRClassifier(calibration=calibration).fit(X, y, sample_weight=np.full(4, weight))
            np.testing.assert_allclose(model.predict_proba(X), unit)


def test_sefr_binary_proba_is_not_clipped():
    from scipy.special import expit

    # costs push every logit far below -30, where a clipped sigmoid gave all rows the
    # same probability and lost the ranking
    X, y = make_classification(200, 5, random_state=0)
    model = SEFRClassifier(class_weight={0: 1e30, 1: 1.0}).fit(X, y)
    scores = model.decision_function(X)
    assert scores.max() < -30
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba[:, 1], expit(scores), rtol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.unique(proba[:, 1]).size == np.unique(scores).size


def test_sefr_calibration_subsample_gathered_in_chunks(monkeypatch):
    import tracemalloc

    import flaml.automl.contrib.sefr as sefr

    # a strict calibration subsample of half the rows: gathering it in one piece would
    # copy half of X
    X, y = make_classification(20000, 100, random_state=0)
    monkeypatch.setattr(sefr, "_CALIBRATION_MAX_ENTRIES", 20000)
    whole = SEFRClassifier(calibration="platt").fit(X, y)
    monkeypatch.setattr(sefr, "_CHUNK_ENTRIES", 100_000)
    fit_calibration = SEFRClassifier._fit_calibration
    extra = []

    def traced(self, *args):
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = fit_calibration(self, *args)
        extra.append(tracemalloc.get_traced_memory()[1] - before)
        return result

    monkeypatch.setattr(SEFRClassifier, "_fit_calibration", traced)
    tracemalloc.start()
    try:
        chunked = SEFRClassifier(calibration="platt").fit(X, y)
    finally:
        tracemalloc.stop()
    assert extra[0] < X.nbytes / 8
    np.testing.assert_allclose(chunked.calibration_scale_, whole.calibration_scale_)
    np.testing.assert_allclose(chunked.calibration_bias_, whole.calibration_bias_)


def test_sefr_n_jobs(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    X, y = make_classification(200, 8, random_state=0)
    limits = []
    limit_blas = sefr._limit_blas
    monkeypatch.setattr(sefr, "_limit_blas", lambda n_jobs: limits.append(n_jobs) or limit_blas(n_jobs))

    # FLAML's n_jobs reaches the SEFR model, and bounds BLAS in fit and predict
    sefr_estimator = SEFREstimator(task="binary", n_jobs=1)
    sefr_estimator.fit(X, y)
    sefr_estimator.predict_proba(X)
    assert sefr_estimator.model.n_jobs == 1
    assert limits and set(limits) == {1}

    # SEFR-boost passes it to its base learners
    boost = SEFRBoostEstimator(task="binary", n_estimators=4, n_jobs=2)
    boost.fit(X, y)
    assert {est.n_jobs for est in boost.model.estimators_} == {2}

    for n_jobs in (0, 1.5, True):
        with pytest.raises(ValueError, match="n_jobs"):
            SEFRClassifier(n_jobs=n_jobs).fit(X, y)
    np.testing.assert_allclose(
        SEFRClassifier(n_jobs=-2).fit(X, y).predict_proba(X), SEFRClassifier().fit(X, y).predict_proba(X)
    )


def test_sefr_boost_budget():
    # the trial's time budget stops the boosting rounds; the rounds fitted so far are kept
    X, y = make_classification(300, 8, random_state=0)
    # SAMME also stops by itself once a round's weighted error reaches 0.5. At the default
    # learning_rate of 1.0 the errors on this data reach 0.5 from the seventh round on,
    # and rounding then decides between 6, 7 and 8 rounds. At 0.1 (the search space's
    # initial value) they stay below 0.2 for all 8 rounds, so every platform keeps 8.
    unbudgeted = SEFRBoostEstimator(task="binary", n_estimators=8, learning_rate=0.1)
    unbudgeted.fit(X, y)
    assert max(unbudgeted.model.estimator_errors_) < 0.4
    assert len(unbudgeted.model.estimators_) == 8
    assert unbudgeted.params["n_estimators"] == 8

    # a budget of 0 (time already used up) keeps only the first round, and the config
    # that FLAML saves for retraining records that one round
    budgeted = SEFRBoostEstimator(task="binary", n_estimators=8, learning_rate=0.1)
    budgeted.fit(X, y, budget=0)
    assert len(budgeted.model.estimators_) == 1
    assert budgeted.params["n_estimators"] == 1
    assert budgeted.predict_proba(X).shape == (300, 2)
    # the deadline belongs to one fit: neither the wrapper nor the model keeps it
    assert budgeted._deadline is None and "_deadline" not in vars(budgeted.model)
    # the one round kept is the unbudgeted fit's first round, and retraining reproduces it
    np.testing.assert_array_equal(budgeted.predict(X), unbudgeted.model.estimators_[0].predict(X))
    retrained = SEFRBoostEstimator(task="binary", **budgeted.params)
    retrained.fit(X, y)
    assert len(retrained.model.estimators_) == 1
    np.testing.assert_array_equal(retrained.predict(X), budgeted.predict(X))

    # the standalone fallback (scikit-learn >= 1.6) records one round too
    Xi, yi = make_classification(2000, 8, weights=[0.85], flip_y=0.1, class_sep=0.3, random_state=0)
    fallback = SEFRBoostEstimator(task="binary", n_estimators=4, class_weight="balanced", calibration="sigmoid")
    fallback.fit(Xi, yi)
    kept = len(fallback.model.estimators_) if hasattr(fallback.model, "estimators_") else 1
    assert fallback.params["n_estimators"] == kept


def test_sefr_boost_budget_with_frozen_clock(monkeypatch):
    # the round limit must not depend on the host's timer resolution: with a clock that
    # does not tick during the fit, a budget of 0 keeps one round and a positive budget
    # is never used up
    import types

    import flaml.automl.contrib.sefr as sefr

    X, y = make_classification(n_samples=300, n_features=8, random_state=42)
    unbudgeted = SEFRBoostEstimator(task="binary", n_estimators=10)
    unbudgeted.fit(X, y)
    assert len(unbudgeted.model.estimators_) > 1

    monkeypatch.setattr(sefr, "time", types.SimpleNamespace(time=lambda: 1000.0))
    zero = SEFRBoostEstimator(task="binary", n_estimators=10)
    zero.fit(X, y, budget=0)
    assert len(zero.model.estimators_) == 1
    assert zero.params["n_estimators"] == 1
    ample = SEFRBoostEstimator(task="binary", n_estimators=10)
    ample.fit(X, y, budget=60)
    assert len(ample.model.estimators_) == len(unbudgeted.model.estimators_)


def test_sefr_boost_cv_folds_request_the_configured_rounds():
    # CV reuses one estimator for every fold; a fold that keeps fewer rounds must not
    # shrink the rounds the next fold asks for, and the saved count is the most kept
    X, y = make_classification(300, 8, random_state=0)
    # learning_rate 0.1 keeps every round's error far from 0.5, where SAMME would stop
    # early on some platforms (see test_sefr_boost_budget)
    est = SEFRBoostEstimator(task="binary", n_estimators=6, learning_rate=0.1)
    est.fit(X, y, budget=0)
    assert est.params["n_estimators"] == 1
    est.cleanup()
    est.fit(X, y)
    assert len(est.model.estimators_) == 6
    assert est.params["n_estimators"] == 6
    est.cleanup()
    est.fit(X, y, budget=0)
    assert len(est.model.estimators_) == 1
    assert est.params["n_estimators"] == 6


def test_sefr_row_chunks_count_each_rows_entries(monkeypatch):
    # stored entries can pile up in a few rows; every chunk's copy must stay bounded
    from scipy.sparse import csr_matrix, vstack

    import flaml.automl.contrib.sefr as sefr

    monkeypatch.setattr(sefr, "_CHUNK_ENTRIES", 2000)
    dense_rows = csr_matrix(np.ones((40, 100)))
    empty_rows = csr_matrix((4000, 100))
    X = vstack([dense_rows, empty_rows]).tocsr()
    bounds = sefr._row_chunks(X, 1)
    assert bounds[0][0] == 0 and bounds[-1][1] == X.shape[0]
    assert all(end > start for start, end in bounds)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert max(X[start:end].nnz for start, end in bounds) <= 2000
    # gathered rows are bounded the same way
    rows = np.arange(X.shape[0])[::-1]
    gathered = sefr._row_chunks(X, 1, rows)
    assert max(X[rows[start:end]].nnz for start, end in gathered) <= 2000
    # a row longer than the cap is a chunk of its own
    wide = csr_matrix(np.ones((3, 5000)))
    assert sefr._row_chunks(wide, 1) == [(0, 1), (1, 2), (2, 3)]


def test_sefr_boost_routes_all_sefr_options():
    # every SEFRClassifier option configures the base learner, not AdaBoost
    X, y = make_classification(300, 8, random_state=0)
    options = {"threshold": "balanced", "threshold_shift": 0.2, "eps": 1e-6, "scaling": "none"}
    boost = SEFRBoostEstimator(task="binary", n_estimators=4, **options)
    boost.fit(np.abs(X), y)
    base = boost.model.estimators_[0]
    assert {key: base.get_params()[key] for key in options} == options


def test_sefr_blas_limit_fallback_and_serialized(monkeypatch):
    import threading

    import threadpoolctl

    import flaml.automl.contrib.sefr as sefr

    X, y = make_classification(200, 8, random_state=0)

    # threadpoolctl 2.x (allowed by scikit-learn 1.0) has no ThreadpoolController
    calls = []

    class Limits:
        def __init__(self, limits, user_api):
            calls.append((limits, user_api))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    # raising=False: on threadpoolctl 2.x the attribute is already absent
    monkeypatch.delattr(threadpoolctl, "ThreadpoolController", raising=False)
    monkeypatch.setattr(threadpoolctl, "threadpool_limits", Limits)
    SEFRClassifier(n_jobs=1).fit(X, y)
    assert calls and set(calls) == {(1, "blas")}
    monkeypatch.undo()

    # limits change process-wide state, so limited blocks in two threads never overlap
    active, peak = [0], [0]

    class Counted(Limits):
        def __enter__(self):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            return self

        def __exit__(self, *exc):
            active[0] -= 1
            return False

    class Controller:
        def limit(self, limits, user_api):
            return Counted(limits, user_api)

    # the controller path, also on threadpoolctl 2.x, where the class does not exist
    monkeypatch.setattr(threadpoolctl, "ThreadpoolController", Controller, raising=False)
    monkeypatch.setattr(sefr, "_BLAS_CONTROLLER", [Controller()])
    X_big, y_big = make_classification(5000, 20, random_state=0)
    threads = [threading.Thread(target=lambda: SEFRClassifier(n_jobs=1).fit(X_big, y_big)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak[0] == 1 and active[0] == 0


def test_sefr_sparse_tiny_spread():
    # a column whose maximum is subnormal: 1 / spread overflows, so the sparse scaling
    # divides by the spread instead
    rng = np.random.default_rng(0)
    X = np.where(rng.random((200, 4)) < 0.5, rng.random((200, 4)), 0.0)
    X[:, 0] *= 1e-310
    y = (X[:, 1] > 0.3).astype(int)
    dense = SEFRClassifier().fit(X, y)
    sparse = SEFRClassifier().fit(scipy.sparse.csr_matrix(X), y)
    np.testing.assert_allclose(sparse._scale(scipy.sparse.csr_matrix(X)).toarray(), dense._scale(X), rtol=1e-12)
    np.testing.assert_allclose(sparse.decision_function(scipy.sparse.csr_matrix(X)), dense.decision_function(X))


def test_sefr_sparse_duplicate_entries():
    # a CSR row may store one feature as several entries; the clip applies to their sum
    rng = np.random.default_rng(0)
    X = rng.random((50, 2))
    y = (X[:, 0] > 0.5).astype(int)
    model = SEFRClassifier().fit(scipy.sparse.csr_matrix(X), y)
    split = scipy.sparse.csr_matrix((np.array([0.75, 0.75, 0.2]), np.array([0, 0, 1]), np.array([0, 3])), shape=(1, 2))
    canonical = np.array([[1.5, 0.2]])
    np.testing.assert_allclose(model.decision_function(split), model.decision_function(canonical))
    sparse_canonical = scipy.sparse.csr_matrix(canonical)
    np.testing.assert_allclose(model.decision_function(split), model.decision_function(sparse_canonical))
    # the caller's matrix is left as it was
    assert split.nnz == 3 and split.data.tolist() == [0.75, 0.75, 0.2]

    # fitting on split entries is fitting on their sums
    halves = scipy.sparse.csr_matrix(
        (np.repeat(X.ravel() / 2, 2), np.tile(np.repeat([0, 1], 2), 50), np.arange(0, 201, 4)), shape=X.shape
    )
    np.testing.assert_allclose(SEFRClassifier().fit(halves, y).coef_, model.coef_)
    assert halves.nnz == 200


def test_sefr_sparse_duplicates_that_overflow():
    # finite entries pass validation, but their sum may not be finite: that is an error,
    # not a model with NaN coefficients
    overflow = scipy.sparse.csr_matrix(([1e308, 1e308], [0, 0], [0, 2, 2]), shape=(2, 1))
    with pytest.raises(ValueError, match="sum overflows"):
        SEFRClassifier().fit(overflow, np.array([0, 1]))
    model = SEFRClassifier().fit(scipy.sparse.csr_matrix([[0.0], [1.0]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="sum overflows"):
        model.predict_proba(overflow)
    # the caller's matrix is left as it was
    assert overflow.nnz == 2 and overflow.data.tolist() == [1e308, 1e308]


def test_sefr_sparse_scaling_memory(monkeypatch):
    import tracemalloc

    import flaml.automl.contrib.sefr as sefr

    # scaling copies the matrix once; the per-entry spreads are gathered a block at a time
    monkeypatch.setattr(sefr, "_CHUNK_ENTRIES", 10_000)
    X = scipy.sparse.random(20000, 100, density=0.3, format="csr", random_state=0)
    model = SEFRClassifier().fit(X, np.random.default_rng(0).integers(0, 2, 20000))
    copy_bytes = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
    tracemalloc.start()
    try:
        scaled = model._scale(X)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert scaled.nnz == X.nnz
    assert peak < copy_bytes + X.data.nbytes / 4


def test_sefr_unsorted_sparse_input_is_copied_once(monkeypatch):
    import tracemalloc

    import flaml.automl.contrib.sefr as sefr

    # a CSR matrix that is not in canonical format is copied to sum its duplicates;
    # scaling then works on that private copy instead of copying it again, and the
    # caller's matrix is left as it was
    monkeypatch.setattr(sefr, "_CHUNK_ENTRIES", 10_000)
    X = scipy.sparse.random(20000, 100, density=0.3, format="csr", random_state=0)
    y = np.random.default_rng(0).integers(0, 2, 20000)
    model = SEFRClassifier().fit(X, y)
    # the same matrix with every row's entries stored in reverse column order
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    order = np.lexsort((-np.arange(X.nnz), rows))
    unsorted = scipy.sparse.csr_matrix((X.data[order], X.indices[order], X.indptr.copy()), shape=X.shape)
    assert not unsorted.has_canonical_format
    given = (unsorted.data.copy(), unsorted.indices.copy(), unsorted.indptr.copy())
    copy_bytes = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
    tracemalloc.start()
    try:
        scores = model.decision_function(unsorted)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_allclose(scores, model.decision_function(X), rtol=1e-12)
    assert peak < copy_bytes + X.data.nbytes / 4
    for array, before in zip((unsorted.data, unsorted.indices, unsorted.indptr), given):
        np.testing.assert_array_equal(array, before)
    # fit takes the same path, and gives the model of the canonical matrix
    refit = SEFRClassifier().fit(unsorted, y)
    np.testing.assert_allclose(refit.coef_, model.coef_, rtol=1e-12)
    np.testing.assert_array_equal(unsorted.data, given[0])
    # dropping zero-weight rows also makes a private copy, scaled in place
    canonical_data = X.data.copy()
    weights = np.ones(X.shape[0])
    weights[::3] = 0.0
    weighted = SEFRClassifier().fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(X.data, canonical_data)
    kept = weights > 0
    np.testing.assert_allclose(weighted.coef_, SEFRClassifier().fit(X[kept], y[kept]).coef_, rtol=1e-12)


def test_sefr_extreme_class_costs():
    # balanced costs of a class with a tiny total weight, and a huge cost ratio, used to
    # overflow into NaN probabilities and infinite scores
    X = np.array([[0.0, 1.0], [0.1, 0.9], [0.5, 0.5], [0.6, 0.4], [1.0, 0.0], [0.9, 0.1]])
    y = np.array([0, 0, 1, 1, 2, 2])
    weights = np.array([1, 1, 1e-310, 1e-310, 1, 1])
    for calibration in ("sigmoid", "platt"):
        model = SEFRClassifier(class_weight="balanced", calibration=calibration).fit(X, y, sample_weight=weights)
        proba = model.predict_proba(X)
        assert np.all(np.isfinite(proba))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    Xb, yb = make_classification(200, 5, random_state=0)
    for calibration in ("sigmoid", "platt"):
        model = SEFRClassifier(class_weight={0: 1e-310, 1: 1.0}, calibration=calibration).fit(Xb, yb)
        assert np.all(np.isfinite(model.decision_function(Xb)))
    sigmoid = SEFRClassifier(class_weight={0: 1e-310, 1: 1.0}).fit(Xb, yb)
    np.testing.assert_allclose(sigmoid.calibration_bias_, [-np.log(1e-310)])


def test_sefr_sparse_scoring_does_not_copy(monkeypatch):
    import tracemalloc

    # 600,000 stored entries fit one chunk, so scoring the training rows uses the sparse X
    # itself: a CSR row slice would copy every stored entry
    rng = np.random.default_rng(0)
    X = scipy.sparse.random(20000, 100, density=0.3, format="csr", random_state=0)
    y = rng.integers(0, 2, 20000)
    score_std = SEFRClassifier._score_std
    extra = []

    def traced(self, *args):
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = score_std(self, *args)
        extra.append(tracemalloc.get_traced_memory()[1] - before)
        return result

    monkeypatch.setattr(SEFRClassifier, "_score_std", traced)
    tracemalloc.start()
    try:
        SEFRClassifier().fit(X, y)
    finally:
        tracemalloc.stop()
    assert extra[0] < X.data.nbytes / 4


def test_sefr_sparse_batch_on_dense_model_in_chunks(monkeypatch):
    import flaml.automl.contrib.sefr as sefr

    # a model fitted on dense data with a nonzero minimum densifies sparse input, one
    # bounded block of rows at a time
    X, y = make_classification(400, 10, random_state=0)
    model = SEFRClassifier().fit(X, y)
    expected = model.decision_function(X)
    monkeypatch.setattr(sefr, "_CHUNK_ENTRIES", 500)
    rows = []
    scale = SEFRClassifier._scale

    def traced(self, data):
        rows.append(data.shape[0])
        return scale(self, data)

    monkeypatch.setattr(SEFRClassifier, "_scale", traced)
    np.testing.assert_allclose(model.decision_function(scipy.sparse.csr_matrix(X)), expected)
    assert max(rows) == 50 and sum(rows) == 400


def test_sefr_boost_first_round_worse_than_random():
    from sklearn.ensemble import AdaBoostClassifier

    # with balanced costs and the closed-form calibration, SEFR predicts the minority
    # class almost everywhere on this imbalanced data: worse than chance for AdaBoost
    X, y = make_classification(2000, 8, weights=[0.85], flip_y=0.1, class_sep=0.3, random_state=0)
    base = SEFRClassifier(class_weight="balanced")
    assert np.mean(base.fit(X, y).predict(X) != y) > 0.5

    boost = SEFRBoostEstimator(task="binary", n_estimators=4, class_weight="balanced", calibration="sigmoid")
    boost.fit(X, y)
    if not isinstance(boost.model, AdaBoostClassifier):  # scikit-learn >= 1.6 cannot boost it
        np.testing.assert_allclose(boost.predict_proba(X), base.predict_proba(X))
    assert boost.predict_proba(X).shape == (2000, 2)

    from flaml import AutoML

    automl = AutoML()
    automl.fit(X, y, task="binary", estimator_list=["sefr_boost"], time_budget=1, verbose=0)
    assert automl.predict_proba(X).shape == (2000, 2)

    # grouped fits pass groups through the fit kwargs, which the fallback must drop
    from sklearn.model_selection import GroupKFold

    X = np.tile([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], (100, 1))
    y = np.tile([0, 1, 1, 0], 100)
    groups = np.repeat(np.arange(100), 4)
    boost = SEFRBoostEstimator(task="binary", n_estimators=4, calibration="platt")
    boost.fit(X, y, groups=groups, sample_weight=np.ones(len(y)))
    assert np.all(np.isfinite(boost.predict_proba(X)))
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="binary",
        estimator_list=["sefr_boost"],
        eval_method="cv",
        split_type=GroupKFold(n_splits=3),
        groups=groups,
        time_budget=2,
        verbose=0,
    )
    assert automl.predict_proba(X).shape == (400, 2)


@pytest.mark.parametrize("loss", ["huber", "epsilon_insensitive", "squared_epsilon_insensitive"])
def test_sgd_regression_uses_tuned_epsilon(loss):
    X, y = make_regression(n_samples=100, n_features=4, noise=1.0, random_state=0)
    sgd = SGDEstimator(task="regression", loss=loss, epsilon=0.01)
    sgd.fit(X, y)
    assert sgd.model.epsilon == 0.01


def test_sgd_modified_huber_drops_epsilon():
    sgd = SGDEstimator(task="binary", loss="modified_huber", epsilon=0.01)
    assert "epsilon" not in sgd.get_params()


def _sgd_data():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(600, 4))
    y = X @ np.array([1.0, 2.0, -1.0, 0.0])
    # The last feature is irrelevant, but much larger than the others.
    X[:, 3] = rng.randint(20000, 90000, 600)
    return X, y


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_sgd_learns_with_features_of_different_scales(task):
    X, y = _sgd_data()
    if task == "binary":
        y = (y > 0).astype(int)
    sgd = SGDEstimator(task=task)
    sgd.fit(X[:400], y[:400])
    pred = sgd.predict(X[400:])
    score = r2_score(y[400:], pred) if task == "regression" else np.mean(y[400:] == pred)
    assert score > 0.9


def test_sgd_uses_the_scale_of_the_training_data():
    X, y = _sgd_data()
    sgd = SGDEstimator(task="regression")
    sgd.fit(X[:400], y[:400])
    pred = sgd.predict(X[400:])
    np.testing.assert_allclose(sgd.predict(X[400:401]), pred[:1])
    np.testing.assert_allclose(sgd.model.predict(sgd.preprocess(X[400:])), pred)


def test_sgd_keeps_sparse_data_sparse():
    X, y = _sgd_data()
    sgd = SGDEstimator(task="regression")
    sgd.fit(scipy.sparse.csr_matrix(X[:400]), y[:400])
    assert scipy.sparse.issparse(sgd.preprocess(scipy.sparse.csr_matrix(X[400:])))
    np.testing.assert_allclose(
        sgd.predict(scipy.sparse.csr_matrix(X[400:])), sgd.model.predict(X[400:] / sgd.scaler.scale_)
    )


@pytest.mark.parametrize("metric", ["mse", "r2", None])
def test_sgd_score_scales_the_data_once(metric):
    X, y = _sgd_data()
    sgd = SGDEstimator(task="regression")
    sgd.fit(X[:400], y[:400])
    pred = sgd.predict(X[400:])
    expected = mean_squared_error(y[400:], pred) if metric == "mse" else r2_score(y[400:], pred)
    np.testing.assert_allclose(sgd.score(X[400:], y[400:], metric=metric), expected)


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_sgd_trained_on_dense_data_predicts_on_sparse_data(task):
    X, y = _sgd_data()
    if task == "binary":
        y = (y > 0).astype(int)
    sgd = SGDEstimator(task=task)
    sgd.fit(X[:400], y[:400])
    np.testing.assert_allclose(sgd.predict(scipy.sparse.csr_matrix(X[400:])), sgd.predict(X[400:]))


def test_sgd_saved_by_an_earlier_version_still_predicts():
    X, y = _sgd_data()
    sgd = SGDEstimator(task="regression")
    normalizer = Normalizer()
    sgd._model = SGDRegressor(random_state=0).fit(normalizer.fit_transform(X), y)
    del sgd.scaler
    sgd.normalizer = normalizer
    np.testing.assert_allclose(sgd.predict(X), sgd.model.predict(normalizer.transform(X)))


if __name__ == "__main__":
    test_lrl2()
    test_prep()
