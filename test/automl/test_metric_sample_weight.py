import numpy as np
import pytest
from sklearn.metrics import mean_absolute_percentage_error

from flaml import AutoML
from flaml.automl.ml import sklearn_metric_loss_score


def test_mape_uses_sample_weight():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.7])
    sample_weight = np.array([1.0, 2.0, 1.0, 1.0])

    score = sklearn_metric_loss_score("mape", y_pred, y_true, sample_weight=sample_weight)

    expected = mean_absolute_percentage_error(y_true, y_pred, sample_weight=sample_weight)
    assert score == pytest.approx(expected)
    assert score != pytest.approx(mean_absolute_percentage_error(y_true, y_pred))


@pytest.mark.parametrize(
    "task, split_type",
    [("classification", "stratified"), ("regression", "uniform"), ("classification", "time")],
)
def test_holdout_treats_none_sample_weight_as_omitted(task, split_type):
    X = np.random.RandomState(0).rand(100, 3)
    y = (X[:, 0] > 0.5).astype(int) if task == "classification" else X[:, 0]
    losses = []
    for kwargs in ({}, {"sample_weight": None}):
        automl = AutoML()
        automl.fit(
            X,
            y,
            task=task,
            split_type=split_type,
            eval_method="holdout",
            estimator_list=["lgbm"],
            max_iter=2,
            verbose=0,
            **kwargs,
        )
        losses.append(automl.best_loss)
    assert np.isfinite(losses).all()
    assert losses[0] == losses[1]


def test_retrain_from_log_keeps_estimator_weight_when_sample_weight_is_none(tmp_path):
    rng = np.random.RandomState(0)
    X = rng.rand(100, 3)
    y = X[:, 0] + rng.rand(100)
    weight = np.where(X[:, 1] > 0.5, 100.0, 0.01)
    log_file = str(tmp_path / "automl.log")
    settings = dict(task="regression", split_type="time", eval_method="holdout")
    AutoML().fit(X, y, estimator_list=["lgbm"], max_iter=2, log_file_name=log_file, verbose=0, **settings)

    predictions = []
    for kwargs in ({}, {"sample_weight": None}):
        automl = AutoML()
        automl.retrain_from_log(
            log_file,
            X,
            y,
            train_full=True,
            fit_kwargs_by_estimator={"lgbm": {"sample_weight": weight}},
            **settings,
            **kwargs,
        )
        predictions.append(automl.predict(X))
    np.testing.assert_allclose(predictions[1], predictions[0])


@pytest.mark.parametrize(
    "task, settings",
    [
        ("regression", dict(eval_method="cv", split_type="uniform")),
        ("regression", dict(eval_method="holdout", split_type="uniform")),
        ("regression", dict(eval_method="holdout", split_type="time")),
        ("regression", dict(eval_method="holdout", split_type="group", groups=np.repeat(np.arange(24), 10))),
        ("regression", dict(eval_method="holdout", sample=True, min_sample_size=50, max_iter=8)),
        ("classification", dict(eval_method="cv")),
        ("classification", dict(eval_method="holdout")),
        ("classification", dict(eval_method="holdout", allow_label_overlap=False)),
    ],
)
def test_estimator_weights_stay_with_their_rows(task, settings):
    # the first feature is the row number, and each learner has its own weights
    rows = np.arange(240.0)
    X = np.column_stack([rows, np.random.RandomState(0).rand(240)])
    y = np.sin(rows)
    if task == "classification":
        y = np.where(rows < 3, 2, rows % 2)  # one rare class
    scale = {"RandomForestEstimator": 1, "ExtraTreesEstimator": 10}
    checked = set()

    def metric(X_val, y_val, estimator, labels, X_train, y_train, weight_val, weight_train, *args):
        name = type(estimator).__name__
        for data, weight in ((X_train, weight_train), (X_val, weight_val)):
            if name in scale:
                np.testing.assert_array_equal(weight, scale[name] * (data[:, 0] + 1))
            else:
                assert weight is None
        checked.add((name, len(X_train)))
        return np.mean(estimator.predict(X_val) != y_val), {}

    AutoML().fit(
        X,
        y,
        task=task,
        metric=metric,
        estimator_list=["rf", "extra_tree", "lgbm"],
        fit_kwargs_by_estimator={"rf": {"sample_weight": rows + 1}, "extra_tree": {"sample_weight": 10 * (rows + 1)}},
        learner_selector="roundrobin",
        n_splits=3,
        n_jobs=1,
        verbose=0,
        **{"max_iter": 6, **settings},
    )
    assert {name for name, _ in checked} == {*scale, "LGBMEstimator"}
    if settings.get("sample"):
        assert all(any(size < 216 for name, size in checked if name == weighted) for weighted in scale)


@pytest.mark.parametrize("eval_method", ["cv", "holdout"])
@pytest.mark.parametrize("own_validation_data", [False, True])
def test_estimator_weight_gives_the_same_model_as_the_general_weight(eval_method, own_validation_data, tmp_path):
    rng = np.random.RandomState(0)
    X = rng.rand(200, 3)
    y = X[:, 0] + rng.rand(200)
    weight = np.where(X[:, 1] > 0.5, 100.0, 0.01)
    settings = dict(task="regression", n_jobs=1, verbose=0, eval_method=eval_method)
    if own_validation_data:
        settings.update(eval_method="holdout", X_val=X[:40], y_val=y[:40], sample_weight_val=weight[:40])
    log_file = str(tmp_path / "automl.log")
    predictions, losses = [], []
    for kwargs in ({"sample_weight": weight}, {"fit_kwargs_by_estimator": {"rf": {"sample_weight": weight.tolist()}}}):
        automl = AutoML()
        automl.fit(X, y, estimator_list=["rf"], max_iter=2, log_file_name=log_file, **settings, **kwargs)
        losses.append(automl.best_loss)
        predictions.append(automl.predict(X))
        automl = AutoML()
        automl.retrain_from_log(log_file, X, y, task="regression", eval_method=eval_method, n_jobs=1, **kwargs)
        predictions.append(automl.predict(X))
    assert losses[0] == losses[1]
    np.testing.assert_allclose(predictions[2], predictions[0])
    np.testing.assert_allclose(predictions[3], predictions[1])


@pytest.mark.parametrize("estimator_list", ["auto", ["lgbm", "rf_spark"]])
def test_weights_of_an_unused_estimator_do_not_change_the_data(estimator_list):
    # rows of a rare class are duplicated only when there are no weights
    X = np.random.RandomState(0).rand(240, 2)
    y = np.where(np.arange(240) < 3, 2, np.arange(240) % 2)
    sizes = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args):
        sizes.append(len(X_train) + len(X_val))
        return 0, {}

    unused = {name: {"sample_weight": np.ones(240)} for name in ("histgb", "rf_spark")}
    for kwargs in ({}, unused):
        AutoML().fit(
            X,
            y,
            task="classification",
            metric=metric,
            estimator_list=estimator_list,
            eval_method="holdout",
            max_iter=2,
            n_jobs=1,
            verbose=0,
            fit_kwargs_by_estimator=kwargs,
        )
    assert len(sizes) == 4 and min(sizes) == max(sizes) > 240


def test_estimator_weights_that_are_not_per_row_are_passed_on(monkeypatch):
    # XGBRanker takes one weight per group, and weights of learners that are not used do not matter
    from flaml.automl.model import XGBoostSklearnEstimator

    seen = []
    fit = XGBoostSklearnEstimator.fit
    monkeypatch.setattr(
        XGBoostSklearnEstimator,
        "fit",
        lambda self, *args, **kwargs: seen.append(kwargs["sample_weight"]) or fit(self, *args, **kwargs),
    )
    rng = np.random.RandomState(0)
    group_weight = np.arange(1.0, 7.0)
    AutoML().fit(
        rng.rand(60, 2),
        rng.randint(0, 3, 60),
        task="rank",
        groups=np.repeat(np.arange(6), 10),
        estimator_list=["xgboost"],
        max_iter=1,
        n_jobs=1,
        verbose=0,
        fit_kwargs_by_estimator={"xgboost": {"sample_weight": group_weight}, "lgbm": {"sample_weight": np.ones(5)}},
    )
    assert seen and all(weight is group_weight for weight in seen)
