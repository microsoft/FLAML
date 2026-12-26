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
