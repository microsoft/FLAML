import os
import sys
from test._artifact_paths import artifact_path

import pytest

from flaml.tune.spark.utils import check_spark

spark_available, _ = check_spark()
skip_spark = not spark_available

pytestmark = [pytest.mark.skipif(skip_spark, reason="Spark is not installed. Skip all spark tests."), pytest.mark.spark]
os.environ["FLAML_MAX_CONCURRENT"] = "2"


def run_automl(budget=30, dataset_format="dataframe", hpo_method=None, *, live=False):
    performance_check_budget = 3600
    if sys.platform == "darwin" or "nt" in os.name or "3.10" not in sys.version:
        budget = 30  # revise the buget if the platform is not linux + python 3.10
    if budget >= performance_check_budget:
        max_iter = 60
        performance_check_budget = None
    else:
        max_iter = None
    if live:
        from flaml.automl.data import load_openml_dataset

        X_train, X_test, y_train, y_test = load_openml_dataset(
            dataset_id=1169, data_dir="test/", dataset_format=dataset_format
        )
    else:
        from test.automl.test_notebook_example import _load_notebook_fixture

        X_train, X_test, y_train, y_test = _load_notebook_fixture(dataset_format)

    """ import AutoML class from flaml package """
    from flaml import AutoML

    automl = AutoML()
    settings = {
        "time_budget": budget,  # total running time in seconds
        "max_iter": max_iter,  # maximum number of iterations
        "metric": "accuracy",  # primary metrics can be chosen from: ['accuracy','roc_auc','roc_auc_ovr','roc_auc_ovo','f1','log_loss','mae','mse','r2']
        "task": "classification",  # task type
        "log_file_name": artifact_path(__file__, "airlines_experiment.log"),  # flaml log file
        "seed": 7654321,  # random seed
        "hpo_method": hpo_method,
        "log_type": "all",
        "estimator_list": [
            "lgbm",
            "xgboost",
            "xgb_limitdepth",
            "rf",
            "extra_tree",
        ],  # list of ML learners
        "eval_method": "holdout",
        "n_concurrent_trials": 2,
        "use_spark": True,
        "featurization": "off",
    }

    """The main flaml automl API"""
    automl.fit(X_train=X_train, y_train=y_train, **settings)
    assert automl.best_estimator is not None, "Spark tuning must train a model"

    """ retrieve best config and best learner """
    print("Best ML leaner:", automl.best_estimator)
    print("Best hyperparmeter config:", automl.best_config)
    print(f"Best accuracy on validation data: {1 - automl.best_loss:.4g}")
    print(f"Training duration of best run: {automl.best_config_train_time:.4g} s")
    print(automl.model.estimator)
    print(automl.best_config_per_estimator)
    print("time taken to find best model:", automl.time_to_find_best_model)

    """ compute predictions of testing dataset """
    y_pred = automl.predict(X_test)
    print("Predicted labels", y_pred)
    print("True labels", y_test)
    y_pred_proba = automl.predict_proba(X_test)[:, 1]
    """ compute different metric values on testing dataset """
    from flaml.automl.ml import sklearn_metric_loss_score

    accuracy = 1 - sklearn_metric_loss_score("accuracy", y_pred, y_test)
    print("accuracy", "=", accuracy)
    print("roc_auc", "=", 1 - sklearn_metric_loss_score("roc_auc", y_pred_proba, y_test))
    print("log_loss", "=", sklearn_metric_loss_score("log_loss", y_pred_proba, y_test))
    if performance_check_budget is None:
        assert accuracy >= 0.669, "the accuracy of flaml should be larger than 0.67"


def test_automl_array():
    run_automl(3, "array", "bs")


@pytest.mark.live_openml
@pytest.mark.skipif(
    os.environ.get("FLAML_RUN_OPENML_LIVE") != "1",
    reason="Set FLAML_RUN_OPENML_LIVE=1 to run the live OpenML parallel-training test",
)
def test_live_automl_array():
    run_automl(3, "array", "bs", live=True)


def _test_automl_performance():
    # sometimes it takes too long in the CI, so we skip this test
    run_automl(3600, live=True)


if __name__ == "__main__":
    test_automl_array()
    _test_automl_performance()
