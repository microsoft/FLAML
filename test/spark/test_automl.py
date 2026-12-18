import os
from test._artifact_paths import artifact_path

import numpy as np
import pytest
import scipy.sparse

from flaml import AutoML
from flaml.tune.spark.utils import check_spark

# For spark, we need to put customized learner in a separate file
if os.path.exists(os.path.join(os.getcwd(), "test", "spark", "mylearner.py")):
    try:
        from test.spark.mylearner import MinEstimatorsLGBM, MyLargeLGBM

        skip_my_learner = False
    except ImportError:
        skip_my_learner = True
        MyLargeLGBM = MinEstimatorsLGBM = None
else:
    MyLargeLGBM = MinEstimatorsLGBM = None
    skip_my_learner = True

os.environ["FLAML_MAX_CONCURRENT"] = "2"

spark_available, _ = check_spark()
skip_spark = not spark_available

pytestmark = [pytest.mark.skipif(skip_spark, reason="Spark is not installed. Skip all spark tests."), pytest.mark.spark]


@pytest.mark.usefixtures("fabric_runtime")
def test_parallel_xgboost_and_pickle(hpo_method=None, data_size=1000):
    import flaml.visualization as fviz

    automl_experiment = AutoML()
    automl_settings = {
        "time_budget": 30,
        "metric": "ap",
        "task": "classification",
        "log_file_name": artifact_path(__file__, "test/sparse_classification.log"),
        "estimator_list": ["xgboost"],
        "log_type": "all",
        "n_jobs": 1,
        "n_concurrent_trials": 2,
        "hpo_method": hpo_method,
        "use_spark": True,
    }
    X_train = scipy.sparse.eye(data_size)
    y_train = np.random.randint(2, size=data_size)

    automl_experiment.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl_experiment.predict(X_train))
    print(automl_experiment.model)
    print(automl_experiment.config_history)
    print(automl_experiment.best_model_for_estimator("xgboost"))
    print(automl_experiment.best_iteration)
    print(automl_experiment.best_estimator)

    # test pickle and load_pickle, should work for vizualization and prediction
    automl_experiment.pickle(artifact_path(__file__, "automl_xgboost_spark.pkl"))
    automl_loaded = AutoML().load_pickle(artifact_path(__file__, "automl_xgboost_spark.pkl"))
    assert automl_loaded.best_estimator == automl_experiment.best_estimator
    assert automl_loaded.best_loss == automl_experiment.best_loss
    automl_loaded.predict(X_train)

    fig1 = fviz.plot_optimization_history(automl_experiment)
    fig2 = fviz.plot_optimization_history(automl_loaded)
    assert fig1.to_json() == fig2.to_json()
    fviz.plot_feature_importance(automl_loaded)
    fviz.plot_parallel_coordinate(automl_loaded)
    fviz.plot_contour(automl_loaded)
    fviz.plot_edf(automl_loaded)
    fviz.plot_timeline(automl_loaded)
    fviz.plot_slice(automl_loaded)
    fviz.plot_param_importance(automl_loaded)


@pytest.mark.usefixtures("fabric_runtime")
def test_parallel_xgboost_others():
    # use random search as the hpo_method
    test_parallel_xgboost_and_pickle(hpo_method="random")


@pytest.mark.skip(reason="currently not supporting too large data, will support spark dataframe in the future")
def test_large_dataset():
    test_parallel_xgboost_and_pickle(data_size=90000000)


@pytest.mark.skipif(
    skip_my_learner,
    reason="please run pytest in the root directory of FLAML, i.e., the directory that contains the setup.py file",
)
def test_custom_learner(data_size=1000):
    automl_experiment = AutoML()
    automl_experiment.add_learner(learner_name="large_lgbm", learner_class=MyLargeLGBM)
    automl_settings = {
        "time_budget": 2,
        "task": "classification",
        "log_file_name": artifact_path(__file__, "test/sparse_classification_oom.log"),
        "estimator_list": ["large_lgbm"],
        "log_type": "all",
        "n_jobs": 1,
        "hpo_method": "random",
        "n_concurrent_trials": 2,
        "use_spark": True,
    }
    X_train = scipy.sparse.eye(data_size)
    y_train = np.random.randint(2, size=data_size)

    automl_experiment.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl_experiment.predict(X_train))
    print(automl_experiment.model)
    print(automl_experiment.config_history)
    print(automl_experiment.best_model_for_estimator("large_lgbm"))
    print(automl_experiment.best_iteration)
    print(automl_experiment.best_estimator)


@pytest.mark.skipif(
    skip_my_learner,
    reason="please run pytest in the root directory of FLAML, i.e., the directory that contains the setup.py file",
)
@pytest.mark.parametrize("hpo_method", ["cfo", "bs"])
def test_config_constraints_joint_search(hpo_method):
    """Estimator config constraints are enforced in the joint (parallel) search.

    The constraint excludes the low-cost initial n_estimators (4), so the search
    must start the constrained learner from a feasible config.
    """
    from sklearn.datasets import make_classification

    from flaml.automl.training_log import training_log_reader

    log_file_name = f"test/config_constraints_joint_{hpo_method}.log"
    automl_experiment = AutoML()
    automl_experiment.add_learner(learner_name="min_lgbm", learner_class=MinEstimatorsLGBM)
    X_train, y_train = make_classification(n_samples=600, n_features=10, random_state=0)
    automl_experiment.fit(
        X_train=X_train,
        y_train=y_train,
        task="classification",
        estimator_list=["min_lgbm", "rf"],
        hpo_method=hpo_method,
        time_budget=10,
        n_concurrent_trials=2,
        use_spark=True,
        n_jobs=1,
        log_file_name=log_file_name,
        log_type="all",
    )
    trained = []
    with training_log_reader(log_file_name) as reader:
        for record in reader.records():
            config = record.config.get("ml", record.config)
            if record.learner == "min_lgbm" and record.validation_loss != np.inf:
                trained.append(config["n_estimators"])
    assert trained, "the constrained learner was never trained"
    assert all(n >= 16 for n in trained), trained
    if automl_experiment.best_estimator == "min_lgbm":
        assert automl_experiment.best_config["n_estimators"] >= 16


@pytest.mark.skipif(
    skip_my_learner,
    reason="please run pytest in the root directory of FLAML, i.e., the directory that contains the setup.py file",
)
def test_config_constraints_joint_search_ignores_unselected_learners():
    """The joint search only uses the constraints of the learners in estimator_list."""
    from test.spark.mylearner import UnselectedConstrainedLGBM

    from sklearn.datasets import make_classification

    automl_experiment = AutoML()
    automl_experiment.add_learner(learner_name="unselected", learner_class=UnselectedConstrainedLGBM)
    X_train, y_train = make_classification(n_samples=300, n_features=5, random_state=0)
    automl_experiment.fit(
        X_train=X_train,
        y_train=y_train,
        task="classification",
        estimator_list=["lgbm", "rf"],
        max_iter=4,
        n_concurrent_trials=2,
        use_spark=True,
        n_jobs=1,
    )
    assert automl_experiment.best_estimator in ("lgbm", "rf")


if __name__ == "__main__":
    test_parallel_xgboost_and_pickle()
    # test_parallel_xgboost_others()
    # # test_large_dataset()
    # if skip_my_learner:
    #     print("please run pytest in the root directory of FLAML, i.e., the directory that contains the setup.py file")
    # else:
    #     test_custom_learner()
