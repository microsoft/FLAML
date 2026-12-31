import platform
import sys
import unittest
from test._artifact_paths import artifact_path

import numpy as np
import pytest
from sklearn.datasets import load_iris

from flaml import AutoML, tune
from flaml.automl.model import LGBMEstimator


class TestWarmStart(unittest.TestCase):
    def test_fit_w_freezinghp_starting_point(self, as_frame=True):
        automl = AutoML()
        automl_settings = {
            "time_budget": 1,
            "metric": "accuracy",
            "task": "classification",
            "estimator_list": ["lgbm"],
            "log_file_name": artifact_path(__file__, "test/iris.log"),
            "log_training_metric": True,
            "n_jobs": 1,
            "model_history": True,
        }
        X_train, y_train = load_iris(return_X_y=True, as_frame=as_frame)
        if as_frame:
            # test drop column
            X_train.columns = range(X_train.shape[1])
            X_train[X_train.shape[1]] = np.zeros(len(y_train))
        automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
        automl_val_accuracy = 1.0 - automl.best_loss
        print("Best ML leaner:", automl.best_estimator)
        print("Best hyperparmeter config:", automl.best_config)
        print(f"Best accuracy on validation data: {automl_val_accuracy:.4g}")
        print(f"Training duration of best run: {automl.best_config_train_time:.4g} s")
        # 1. Get starting points from previous experiments.
        starting_points = automl.best_config_per_estimator
        print("starting_points", starting_points)
        print("loss of the starting_points", automl.best_loss_per_estimator)
        starting_point = starting_points["lgbm"]
        hps_to_freeze = ["colsample_bytree", "reg_alpha", "reg_lambda", "log_max_bin"]

        # 2. Constrct a new class:
        # a. write the hps you want to freeze as hps with constant 'domain';
        # b. specify the new search space of the other hps accrodingly.

        class MyPartiallyFreezedLargeLGBM(LGBMEstimator):
            @classmethod
            def search_space(cls, **params):
                # (1) Get the hps in the original search space
                space = LGBMEstimator.search_space(**params)
                # (2) Set up the fixed value from hps from the starting point
                for hp_name in hps_to_freeze:
                    # if an hp is specifed to be freezed, use tine value provided in the starting_point
                    # otherwise use the setting from the original search space
                    if hp_name in starting_point:
                        space[hp_name] = {"domain": starting_point[hp_name]}
                # (3.1) Configure the search space for hps that are in the original search space
                #  but you want to change something, for example the range.
                revised_hps_to_search = {
                    "n_estimators": {
                        "domain": tune.lograndint(lower=10, upper=32768),
                        "init_value": starting_point.get("n_estimators") or space["n_estimators"].get("init_value", 10),
                        "low_cost_init_value": space["n_estimators"].get("low_cost_init_value", 10),
                    },
                    "num_leaves": {
                        "domain": tune.lograndint(lower=10, upper=3276),
                        "init_value": starting_point.get("num_leaves") or space["num_leaves"].get("init_value", 10),
                        "low_cost_init_value": space["num_leaves"].get("low_cost_init_value", 10),
                    },
                    # (3.2) Add a new hp which is not in the original search space
                    "subsample": {
                        "domain": tune.uniform(lower=0.1, upper=1.0),
                        "init_value": 0.1,
                    },
                }
                space.update(revised_hps_to_search)
                return space

        new_estimator_name = "large_lgbm"
        new_automl = AutoML()
        new_automl.add_learner(learner_name=new_estimator_name, learner_class=MyPartiallyFreezedLargeLGBM)

        automl_settings_resume = {
            "time_budget": 3,
            "metric": "accuracy",
            "task": "classification",
            "estimator_list": [new_estimator_name],
            "log_file_name": artifact_path(__file__, "test/iris_resume.log"),
            "log_training_metric": True,
            "n_jobs": 1,
            "model_history": True,
            "log_type": "all",
            "starting_points": {new_estimator_name: starting_point},
        }

        new_automl.fit(X_train=X_train, y_train=y_train, **automl_settings_resume)

        new_automl_val_accuracy = 1.0 - new_automl.best_loss
        print("Best ML leaner:", new_automl.best_estimator)
        print("Best hyperparmeter config:", new_automl.best_config)
        print(f"Best accuracy on validation data: {new_automl_val_accuracy:.4g}")
        print(f"Training duration of best run: {new_automl.best_config_train_time:.4g} s")

    def test_nobudget(self):
        automl = AutoML()
        X_train, y_train = load_iris(return_X_y=True)
        # Restrict to fast-converging estimators. With the full default estimator_list,
        # one of {xgboost, xgb_limitdepth, sgd, catboost} hangs in its zero-shot default
        # fit under busy CI workers (8-way xdist with OpenMP oversubscription), exceeding
        # the 10-minute pytest-timeout. The no-budget code path is still exercised since
        # neither time_budget nor max_iter is set. Mirrors the proven-passing
        # test_defaults::test_nobudget which uses the same subset.
        automl.fit(X_train, y_train, estimator_list=["lgbm", "rf", "extra_tree"])
        print(automl.best_config_per_estimator)

    @pytest.mark.skipif(
        sys.platform == "win32" and platform.machine() == "ARM64", reason="minio is not available on win-arm64 machine"
    )
    def test_FLAML_sample_size_in_starting_points(self):
        from sklearn.datasets import load_wine

        from flaml import AutoML

        # Skip the OpenML download to avoid intermittent CI hangs on the
        # remote dataset fetch; the warm-start logic doesn't depend on
        # dataset size, so load_wine (the historical fallback) suffices.
        X_train, y_train = load_wine(return_X_y=True)

        automl_settings = {
            "time_budget": 3,
            "task": "classification",
        }

        automl1 = AutoML()
        print(len(y_train))
        automl1.fit(X_train, y_train, **automl_settings)
        print("automl1.best_config_per_estimator", automl1.best_config_per_estimator)

        automl_settings["starting_points"] = automl1.best_config_per_estimator
        automl2 = AutoML()
        automl2.fit(X_train, y_train, **automl_settings)

        automl_settings["starting_points"] = {
            "xgboost": {
                "n_estimators": 4,
                "max_leaves": 4,
                "min_child_weight": 0.26208115308159446,
                "learning_rate": 0.25912534572860507,
                "subsample": 0.9266743941610592,
                "colsample_bylevel": 1.0,
                "colsample_bytree": 1.0,
                "reg_alpha": 0.0013933617380144255,
                "reg_lambda": 0.18096917948292954,
                "FLAML_sample_size": 20000,
            },
            "xgb_limitdepth": None,
            "lrl1": None,
        }
        from flaml import tune

        automl_settings["custom_hp"] = {
            "xgboost": {
                "n_estimators": {
                    "domain": tune.choice([10, 20]),
                },
            }
        }
        automl2 = AutoML()
        automl2.fit(X_train, y_train, **automl_settings)

        try:
            import ray

            automl_settings["n_concurrent_trials"] = 2
        except ImportError:
            automl_settings["n_concurrent_trials"] = 1
        # setting different FLAML_sample_size
        automl_settings["starting_points"] = {
            "catboost": {
                "early_stopping_rounds": 10,
                "learning_rate": 0.09999999999999996,
                "n_estimators": 1,
                "FLAML_sample_size": 10000,
            },
            "xgboost": {
                "n_estimators": 4,
                "max_leaves": 4,
                "min_child_weight": 0.26208115308159446,
                "learning_rate": 0.25912534572860507,
                "subsample": 0.9266743941610592,
                "colsample_bylevel": 1.0,
                "colsample_bytree": 1.0,
                "reg_alpha": 0.0013933617380144255,
                "reg_lambda": 0.18096917948292954,
                "FLAML_sample_size": 20000,
            },
            "xgb_limitdepth": None,
            "lrl1": None,
        }
        automl3 = AutoML()
        automl3.fit(X_train, y_train, **automl_settings)

        automl_settings["sample"] = False
        automl4 = AutoML()
        try:
            automl4.fit(
                X_train,
                y_train,
                **automl_settings,
            )
            raise RuntimeError(
                "When sample=False and starting_points contain FLAML_sample_size, AssertionError is expected but not raised."
            )
        except AssertionError:
            pass


@pytest.mark.parametrize(
    "estimator_list, sample_size",
    [
        (["lgbm"], 40000),  # the previous run used more data
        (["rf", "lgbm"], 900),  # rf has no starting point and gets the default min_sample_size of 10000
    ],
)
@pytest.mark.parametrize("as_list", [False, True])
def test_starting_point_sample_size_does_not_leak_validation_data(estimator_list, sample_size, as_list):
    rng = np.random.RandomState(0)
    X = np.column_stack([np.arange(1000), rng.rand(1000, 3)])
    y = rng.randint(0, 2, 1000)
    overlaps = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args):
        overlaps.append(len(np.intersect1d(np.asarray(X_val)[:, 0], np.asarray(X_train)[:, 0])))
        return np.mean(estimator.predict(X_val) != y_val), {}

    point = {"n_estimators": 4, "num_leaves": 4, "FLAML_sample_size": sample_size}
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        eval_method="holdout",
        estimator_list=estimator_list,
        starting_points={"lgbm": [point] if as_list else point},
        max_iter=4,
        n_jobs=1,
        verbose=0,
    )
    assert overlaps and not any(overlaps)
    assert automl._search_states[automl.best_estimator].best_config["FLAML_sample_size"] == 900


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("split_type", ["stratified", "group"])
def test_starting_point_sample_size_does_not_subsample_cv(split_type, as_list):
    rng = np.random.RandomState(0)
    X = rng.rand(400, 3)
    y = np.tile([0, 1], 200)
    rows = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args):
        rows.append(len(X_train) + len(X_val))
        return np.mean(estimator.predict(X_val) != y_val), {}

    point = {"n_estimators": 4, "num_leaves": 4, "FLAML_sample_size": 100}
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        eval_method="cv",
        n_splits=3,
        split_type=split_type,
        groups=np.repeat(np.arange(40), 10) if split_type == "group" else None,
        estimator_list=["lgbm"],
        starting_points={"lgbm": [point] if as_list else point},
        max_iter=3,
        n_jobs=1,
        verbose=0,
    )
    assert set(rows) == {400}
    assert automl.resource_attr is None


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
def test_starting_point_sample_size_does_not_subsample_ranking(eval_method):
    rng = np.random.RandomState(0)
    automl = AutoML()
    automl.fit(
        rng.rand(400, 3),
        rng.randint(0, 3, 400),
        task="rank",
        groups=np.repeat(np.arange(40), 10),
        eval_method=eval_method,
        n_splits=3,
        estimator_list=["lgbm"],
        starting_points={"lgbm": {"n_estimators": 4, "num_leaves": 4, "FLAML_sample_size": 100}},
        max_iter=3,
        n_jobs=1,
        verbose=0,
    )
    assert np.isfinite(automl.best_loss)
    assert automl.resource_attr is None


@pytest.mark.parametrize("min_resource, first", [(2, 2), (100, 100), (400, 100)])
def test_first_trial_resource_is_within_max_resource(min_resource, first):
    resources = []

    def evaluate(config):
        resources.append(config["rows"])
        return {"loss": config["x"]}

    tune.run(
        evaluate,
        config={"x": tune.uniform(0, 1)},
        metric="loss",
        mode="min",
        resource_attr="rows",
        min_resource=min_resource,
        max_resource=100,
        num_samples=8,
        use_ray=False,
        verbose=0,
    )
    assert resources[0] == first
    assert max(resources) <= 100


if __name__ == "__main__":
    unittest.main()
