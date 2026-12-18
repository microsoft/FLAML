import platform
import sys
import unittest
from datetime import datetime
from fractions import Fraction
from test._artifact_paths import artifact_path
from test.conftest import evaluate_cv_folds_with_underlying_model

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
)

from flaml import AutoML, tune
from flaml.automl.model import LGBMEstimator, LRL2Classifier

if sys.version_info >= (3, 11):
    skip_py311 = True
else:
    skip_py311 = False


class MyLargeLGBM(LGBMEstimator):
    @classmethod
    def search_space(cls, **params):
        return {
            "n_estimators": {
                "domain": tune.lograndint(lower=4, upper=32768),
                "init_value": 32768,
                "low_cost_init_value": 4,
            },
            "num_leaves": {
                "domain": tune.lograndint(lower=4, upper=32768),
                "init_value": 32768,
                "low_cost_init_value": 4,
            },
        }


class TestClassification(unittest.TestCase):
    @pytest.mark.skipif(
        sys.platform == "win32" and platform.machine() == "ARM64",
        reason="catboost is not available on win-arm64 machine",
    )
    def test_preprocess(self):
        automl = AutoML()
        X = pd.DataFrame(
            {
                "f1": [1, -2, 3, -4, 5, -6, -7, 8, -9, -10, -11, -12, -13, -14],
                "f2": [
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
                "f3": [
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
                "f4": [
                    True,
                    True,
                    False,
                    True,
                    True,
                    False,
                    False,
                    False,
                    True,
                    True,
                    False,
                    False,
                    True,
                    True,
                ],
            }
        )
        y = pd.Series([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

        automl = AutoML()
        automl_settings = {
            "time_budget": 3,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["xgboost", "catboost", "kneighbor"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "accuracy",
            "log_training_metric": True,
            # "verbose": 4,
            "ensemble": True,
        }
        automl.fit(X, y, **automl_settings)
        del automl

        automl = AutoML()
        automl_settings = {
            "time_budget": 6,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["catboost", "lrl2"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "accuracy",
            "log_training_metric": True,
            # "verbose": 4,
            "ensemble": True,
        }
        automl.fit(X, y, **automl_settings)
        print(automl.feature_names_in_)
        print(automl.feature_importances_)
        del automl

        automl = AutoML()
        try:
            import ray

            n_concurrent_trials = 2
        except ImportError:
            n_concurrent_trials = 1
        automl_settings = {
            "time_budget": 2,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["lrl2", "kneighbor"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "accuracy",
            "log_training_metric": True,
            "verbose": 4,
            "ensemble": True,
            "n_concurrent_trials": n_concurrent_trials,
        }
        automl.fit(X, y, **automl_settings)
        del automl

        automl = AutoML()
        automl_settings = {
            "time_budget": 3,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["lgbm", "catboost", "kneighbor"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "accuracy",
            "log_training_metric": True,
            # "verbose": 4,
            "ensemble": True,
        }
        automl_settings["keep_search_state"] = True
        automl.fit(X, y, **automl_settings)
        X, y = automl._X_train_all, automl._y_train_all
        del automl

        automl = AutoML()
        automl_settings = {
            "time_budget": 3,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["kneighbor"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "accuracy",
            "log_training_metric": True,
            # "verbose": 4,
            "ensemble": True,
            "skip_transform": True,
        }
        automl.fit(X, y, **automl_settings)
        del automl

        automl = AutoML()
        automl_settings = {
            "time_budget": 3,
            "task": "classification",
            "n_jobs": 1,
            "estimator_list": ["kneighbor"],
            "eval_method": "cv",
            "n_splits": 3,
            "metric": "roc_auc_weighted",
            "log_training_metric": True,
            # "verbose": 4,
            "ensemble": True,
            "skip_transform": True,
        }
        automl.fit(X, y, **automl_settings)
        del automl

    def test_histgb_ensemble(self):
        X, y = load_breast_cancer(return_X_y=True)
        automl = AutoML()
        automl.fit(
            X,
            y,
            max_iter=2,
            task="classification",
            n_jobs=1,
            estimator_list=["histgb"],
            eval_method="cv",
            n_splits=3,
            metric="accuracy",
            log_training_metric=True,
            ensemble=True,
            mlflow_logging=False,
        )
        assert len(automl.predict(X)) == len(y)

    def test_binary(self):
        automl_experiment = AutoML()
        automl_settings = {
            "time_budget": 1,
            "task": "binary",
            "log_file_name": "test/breast_cancer.log",
            "log_training_metric": True,
            "n_jobs": 1,
            "model_history": True,
        }
        X_train, y_train = load_breast_cancer(return_X_y=True)
        automl_experiment.fit(X_train=X_train, y_train=y_train, **automl_settings)
        _ = automl_experiment.predict(X_train)

    def test_datetime_columns(self):
        automl_experiment = AutoML()
        automl_settings = {
            "time_budget": 2,
            "log_file_name": "test/datetime_columns.log",
            "log_training_metric": True,
            "n_jobs": 1,
            "model_history": True,
        }
        fake_df = pd.DataFrame(
            {
                "A": [
                    datetime(1900, 2, 3),
                    datetime(1900, 3, 4),
                    datetime(1900, 3, 4),
                    datetime(1900, 3, 4),
                    datetime(1900, 7, 2),
                    datetime(1900, 8, 9),
                ],
                "B": [
                    datetime(1900, 1, 1),
                    datetime(1900, 1, 1),
                    datetime(1900, 1, 1),
                    datetime(1900, 1, 1),
                    datetime(1900, 1, 1),
                    datetime(1900, 1, 1),
                ],
                "year_A": [
                    datetime(1900, 1, 2),
                    datetime(1900, 8, 1),
                    datetime(1900, 1, 4),
                    datetime(1900, 6, 1),
                    datetime(1900, 1, 5),
                    datetime(1900, 4, 1),
                ],
            }
        )
        y = np.array([0, 1, 0, 1, 0, 0])
        automl_experiment.fit(X_train=fake_df, y_train=y, **automl_settings)
        _ = automl_experiment.predict(fake_df)

    def test_sparse_matrix_xgboost(self):
        automl = AutoML()
        automl_settings = {
            "time_budget": 3,
            "metric": "ap",
            "task": "classification",
            "log_file_name": artifact_path(__file__, "test/sparse_classification.log"),
            "estimator_list": ["xgboost"],
            "log_type": "all",
            "n_jobs": 1,
        }
        X_train = scipy.sparse.eye(900000)
        y_train = np.random.randint(2, size=900000)
        import xgboost as xgb

        callback = xgb.callback.TrainingCallback()
        automl.fit(X_train=X_train, y_train=y_train, callbacks=[callback], **automl_settings)
        print(automl.predict(X_train))
        print(automl.model)
        print(automl.config_history)
        print(automl.best_model_for_estimator("xgboost"))
        print(automl.best_iteration)
        print(automl.best_estimator)

        # test an old version of xgboost
        import subprocess
        import sys

        current_xgboost_version = xgb.__version__
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost==1.3.3", "--user"])
        except subprocess.CalledProcessError:
            return
        automl = AutoML()
        automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
        print(automl.feature_names_in_)
        print(automl.feature_importances_)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-U", f"xgboost=={current_xgboost_version}", "--user"]
        )

    def test_ray_classification(self):
        X, y = load_breast_cancer(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

        automl = AutoML()
        try:
            automl.fit(
                X_train,
                y_train,
                X_val=X_test,
                y_val=y_test,
                time_budget=10,
                task="classification",
                use_ray=True,
            )
            automl.fit(
                X_train,
                y_train,
                X_val=X_test,
                y_val=y_test,
                time_budget=10,
                task="classification",
                n_concurrent_trials=2,
                ensemble=True,
            )
        except ImportError:
            return

    def test_parallel_xgboost(self, hpo_method=None):
        automl_experiment = AutoML()
        automl_settings = {
            "time_budget": 10,
            "metric": "ap",
            "task": "classification",
            "log_file_name": artifact_path(__file__, "test/sparse_classification.log"),
            "estimator_list": ["xgboost"],
            "log_type": "all",
            "n_jobs": 1,
            "n_concurrent_trials": 2,
            "hpo_method": hpo_method,
        }
        X_train = scipy.sparse.eye(900000)
        y_train = np.random.randint(2, size=900000)
        try:
            import ray

            X_train_ref = ray.put(X_train)
            automl_experiment.fit(X_train=X_train_ref, y_train=y_train, **automl_settings)
            print(automl_experiment.predict(X_train))
            print(automl_experiment.model)
            print(automl_experiment.config_history)
            print(automl_experiment.best_model_for_estimator("xgboost"))
            print(automl_experiment.best_iteration)
            print(automl_experiment.best_estimator)
        except ImportError:
            return

    def test_parallel_xgboost_others(self):
        # use random search as the hpo_method
        self.test_parallel_xgboost(hpo_method="random")

    def test_random_skip_oom(self):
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
        }
        X_train = scipy.sparse.eye(900000)
        y_train = np.random.randint(2, size=900000)

        try:
            automl_experiment.fit(X_train=X_train, y_train=y_train, **automl_settings)
            print(automl_experiment.predict(X_train))
            print(automl_experiment.model)
            print(automl_experiment.config_history)
            print(automl_experiment.best_model_for_estimator("large_lgbm"))
            print(automl_experiment.best_iteration)
            print(automl_experiment.best_estimator)
        except ImportError:
            print("skipping concurrency test as ray is not installed")
            return

    def test_sparse_matrix_lr(self):
        automl_experiment = AutoML()
        automl_settings = {
            "time_budget": 3,
            "metric": "f1",
            "task": "classification",
            "log_file_name": artifact_path(__file__, "test/sparse_classification.log"),
            "estimator_list": ["lrl1", "lrl2"],
            "log_type": "all",
            "n_jobs": 1,
        }
        X_train = scipy.sparse.random(3000, 3000, density=0.1)
        y_train = np.random.randint(2, size=3000)
        automl_experiment.fit(X_train=X_train, y_train=y_train, train_time_limit=1, **automl_settings)
        automl_settings["time_budget"] = 5
        automl_experiment.fit(X_train=X_train, y_train=y_train, **automl_settings)
        print(automl_experiment.predict(X_train))
        print(automl_experiment.model)
        print(automl_experiment.config_history)
        print(automl_experiment.best_model_for_estimator("lrl2"))
        print(automl_experiment.best_iteration)
        print(automl_experiment.best_estimator)


@pytest.fixture
def unlimited_lrl2(estimator, monkeypatch):
    if estimator == "lrl2":
        # A memory limit can replace logistic regression with a dummy classifier on only some CV folds.
        monkeypatch.setattr(LRL2Classifier, "limit_resource", False)


@pytest.mark.usefixtures("unlimited_lrl2")
@pytest.mark.parametrize("estimator", ["lrl1", "lrl2", "custom_lr"])
@pytest.mark.parametrize("tune_alpha", [False, True])
def test_logistic_regression_custom_alpha(estimator, tune_alpha):
    from flaml.automl.model import _SKLEARN_RELEASE, LRL1Classifier

    if _SKLEARN_RELEASE < (1, 10):
        pytest.skip("LogisticRegression added alpha in scikit-learn 1.10")
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    if estimator == "custom_lr":

        class CustomLR(LRL1Classifier):
            pass

        automl.add_learner(estimator, CustomLR)
    alpha = tune.uniform(0.1, 0.5) if tune_alpha else 0.25
    custom_hp = {"alpha": {"domain": alpha}}
    if estimator == "custom_lr":
        custom_hp.update(penalty={"domain": "l2"}, l1_ratio={"domain": tune.uniform(0.0, 1.0)})
    automl.fit(
        X_train=X,
        y_train=y,
        task="classification",
        estimator_list=[estimator],
        custom_hp={estimator: custom_hp},
        max_iter=2,
        eval_method="holdout",
        mlflow_logging=False,
        n_jobs=1,
    )
    assert "C" not in automl.search_space
    assert "C" not in automl.best_config
    assert automl.model.estimator.alpha == automl.best_config["alpha"]
    if estimator == "custom_lr":
        assert "l1_ratio" not in automl.search_space
        assert "l1_ratio" not in automl.best_config
        assert automl.model.estimator.l1_ratio == 0.0
    if tune_alpha:
        assert 0.1 <= automl.best_config["alpha"] <= 0.5
        assert automl.modelcount == 2
    else:
        assert automl.best_config["alpha"] == alpha
        assert automl.modelcount == 1


@pytest.mark.parametrize(
    "point, max_iter, expected",
    [
        ({}, 1, 0.2),
        ({"C": 4.0}, 1, 0.25),
        ({"C": 4.0, "alpha": 0.4}, 1, 0.4),
        ({"C": "deprecated", "alpha": 0.4}, 2, 0.4),
        ({"C": Fraction(5, 2)}, 2, 0.4),
        ({"alpha": 0.0}, 1, 0.0),
        ({"alpha": 0.8}, 1, 0.8),
        ({"alpha": 0.8}, 2, 0.2),
    ],
)
def test_logistic_regression_alpha_starting_point(monkeypatch, point, max_iter, expected):
    import flaml.automl.model as model_module
    from flaml.automl.state import SearchState
    from flaml.automl.task.factory import task_factory

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", (1, 10))
    state = SearchState(
        LRL2Classifier,
        data=np.zeros((10, 2)),
        task=task_factory("binary"),
        custom_hp={"alpha": {"domain": tune.uniform(0.1, 0.5), "low_cost_init_value": 0.2}},
        starting_point=point,
        max_iter=max_iter,
        budget=-1,
    )
    assert state.init_config == [{"alpha": expected}]


@pytest.mark.parametrize(
    "start, expected_c",
    [({"alpha": 0.25}, 4.0), ({"alpha": 0.0}, 32768.0), ({"alpha": 1e-6}, 32768.0), ({"C": np.inf}, 32768.0)],
)
def test_logistic_regression_bounded_strength(start, expected_c):
    from flaml.automl.model import _SKLEARN_RELEASE

    if _SKLEARN_RELEASE < (1, 10):
        pytest.skip("LogisticRegression added alpha in scikit-learn 1.10")
    original = start.copy()
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    automl.fit(
        X_train=X,
        y_train=y,
        task="classification",
        estimator_list=["lrl1"],
        starting_points={"lrl1": start},
        max_iter=2,
        mlflow_logging=False,
    )
    assert automl.config_history[0][1]["C"] == pytest.approx(expected_c)
    assert automl.model.estimator.alpha == pytest.approx(1 / automl.best_config["C"])
    assert start == original


@pytest.mark.parametrize(
    "domain, maximum",
    [
        (tune.loguniform(1.0, 2.0), 2.0),
        (tune.randint(1, 5), 4),
        (tune.qrandint(3, 8, 3), 6),
        (tune.choice([3, 1]), 3),
        (tune.choice([1.0, np.inf]), np.inf),
        (tune.choice(["deprecated", 2.0]), 2.0),
        ("deprecated", "deprecated"),
        (Fraction(5, 2), Fraction(5, 2)),
        (5.0, 5.0),
        (np.inf, np.inf),
    ],
)
def test_logistic_regression_custom_c_bound(monkeypatch, domain, maximum):
    import flaml.automl.model as model_module
    from flaml.automl.state import SearchState
    from flaml.automl.task.factory import task_factory

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", (1, 10))
    state = SearchState(
        LRL2Classifier,
        data=np.zeros((10, 2)),
        task=task_factory("binary"),
        custom_hp={"C": {"domain": domain}},
        starting_point=[{"alpha": 0.0}, {"C": np.inf}],
        max_iter=3,
        budget=-1,
    )
    assert state.init_config == [{"C": maximum}, {"C": maximum}]


def test_logistic_regression_native_c_choice(monkeypatch):
    import flaml.automl.model as model_module
    from flaml.automl.state import SearchState
    from flaml.automl.task.factory import task_factory

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", (1, 10))
    state = SearchState(
        LRL2Classifier,
        data=np.zeros((10, 2)),
        task=task_factory("binary"),
        custom_hp={"C": {"domain": tune.choice(["deprecated", 2.0]), "init_value": 2.0}},
        starting_point={"C": "deprecated"},
        max_iter=2,
        budget=-1,
    )
    assert state.init_config == [{"C": "deprecated"}]


@pytest.mark.parametrize("target, point", [("C", {"alpha": 1 / 49}), ("alpha", {"C": 1 / 49})])
@pytest.mark.parametrize("domain", [tune.randint(1, 100), tune.choice([3, 49, 99]), tune.uniform(1.0, 49.0), 49.0])
def test_logistic_regression_reciprocal_round_trip(monkeypatch, target, point, domain):
    import flaml.automl.model as model_module
    from flaml.automl.state import SearchState
    from flaml.automl.task.factory import task_factory

    monkeypatch.setattr(model_module, "_SKLEARN_RELEASE", (1, 10))
    state = SearchState(
        LRL2Classifier,
        data=np.zeros((10, 2)),
        task=task_factory("binary"),
        custom_hp={target: {"domain": domain, "init_value": 3}},
        starting_point=point,
        max_iter=2,
        budget=-1,
    )
    assert state.init_config == [{target: 49}]


@pytest.mark.parametrize("max_iter", [1, 2])
def test_logistic_regression_one_shot_optuna_overrides(monkeypatch, max_iter, tmp_path):
    import pickle

    from flaml.automl.model import _SKLEARN_RELEASE

    pytest.importorskip("optuna")
    if _SKLEARN_RELEASE < (1, 8):
        pytest.skip("Logistic override normalization requires scikit-learn 1.8+")
    search = AutoML._search

    def search_without_retrain(self):
        # Autologging without a parent run disables the one-shot retrain shortcut.
        self._state.retrain_final = False
        search(self)

    monkeypatch.setattr(AutoML, "_search", search_without_retrain)
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    automl.fit(
        X_train=X,
        y_train=y,
        task="classification",
        estimator_list=["lrl1", "lrl2"],
        learner_selector="roundrobin",
        starting_points={name: {"C": 4.0, "solver": "saga"} for name in ("lrl1", "lrl2")},
        max_iter=max_iter,
        hpo_method="optuna",
        mlflow_logging=False,
    )
    assert automl.best_config["C"] == 4.0
    assert automl.best_config["solver"] == automl.model.estimator.solver == "saga"
    path = tmp_path / "logistic.pkl"
    automl.pickle(str(path))
    with path.open("rb") as stream:
        restored = pickle.load(stream)
    np.testing.assert_array_equal(restored.predict(X), automl.predict(X))


@pytest.mark.parametrize("tune_tol", [False, True])
def test_logistic_optuna_fixed_alpha(tune_tol):
    from flaml.automl.model import _SKLEARN_RELEASE

    pytest.importorskip("optuna")
    if _SKLEARN_RELEASE < (1, 10):
        pytest.skip("LogisticRegression added alpha in scikit-learn 1.10")
    hp = {"alpha": {"domain": 0.25}}
    if tune_tol:
        hp["tol"] = {"domain": tune.loguniform(1e-5, 1e-3)}
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    automl.fit(
        X, y, estimator_list=["lrl1"], custom_hp={"lrl1": hp}, max_iter=2, hpo_method="optuna", mlflow_logging=False
    )
    assert automl.best_config["alpha"] == automl.model.estimator.alpha == 0.25
    assert automl.modelcount == (2 if tune_tol else 1)
    if tune_tol:
        assert 1e-5 <= automl.best_config["tol"] <= 1e-3


def test_logistic_optuna_records_seed_coordinates():
    pytest.importorskip("optuna")
    from flaml.automl.automl import _logistic_optuna_search
    from flaml.tune.searcher.suggestion import OptunaSearch

    seed = {"alpha": 0.25, "solver": "saga", "l1_ratio": None}
    space = {"alpha": tune.uniform(0.1, 0.5), "l1_ratio": tune.uniform(0.0, 1.0)}
    search = _logistic_optuna_search(OptunaSearch, space, [seed])
    assert search.suggest("first") == seed
    search.on_trial_complete("first", result={"val_loss": 0.2})
    assert search._ot_study.trials[0].params == {"alpha": 0.25}
    second = search.suggest("second")
    assert "solver" not in second
    assert 0.0 <= second["l1_ratio"] <= 1.0


def test_estimator_cost_after_fixed_learner_removal():
    from types import SimpleNamespace

    automl = AutoML()
    automl.estimator_list = ["lrl1", "rf", "lrl2"]
    automl._learner_selector = "sample"
    automl._eci = [0.5, 3.0, 1.0]
    automl._search_states = {name: SimpleNamespace(sample_size=None) for name in automl.estimator_list}
    assert automl._select_estimator(["rf", "lrl2"]) == "lrl2"


def test_logistic_optuna_retry_uses_next_seed(monkeypatch):
    from flaml.automl.model import _SKLEARN_RELEASE

    pytest.importorskip("optuna")
    if _SKLEARN_RELEASE < (1, 8):
        pytest.skip("Logistic override normalization requires scikit-learn 1.8+")

    class CustomLR(LRL2Classifier):
        def __init__(self, n_jobs, **kwargs):
            super().__init__(n_jobs=n_jobs, **kwargs)

        def config2params(self, config):
            return super().config2params({"solver": "saga", **config})

    run = tune.run
    strengths = []

    def fail_first_trial(*args, **kwargs):
        analysis = run(*args, **kwargs)
        trial = analysis.trials[-1]
        strengths.append((trial.config["C"], trial.config.get("solver")))
        if len(strengths) == 1:
            trial.set_status("ERROR")
        return analysis

    monkeypatch.setattr(tune, "run", fail_first_trial)
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    automl.add_learner("custom_lr", CustomLR)
    automl.fit(
        X,
        y,
        estimator_list=["custom_lr", "lrl1"],
        learner_selector="roundrobin",
        starting_points={"custom_lr": [{"C": 2.0, "solver": "lbfgs"}, {"C": 3.0}]},
        max_iter=2,
        hpo_method="optuna",
        mlflow_logging=False,
    )
    assert strengths == [(2.0, "lbfgs"), (3.0, None)]
    assert automl.model.params["solver"] == "saga"


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize(
    "hp",
    [
        {},
        {"penalty": {"domain": "l2"}},
        {"penalty": {"domain": "elasticnet"}},
        {"penalty": {"domain": "l2"}, "l1_ratio": {"domain": tune.uniform(0.0, 1.0)}},
    ],
)
def test_logistic_regression_single_fit_penalty_override(as_list, hp):
    from flaml.automl.model import _SKLEARN_RELEASE

    if _SKLEARN_RELEASE < (1, 8):
        pytest.skip("The ratio replaces penalty on scikit-learn 1.8+")
    point = {"penalty": "elasticnet", "l1_ratio": 0.3}
    X, y = load_breast_cancer(return_X_y=True)
    automl = AutoML()
    automl.fit(
        X_train=X,
        y_train=y,
        task="classification",
        estimator_list=["lrl1"],
        custom_hp={"lrl1": hp},
        starting_points={"lrl1": [point] if as_list else point},
        max_iter=1,
        mlflow_logging=False,
    )
    assert automl.model.estimator.l1_ratio == automl.best_config["l1_ratio"] == 0.3


@pytest.mark.usefixtures("unlimited_lrl2")
@pytest.mark.parametrize(
    "estimator",
    [
        "catboost",
        "extra_tree",
        "histgb",
        "kneighbor",
        "lgbm",
        "lrl1",
        "lrl2",
        "rf",
        "sgd",
        "svc",
        "xgboost",
        "xgb_limitdepth",
    ],
)
def test_reproducibility_of_classification_models(estimator: str):
    """FLAML finds the best model for a given dataset, which it then provides to users.

    However, there are reported issues where FLAML was providing an incorrect model - see here:
    https://github.com/microsoft/FLAML/issues/1317
    In this test we take the best model which FLAML provided us, and then retrain and test it on the
    same folds, to verify that the result is reproducible.
    """
    if estimator == "catboost" and sys.platform == "win32" and platform.machine() == "ARM64":
        pytest.skip("catboost is not available on win-arm64 machine")
    automl = AutoML()
    automl_settings = {
        "max_iter": 5,
        "time_budget": -1,
        "task": "classification",
        "n_jobs": 1,
        "estimator_list": [estimator],
        "eval_method": "cv",
        "n_splits": 10,
        "metric": "f1",
        "keep_search_state": True,
        "skip_transform": True,
        "featurization": "off",
    }
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    automl.fit(X_train=X, y_train=y, **automl_settings)
    best_model = automl.model
    assert best_model is not None
    config = best_model.get_params()
    val_loss_flaml = automl.best_result["val_loss"]

    # Take the best model, and see if we can reproduce the best result
    reproduced_val_loss, metric_for_logging, train_time, pred_time = automl._state.task.evaluate_model_CV(
        config=config,
        estimator=best_model,
        X_train_all=automl._state.X_train_all,
        y_train_all=automl._state.y_train_all,
        budget=None,
        kf=automl._state.kf,
        eval_metric="f1",
        best_val_loss=None,
        cv_score_agg_func=None,
        log_training_metric=False,
        fit_kwargs=None,
        free_mem_ratio=0,
    )
    assert pytest.approx(val_loss_flaml) == reproduced_val_loss


@pytest.mark.usefixtures("unlimited_lrl2")
@pytest.mark.parametrize(
    "estimator",
    [
        "catboost",
        "extra_tree",
        "histgb",
        "kneighbor",
        "lgbm",
        "lrl1",
        "lrl2",
        "svc",
        "rf",
        "xgboost",
        "xgb_limitdepth",
    ],
)
def test_reproducibility_of_underlying_classification_models(estimator: str):
    """FLAML finds the best model for a given dataset, which it then provides to users.

    However, there are reported issues where FLAML was providing an incorrect model - see here:
    https://github.com/microsoft/FLAML/issues/1317
    FLAML defines FLAMLised models, which wrap around the underlying (SKLearn/XGBoost/CatBoost) model.
    Ideally, FLAMLised models should perform identically to the underlying model, when fitted
    to the same data, with no budget. This verifies that this is the case for classification models.
    In this test we take the best model which FLAML provided us, extract the underlying model,
     before retraining and testing it on the same folds - to verify that the result is reproducible.
    """
    if estimator == "catboost" and sys.platform == "win32" and platform.machine() == "ARM64":
        pytest.skip("catboost is not available on win-arm64 machine")
    automl = AutoML()
    automl_settings = {
        "max_iter": 5,
        "time_budget": -1,
        "task": "classification",
        "n_jobs": 1,
        "estimator_list": [estimator],
        "eval_method": "cv",
        "n_splits": 10,
        "metric": "f1",
        "keep_search_state": True,
        "skip_transform": True,
        "featurization": "off",
    }
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    automl.fit(X_train=X, y_train=y, **automl_settings)
    best_model = automl.model
    assert best_model is not None
    val_loss_flaml = automl.best_result["val_loss"]
    reproduced_val_loss_underlying_model = np.mean(
        evaluate_cv_folds_with_underlying_model(
            automl._state.X_train_all, automl._state.y_train_all, automl._state.kf, best_model.model, "classification"
        )
    )

    assert pytest.approx(val_loss_flaml) == reproduced_val_loss_underlying_model


if __name__ == "__main__":
    test = TestClassification()
    test.test_preprocess()
