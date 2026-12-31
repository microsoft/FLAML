"""The final model has the size of the model that was evaluated when a limit stopped the training."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss

from flaml import AutoML, tune
from flaml.automl.model import LGBMEstimator, XGBoostResourceLimit, XGBoostSklearnEstimator
from flaml.automl.state import SearchState
from flaml.automl.training_log import training_log_reader

MANY = 5000  # far more trees than fit into the time limit


def n_trees(estimator):
    model = estimator.estimator
    booster = model.booster_ if hasattr(model, "booster_") else model.get_booster()
    return booster.current_iteration() if hasattr(booster, "current_iteration") else booster.num_boosted_rounds()


def fit(learner, n_estimators, init_value=None, **settings):
    if learner == "lgbm":
        pytest.importorskip("lightgbm")
    else:
        pytest.importorskip("xgboost", minversion="2.0")
    evaluated = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args, **kwargs):
        loss = log_loss(y_val, estimator.predict_proba(X_val), labels=labels)
        evaluated.append(n_trees(estimator))
        return loss, {"loss": loss}

    X, y = make_classification(1500, 20, n_informative=6, flip_y=0.2, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=[learner],
        custom_hp={learner: {"n_estimators": {"domain": n_estimators, "init_value": init_value or n_estimators}}},
        time_budget=-1,
        n_jobs=1,
        verbose=0,
        **settings,
    )
    return automl, evaluated


@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_retrain_with_evaluated_iterations_holdout(learner):
    automl, evaluated = fit(learner, MANY, eval_method="holdout", max_iter=2, train_time_limit=0.2)
    assert max(evaluated) < MANY
    assert n_trees(automl.model) in evaluated
    assert automl.best_config["n_estimators"] == MANY  # as the search chose it


@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_retrain_with_evaluated_iterations_cv(learner):
    automl, evaluated = fit(learner, MANY, eval_method="cv", n_splits=3, max_iter=2, train_time_limit=0.6)
    assert max(evaluated) < MANY
    trials = [round(np.mean(evaluated[i : i + 3])) for i in range(0, len(evaluated), 3)]
    assert n_trees(automl.model) in trials
    assert automl.best_config["n_estimators"] == MANY


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_iterations_unchanged_without_limit(learner, eval_method):
    automl, evaluated = fit(learner, 7, eval_method=eval_method, max_iter=2)
    assert set(evaluated) == {7}
    assert n_trees(automl.model) == automl.best_config["n_estimators"] == 7


@pytest.mark.parametrize("domain", [MANY, tune.choice([2000, MANY])], ids=["fixed", "choice"])
@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_config_keeps_the_choice_when_limited(learner, domain):
    settings = {"init_value": MANY, "eval_method": "holdout", "max_iter": 2, "keep_search_state": True}
    automl, evaluated = fit(learner, domain, train_time_limit=0.2, **settings)
    assert max(evaluated) < 2000
    start = {**automl.best_config, "learning_rate": 0.037}
    warm, _ = fit(learner, domain, train_time_limit=0.2, starting_points={learner: start}, **settings)
    assert warm._search_states[learner].init_config[0] == start


@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_limited_config_is_a_valid_starting_point(learner):
    pytest.importorskip("lightgbm" if learner == "lgbm" else "xgboost")
    X, y = make_classification(300, 5, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=[learner],
        eval_method="holdout",
        max_iter=2,
        time_budget=-1,
        free_mem_ratio=1,  # the memory limit stops the training after one iteration
        keep_search_state=True,
        verbose=0,
    )
    state = automl._search_states[learner]
    assert automl.best_config["n_estimators"] == state.search_space["n_estimators"].lower
    assert state.valid_starting_point(
        automl.best_config, {name: {"domain": domain} for name, domain in state.search_space.items()}
    )


def test_retrain_below_the_search_range():
    settings = {"init_value": 3000, "eval_method": "holdout", "max_iter": 2}
    automl, evaluated = fit("lgbm", tune.randint(3000, 6000), train_time_limit=0.1, **settings)
    assert max(evaluated) < 3000
    assert n_trees(automl.model) in evaluated
    assert automl.best_config["n_estimators"] == 3000  # stays in the range, to be a valid starting point


def test_log_has_the_evaluated_iterations(tmp_path):
    log = str(tmp_path / "limited.log")
    automl, evaluated = fit(
        "lgbm", MANY, eval_method="holdout", max_iter=2, train_time_limit=0.2, log_file_name=log, log_type="all"
    )
    with training_log_reader(log) as reader:
        logged = [record.config["n_estimators"] for record in reader.records()]
    assert logged == evaluated
    X, y = make_classification(1500, 20, n_informative=6, flip_y=0.2, random_state=0)
    retrained = AutoML()
    retrained.retrain_from_log(log, X_train=X, y_train=y, task="classification", train_full=True)
    assert n_trees(retrained.model) == n_trees(automl.model)


@pytest.mark.parametrize("retrain_full", [True, False])
def test_ensemble_has_the_evaluated_iterations(retrain_full):
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost", minversion="2.0")
    X, y = make_classification(1500, 20, n_informative=6, flip_y=0.2, random_state=0)
    learners = ["lgbm", "xgboost"]
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=learners,
        custom_hp={name: {"n_estimators": {"domain": MANY, "init_value": MANY}} for name in learners},
        eval_method="holdout",
        max_iter=4,
        train_time_limit=0.2,
        time_budget=-1,
        learner_selector="roundrobin",  # try both learners, for the ensemble
        ensemble=True,
        retrain_full=retrain_full,
        n_jobs=1,
        verbose=0,
    )
    stacked = automl.model.estimators_
    assert len(stacked) == 2
    assert all(n_trees(estimator) < MANY for estimator in stacked)
    if not retrain_full:
        # the final estimator is the best learner, else it's sklearn's default
        assert n_trees(automl.model.final_estimator_) < MANY


def limit_folds(base, limited_folds):
    limited = iter(limited_folds * 2)  # for the folds of both trials; the retraining isn't limited

    class LimitedFolds(base):
        def _callbacks(self, start_time, deadline, free_mem_ratio):
            if start_time and next(limited, False):
                deadline = start_time  # stops after the first iteration
            return super()._callbacks(start_time, deadline, free_mem_ratio)

    return LimitedFolds


@pytest.mark.parametrize("domain", [4, tune.randint(4, 5)], ids=["fixed", "range"])
@pytest.mark.parametrize("limited_folds", [(True, True, False), (False, True, True), (True, False, True)])
def test_cv_iterations_do_not_depend_on_the_fold_order(limited_folds, domain):
    pytest.importorskip("lightgbm")
    X, y = make_classification(300, 5, random_state=0)
    automl = AutoML()
    automl.add_learner("limited", limit_folds(LGBMEstimator, limited_folds))
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["limited"],
        custom_hp={"limited": {"n_estimators": {"domain": domain, "init_value": 4}}},
        eval_method="cv",
        n_splits=3,
        max_iter=2,
        time_budget=-1,
        verbose=0,
    )
    assert n_trees(automl.model) == 2  # the average of 1, 1 and 4
    assert automl.best_config["n_estimators"] == 4


@pytest.mark.parametrize("base", [LGBMEstimator, XGBoostSklearnEstimator])
def test_cv_iterations_with_early_stopping_of_the_user(base):
    if base is LGBMEstimator:
        lightgbm = pytest.importorskip("lightgbm")

        def stop(env):
            if env.iteration == 2:
                raise lightgbm.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

    else:
        xgboost = pytest.importorskip("xgboost", minversion="2.0")

        class Stop(xgboost.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                return epoch == 2

        stop = Stop()

    X, y = make_classification(300, 5, random_state=0)
    automl = AutoML()
    automl.add_learner("limited", limit_folds(base, (True, False, False)))
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["limited"],
        custom_hp={"limited": {"n_estimators": {"domain": 100, "init_value": 100}}},
        eval_method="cv",
        n_splits=3,
        max_iter=2,
        time_budget=-1,
        verbose=0,
        callbacks=[stop],
    )
    assert n_trees(automl.model) == 2  # the average of 1, 3 and 3


@pytest.mark.parametrize("base", [LGBMEstimator, XGBoostSklearnEstimator])
def test_learner_without_callbacks(base):
    pytest.importorskip("lightgbm" if base is LGBMEstimator else "xgboost")

    class NoCallbacks(base):
        def _callbacks(self, start_time, deadline, free_mem_ratio):
            return []

    X, y = make_classification(300, 5, random_state=0)
    estimator = NoCallbacks(task="binary", n_estimators=3, max_leaves=4)
    estimator.fit(X, y)
    assert n_trees(estimator) == 3


@pytest.mark.parametrize("limited", [False, True])
def test_xgboost_counts_the_trees_that_predict(limited):
    xgboost = pytest.importorskip("xgboost", minversion="2.0")

    class ThreeIterations(XGBoostResourceLimit):
        def check_resource_limits(self, current_time, current_iteration, mllib):
            return current_iteration < 2

    class Limited(XGBoostSklearnEstimator):
        def _callbacks(self, start_time, deadline, free_mem_ratio):
            if limited:
                return [ThreeIterations(start_time, deadline, free_mem_ratio)]
            return super()._callbacks(start_time, deadline, free_mem_ratio)

    X, y = make_classification(300, 5, random_state=0)
    estimator = Limited(task="binary", n_estimators=50, max_leaves=4)
    # with the wrong labels, the first iteration is the best one
    estimator.fit(X, y, eval_set=[(X, 1 - y)], callbacks=[xgboost.callback.EarlyStopping(rounds=5)])
    assert n_trees(estimator) == (3 if limited else 6)
    assert estimator.trained_iter == 1
    assert estimator.limited_iter == (1 if limited else None)


@pytest.mark.parametrize("limited_folds, expected", [((False, False, False), 4), ((True, False, False), 3)])
def test_cv_with_xgboost_without_num_boosted_rounds(monkeypatch, limited_folds, expected):
    xgboost = pytest.importorskip("xgboost", minversion="2.0")
    monkeypatch.delattr(xgboost.Booster, "num_boosted_rounds")  # as in XGBoost 1.3
    X, y = make_classification(300, 5, random_state=0)
    automl = AutoML()
    automl.add_learner("limited", limit_folds(XGBoostSklearnEstimator, limited_folds))
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["limited"],
        custom_hp={"limited": {"n_estimators": {"domain": 4, "init_value": 4}}},
        eval_method="cv",
        n_splits=3,
        max_iter=2,
        time_budget=-1,
        verbose=0,
    )
    assert len(automl.model.estimator.get_booster().get_dump()) == expected


def test_retrain_in_budget_when_only_the_evaluated_iterations_differ(monkeypatch):
    lightgbm = pytest.importorskip("lightgbm")
    trials = [(1, 0.4), (2, 0.5), (3, 0.2), (2, 0.3)]  # the trees and the loss: the first and the third are the best
    n_trials = 0
    retrained = []

    class Limited(LGBMEstimator):
        @classmethod
        def search_space(cls, data_size, task, **params):
            return {"n_estimators": {"domain": tune.randint(4, 100), "init_value": 4}}

        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
            self.on_full_data = len(X_train) == 300
            if self.on_full_data:
                retrained.append(self.params["n_estimators"])
            return super().fit(X_train, y_train, budget, free_mem_ratio, **kwargs)

        def _callbacks(self, start_time, deadline, free_mem_ratio):
            def stop(env):
                if not self.on_full_data and env.iteration + 1 == trials[n_trials][0]:
                    self.limited_iter = env.iteration + 1
                    raise lightgbm.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

            return [stop]

    def metric(*args, **kwargs):
        nonlocal n_trials
        loss = trials[n_trials][1]
        n_trials += 1
        return loss, {"loss": loss}

    update = SearchState.update

    # With these times, there is only time left for a trial or a retraining: it retrains after a trial that isn't better.
    def update_with_long_trial(self, *args, **kwargs):
        update(self, *args, **kwargs)
        self.time2eval_best = 400

    monkeypatch.setattr(SearchState, "update", update_with_long_trial)
    monkeypatch.setattr(SearchState, "est_retrain_time", lambda self, sample_size: 300)
    X, y = make_classification(300, 5, random_state=0)
    automl = AutoML()
    automl.add_learner("limited", Limited)
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=["limited"],
        eval_method="holdout",
        retrain_full="budget",
        sample=False,
        max_iter=len(trials),
        time_budget=600,
        verbose=0,
    )
    assert n_trials == len(trials)
    assert automl.best_config["n_estimators"] == 4  # the lower bound, for both of the best trials
    assert retrained == [1, 3]
    assert n_trees(automl.model) == 3
