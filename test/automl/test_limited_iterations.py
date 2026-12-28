"""The final model has the size of the model that was evaluated when a limit stopped the training."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss

from flaml import AutoML

MANY = 5000  # far more trees than fit into the time limit


def n_trees(estimator):
    model = estimator.estimator
    booster = model.booster_ if hasattr(model, "booster_") else model.get_booster()
    return booster.current_iteration() if hasattr(booster, "current_iteration") else booster.num_boosted_rounds()


def fit(learner, n_estimators, **settings):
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
        custom_hp={learner: {"n_estimators": {"domain": n_estimators, "init_value": n_estimators}}},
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
    assert automl.best_config["n_estimators"] == n_trees(automl.model)


@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_retrain_with_evaluated_iterations_cv(learner):
    automl, evaluated = fit(learner, MANY, eval_method="cv", n_splits=3, max_iter=2, train_time_limit=0.6)
    assert max(evaluated) < MANY
    trials = [round(np.mean(evaluated[i : i + 3])) for i in range(0, len(evaluated), 3)]
    assert n_trees(automl.model) in trials
    assert automl.best_config["n_estimators"] == n_trees(automl.model)


@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_iterations_unchanged_without_limit(learner, eval_method):
    automl, evaluated = fit(learner, 7, eval_method=eval_method, max_iter=2)
    assert set(evaluated) == {7}
    assert n_trees(automl.model) == automl.best_config["n_estimators"] == 7


@pytest.mark.parametrize("learner", ["lgbm", "xgboost", "xgb_limitdepth"])
def test_limited_config_is_a_valid_starting_point(learner):
    pytest.importorskip("lightgbm" if learner == "lgbm" else "xgboost")
    X, y = make_classification(300, 5, random_state=0)
    settings = {
        "task": "classification",
        "estimator_list": [learner],
        "max_iter": 2,
        "time_budget": -1,
        "eval_method": "holdout",
        "keep_search_state": True,
        "verbose": 0,
    }
    automl = AutoML()
    automl.fit(X, y, free_mem_ratio=1, **settings)  # the memory limit stops the training after one iteration
    state = automl._search_states[learner]
    assert automl.best_config["n_estimators"] == state.search_space["n_estimators"].lower
    assert state.valid_starting_point(
        automl.best_config, {name: {"domain": domain} for name, domain in state.search_space.items()}
    )
