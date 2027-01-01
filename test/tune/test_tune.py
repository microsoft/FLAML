"""Require: pip install flaml[test,ray]
"""
import logging
import math
import os
import pickle
import sys
import time
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
import sklearn.datasets
import sklearn.metrics
import xgboost as xgb
from sklearn.model_selection import train_test_split

from flaml import CFO, BlendSearch

try:
    from ray.tune.integration.xgboost import TuneReportCheckpointCallback
except ImportError:
    print("skip test_xgboost because ray tune cannot be imported.")


logger = logging.getLogger(__name__)
os.makedirs("logs", exist_ok=True)
logger.addHandler(logging.FileHandler("logs/tune.log"))
logger.setLevel(logging.INFO)


def _BraninCurrin(config):
    # Rescale brain
    x_1 = 15 * config["x1"] - 5
    x_2 = 15 * config["x2"]
    # Brain function
    t1 = x_2 - 5.1 / (4 * math.pi**2) * x_1**2 + 5 / math.pi * x_1 - 6
    t2 = 10 * (1 - 1 / (8 * math.pi)) * math.cos(x_1)
    brain_result = t1**2 + t2 + 10
    # Currin function
    xc_1 = config["x1"]
    xc_2 = config["x2"]
    factor1 = 1 - math.exp(-1 / (2 * xc_2))
    numer = 2300 * pow(xc_1, 3) + 1900 * pow(xc_1, 2) + 2092 * xc_1 + 60
    denom = 100 * pow(xc_1, 3) + 500 * pow(xc_1, 2) + 4 * xc_1 + 20
    currin_result = factor1 * numer / denom
    return {"brain": brain_result, "currin": currin_result}


def _easy_objective(config):
    # Hyperparameters
    width, height, step = config["width"], config["height"], config["steps"]

    # get_result
    return {"mean_loss": (0.1 + width * step / 100) ** (-1) + height * 0.1}


def test_nested_run():
    """
    nested tuning example: Tune -> AutoML -> MLflow autolog
    mlflow logging is complicated in nested tuning. It's better to turn off mlflow autologging to avoid
    potential issues in FLAML's mlflow_integration.adopt_children() function.
    """
    from flaml import AutoML, tune

    data, labels = sklearn.datasets.load_breast_cancer(return_X_y=True)
    train_x, val_x, y_train, y_val = train_test_split(data, labels, test_size=0.25)
    space_pca = {
        "n_components": tune.uniform(0.5, 0.99),
    }

    def pca_flaml(config):
        n_components = config["n_components"]
        from sklearn.decomposition import PCA

        pca = PCA(n_components)
        X_train = pca.fit_transform(train_x)
        X_val = pca.transform(val_x)
        automl = AutoML()
        automl.fit(X_train, y_train, X_val=X_val, y_val=y_val, time_budget=1)
        return {"loss": automl.best_loss}

    analysis = tune.run(
        pca_flaml,
        space_pca,
        metric="loss",
        mode="min",
        num_samples=5,
        log_file_name="logs/create/nested.log",
        verbose=3,
    )
    print(analysis.best_result)


def train_breast_cancer(config: dict):
    # This is a simple training function to be passed into Tune
    # Load dataset
    data, labels = sklearn.datasets.load_breast_cancer(return_X_y=True)
    # Split into train and test set
    train_x, test_x, train_y, test_y = train_test_split(data, labels, test_size=0.25)
    # Build input matrices for XGBoost
    train_set = xgb.DMatrix(train_x, label=train_y)
    test_set = xgb.DMatrix(test_x, label=test_y)
    # HyperOpt returns a tuple
    config = config.copy()
    config["eval_metric"] = ["logloss", "error"]
    config["objective"] = "binary:logistic"
    # Train the classifier, using the Tune callback
    xgb.train(
        config,
        train_set,
        evals=[(test_set, "eval")],
        verbose_eval=False,
        callbacks=[TuneReportCheckpointCallback(filename="model.xgb")],
    )


def _test_xgboost(method="BlendSearch"):
    try:
        import ray
    except ImportError:
        return
    if method == "BlendSearch":
        from flaml import tune
    else:
        from ray import tune
    search_space = {
        "max_depth": tune.randint(1, 9) if method in ["BlendSearch", "BOHB", "Optuna"] else tune.randint(1, 9),
        "min_child_weight": tune.choice([1, 2, 3]),
        "subsample": tune.uniform(0.5, 1.0),
        "eta": tune.loguniform(1e-4, 1e-1),
    }
    max_iter = 10
    for num_samples in [128]:
        time_budget_s = 60
        for n_cpu in [2]:
            start_time = time.time()
            # ray.init(address='auto')
            if method == "BlendSearch":
                analysis = tune.run(
                    train_breast_cancer,
                    config=search_space,
                    low_cost_partial_config={
                        "max_depth": 1,
                    },
                    cat_hp_cost={
                        "min_child_weight": [6, 3, 2],
                    },
                    metric="eval-logloss",
                    mode="min",
                    max_resource=max_iter,
                    min_resource=1,
                    scheduler="asha",
                    # You can add "gpu": 0.1 to allocate GPUs
                    resources_per_trial={"cpu": 1},
                    local_dir="logs/",
                    num_samples=num_samples * n_cpu,
                    time_budget_s=time_budget_s,
                    use_ray=True,
                )
            else:
                if "ASHA" == method:
                    algo = None
                elif "BOHB" == method:
                    from ray.tune.schedulers import HyperBandForBOHB
                    from ray.tune.suggest.bohb import TuneBOHB

                    algo = TuneBOHB(max_concurrent=n_cpu)
                    scheduler = HyperBandForBOHB(max_t=max_iter)
                elif "Optuna" == method:
                    from ray.tune.suggest.optuna import OptunaSearch

                    algo = OptunaSearch()
                elif "CFO" == method:
                    from flaml import CFO

                    algo = CFO(
                        low_cost_partial_config={
                            "max_depth": 1,
                        },
                        cat_hp_cost={
                            "min_child_weight": [6, 3, 2],
                        },
                    )
                elif "CFOCat" == method:
                    from flaml.tune.searcher.cfo_cat import CFOCat

                    algo = CFOCat(
                        low_cost_partial_config={
                            "max_depth": 1,
                        },
                        cat_hp_cost={
                            "min_child_weight": [6, 3, 2],
                        },
                    )
                elif "Dragonfly" == method:
                    from ray.tune.suggest.dragonfly import DragonflySearch

                    algo = DragonflySearch()
                elif "SkOpt" == method:
                    from ray.tune.suggest.skopt import SkOptSearch

                    algo = SkOptSearch()
                elif "Nevergrad" == method:
                    import nevergrad as ng
                    from ray.tune.suggest.nevergrad import NevergradSearch

                    algo = NevergradSearch(optimizer=ng.optimizers.OnePlusOne)
                elif "ZOOpt" == method:
                    from ray.tune.suggest.zoopt import ZOOptSearch

                    algo = ZOOptSearch(budget=num_samples * n_cpu)
                elif "Ax" == method:
                    from ray.tune.suggest.ax import AxSearch

                    algo = AxSearch()
                elif "HyperOpt" == method:
                    from ray.tune.suggest.hyperopt import HyperOptSearch

                    algo = HyperOptSearch()
                    scheduler = None
                if method != "BOHB":
                    from ray.tune.schedulers import ASHAScheduler

                    scheduler = ASHAScheduler(max_t=max_iter, grace_period=1)
                analysis = tune.run(
                    train_breast_cancer,
                    metric="eval-logloss",
                    mode="min",
                    # You can add "gpu": 0.1 to allocate GPUs
                    resources_per_trial={"cpu": 1},
                    config=search_space,
                    local_dir="logs/",
                    num_samples=num_samples * n_cpu,
                    time_budget_s=time_budget_s,
                    scheduler=scheduler,
                    search_alg=algo,
                )
            # # Load the best model checkpoint
            # import os
            # best_bst = xgb.Booster()
            # best_bst.load_model(os.path.join(analysis.best_checkpoint,
            #  "model.xgb"))
            best_trial = analysis.get_best_trial("eval-logloss", "min", "all")
            accuracy = 1.0 - best_trial.metric_analysis["eval-error"]["min"]
            logloss = best_trial.metric_analysis["eval-logloss"]["min"]
            logger.info(f"method={method}")
            logger.info(f"n_samples={num_samples*n_cpu}")
            logger.info(f"time={time.time()-start_time}")
            logger.info(f"Best model eval loss: {logloss:.4f}")
            logger.info(f"Best model total accuracy: {accuracy:.4f}")
            logger.info(f"Best model parameters: {best_trial.config}")


def test_nested_space():
    from flaml import CFO, tune

    search_space = {
        # test nested search space
        "cost_related": {
            "a": tune.randint(1, 9),
        },
        "b": tune.uniform(0.5, 1.0),
    }

    def simple_func(config):
        obj = (config["cost_related"]["a"] - 4) ** 2 + (config["b"] - config["cost_related"]["a"]) ** 2
        tune.report(obj=obj)
        tune.report(obj=obj, ab=config["cost_related"]["a"] * config["b"])

    analysis = tune.run(
        simple_func,
        search_alg=CFO(
            space=search_space,
            metric="obj",
            mode="min",
            low_cost_partial_config={"cost_related": {"a": 1}},
            points_to_evaluate=[
                {"b": 0.99, "cost_related": {"a": 3}},
                {"b": 0.99, "cost_related": {"a": 2}},
                {"cost_related": {"a": 8}},
            ],
            metric_constraints=[("ab", "<=", 4)],
        ),
        local_dir="logs/",
        num_samples=-1,
        time_budget_s=1,
    )

    best_trial = analysis.get_best_trial()
    logger.info(f"CFO best config: {best_trial.config}")
    logger.info(f"CFO best result: {best_trial.last_result}")

    bs = BlendSearch(
        experimental=True,
        space=search_space,
        metric="obj",
        mode="min",
        low_cost_partial_config={"cost_related": {"a": 1}},
        points_to_evaluate=[
            {"b": 0.99, "cost_related": {"a": 3}},
            {"b": 0.99, "cost_related": {"a": 2}},
            {"cost_related": {"a": 8}},
        ],
        metric_constraints=[("ab", "<=", 4)],
    )
    analysis = tune.run(
        simple_func,
        search_alg=bs,
        local_dir="logs/",
        num_samples=-1,
        time_budget_s=1,
    )
    print(bs.results)
    best_trial = analysis.get_best_trial()
    logger.info(f"BlendSearch exp best config: {best_trial.config}")
    logger.info(f"BlendSearch exp best result: {best_trial.last_result}")

    points_to_evaluate = [
        {"b": 0.99, "cost_related": {"a": 3}},
        {"b": 0.99, "cost_related": {"a": 2}},
        {"cost_related": {"a": 8}},
    ]
    analysis = tune.run(
        simple_func,
        config=search_space,
        low_cost_partial_config={"cost_related": {"a": 1}},
        points_to_evaluate=points_to_evaluate,
        evaluated_rewards=[
            (config["cost_related"]["a"] - 4) ** 2 + (config["b"] - config["cost_related"]["a"]) ** 2
            for config in points_to_evaluate[:-1]
        ],
        metric="obj",
        mode="min",
        metric_constraints=[("ab", "<=", 4)],
        local_dir="logs/",
        num_samples=-1,
        time_budget_s=1,
    )

    best_trial = analysis.get_best_trial()
    logger.info(f"BlendSearch best config: {best_trial.config}")
    logger.info(f"BlendSearch best result: {best_trial.last_result}")


def test_run_training_function_return_value():
    from flaml import tune

    # Test dict return value
    def evaluate_config_dict(config):
        metric = (round(config["x"]) - 85000) ** 2 - config["x"] / config["y"]
        return {"metric": metric}

    tune.run(
        evaluate_config_dict,
        config={
            "x": tune.qloguniform(lower=1, upper=100000, q=1),
            "y": tune.qrandint(lower=2, upper=100000, q=2),
        },
        metric="metric",
        mode="max",
        num_samples=100,
    )

    # Test scalar return value
    def evaluate_config_scalar(config):
        metric = (round(config["x"]) - 85000) ** 2 - config["x"] / config["y"]
        return metric

    tune.run(
        evaluate_config_scalar,
        config={
            "x": tune.qloguniform(lower=1, upper=100000, q=1),
            "y": tune.qlograndint(lower=2, upper=100000, q=2),
        },
        num_samples=100,
        mode="max",
    )

    # Test empty return value
    def evaluate_config_empty(config):
        return {}

    tune.run(
        evaluate_config_empty,
        config={
            "x": tune.qloguniform(lower=1, upper=100000, q=1),
            "y": tune.qlograndint(lower=2, upper=100000, q=2),
        },
        num_samples=10,
        mode="max",
    )


def test_best_result_respects_metric_constraints(caplog):
    from flaml import tune

    def evaluate(config):
        # loss is lowest for the most negative x, but only x >= 0 is feasible
        return {"loss": config["x"], "margin": config["x"]}

    points = [{"x": -3.0}, {"x": 2.0}, {"x": 0.5}]
    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(-5, 5)},
        metric="loss",
        mode="min",
        points_to_evaluate=[dict(p) for p in points],
        num_samples=len(points),
        metric_constraints=[("margin", ">=", 0)],
    )
    assert analysis.best_config["x"] == 0.5
    assert analysis.best_result["loss"] == 0.5
    assert analysis.best_trial.config["x"] == 0.5

    # without any feasible trial, the best trial overall is returned
    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(-5, 5)},
        metric="loss",
        mode="min",
        points_to_evaluate=[dict(p) for p in points],
        num_samples=len(points),
        metric_constraints=[("margin", ">=", 10)],
    )
    assert analysis.best_config["x"] == -3.0

    # nor when no feasible trial has a valid objective, and then no warning is logged
    analysis = tune.run(
        lambda config: {"loss": config["x"] if config["x"] < 0 else float("inf"), "margin": config["x"]},
        config={"x": tune.uniform(-5, 5)},
        metric="loss",
        mode="min",
        points_to_evaluate=[{"x": -3.0}, {"x": 2.0}],
        num_samples=2,
        metric_constraints=[("margin", ">=", 0)],
    )
    with caplog.at_level(logging.WARNING, logger="flaml.tune.analysis"):
        assert analysis.best_config["x"] == -3.0
    assert "Could not find best trial" not in caplog.text


@pytest.mark.parametrize("margin", [float("nan"), None])
def test_unknown_constraint_value_is_infeasible(margin):
    from flaml import tune

    def evaluate(config):
        result = {"loss": config["x"]}
        if config["x"] >= 0:
            result["margin"] = config["x"]
        elif margin is not None:
            result["margin"] = margin
        return result

    points = [{"x": -3.0}, {"x": 0.5}]
    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(-5, 5)},
        metric="loss",
        mode="min",
        points_to_evaluate=points,
        num_samples=len(points),
        metric_constraints=[("margin", ">=", 0)],
    )
    assert analysis.best_config["x"] == 0.5


@pytest.mark.parametrize("search_alg", [None, "CFO"])
@pytest.mark.parametrize("skip, best", [((), 0.5), (("skip",), -3.0)])
def test_skipped_constraint_passes_only_without_a_value(search_alg, skip, best):
    from flaml import tune

    def evaluate(config):
        # -4.5 violates the constraint, and -3 has no value for it
        margins = {-4.5: {"margin": -1}, -3.0: {}, 0.5: {"margin": 1}}
        return {"loss": config["x"], **margins[config["x"]]}

    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(-5, 5)},
        metric="loss",
        mode="min",
        search_alg=search_alg,
        points_to_evaluate=[{"x": -4.5}, {"x": -3.0}, {"x": 0.5}],
        num_samples=3,
        metric_constraints=[("margin", ">=", 0, *skip)],
    )
    assert analysis.best_config["x"] == best


@pytest.mark.parametrize("threshold, warned", [(0, 0), (10, 1)])
def test_run_without_a_feasible_trial_warns_once(monkeypatch, threshold, warned):
    import importlib

    from flaml import tune

    warnings = []
    monkeypatch.setattr(importlib.import_module("flaml.tune.tune").logger, "warning", warnings.append)

    def evaluate(config):
        if config["x"] == 20:
            # the report of a failed trial doesn't count
            tune.report(loss=0, margin=20)
            return {}
        return {"loss": config["x"], "margin": config["x"]}

    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(1, 25)},
        metric="loss",
        mode="min",
        points_to_evaluate=[{"x": 20}, {"x": 2}, {"x": 3}],
        num_samples=3,
        metric_constraints=[("margin", ">=", threshold)],
    )
    assert analysis.best_config == {"x": 2}
    assert sum("No trial satisfied metric_constraints" in message for message in warnings) == warned


def test_best_result_respects_searcher_and_lexico_metric_constraints():
    from flaml import tune

    def evaluate(config):
        return {"loss": config["x"], "margin": config["x"]}

    points = [{"x": -3.0}, {"x": 0.5}]
    # constraints configured only on the supplied searcher
    searcher = CFO(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(-5, 5)},
        metric_constraints=[("margin", ">=", 0)],
        points_to_evaluate=[dict(p) for p in points],
    )
    analysis = tune.run(evaluate, search_alg=searcher, metric="loss", mode="min", num_samples=len(points))
    assert analysis.best_config["x"] == 0.5

    # constraints together with lexicographic objectives
    analysis = tune.run(
        evaluate,
        config={"x": tune.uniform(-5, 5)},
        lexico_objectives={
            "metrics": ["loss"],
            "modes": ["min"],
            "tolerances": {"loss": 0},
            "targets": {"loss": -float("inf")},
        },
        points_to_evaluate=[dict(p) for p in points],
        num_samples=len(points),
        metric_constraints=[("margin", ">=", 0)],
    )
    assert analysis.best_config["x"] == 0.5


@pytest.mark.parametrize(
    "name, report, satisfied",
    [
        ("precision", {"precision": 0.0}, False),
        ("precision", {"precision": float("nan")}, False),
        ("precision", {"precision": None}, False),
        ("precision", {}, False),
        ("precision", {"precision": -float("inf")}, False),
        ("precision", {"precision": 0.9}, True),
        ("precision", {"precision": float("inf")}, True),
        ("val/precision", {"val": {"precision": 0.9}}, True),
        ("val/precision", {"val": {"precision": 0.1}}, False),
        # AutoML reports the metrics of a custom metric function under metric_for_logging
        ("precision", {"metric_for_logging": {"precision": 0.9}}, True),
        # where one goes before a metric of the same name in the result, except for pred_time
        ("precision", {"precision": 0.1, "metric_for_logging": {"precision": 0.9}}, True),
        ("precision", {"precision": 0.9, "metric_for_logging": {"precision": 0.1}}, False),
        ("pred_time", {"pred_time": 0.9, "metric_for_logging": {"pred_time": 0.1}}, True),
    ],
)
def test_searcher_checks_metric_constraints(name, report, satisfied):
    from flaml import tune

    searcher = CFO(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(-5, 5)},
        metric_constraints=[(name, ">=", 0.5)],
    )
    config = searcher.suggest("t1")
    result = {"loss": -10.0, **report, "config": config}
    searcher.on_trial_complete("t1", result)
    # a violated constraint is penalized, so the trial can't outrank a feasible one
    assert (result["loss_lagrange"] == -10.0) == satisfied
    # the penalized objective stays finite, so the global search can learn from it
    assert math.isfinite(result["loss_lagrange"])
    assert searcher._metric_constraint_satisfied == satisfied


@pytest.mark.parametrize("mode, worse", [("min", 2.0), ("max", 0.0)])
def test_evaluated_rewards_start_search_under_metric_constraints(mode, worse):
    from flaml import tune

    # evaluated_rewards only give the objective, not the constrained metric
    searcher = CFO(
        metric="loss",
        mode=mode,
        space={"x": tune.uniform(-5, 5)},
        low_cost_partial_config={"x": -5.0},
        metric_constraints=[("precision", ">=", 0.5)],
        points_to_evaluate=[{"x": 3.0}],
        evaluated_rewards=[1.0],
    )
    # the search goes on from the evaluated point rather than the low-cost one
    config = searcher.suggest("t1")
    assert config["x"] > 0
    # but the point isn't known to satisfy the constraint
    assert not searcher._metric_constraint_satisfied
    # so its reward is the target only until a result is: a feasible one takes over with a worse loss
    assert searcher._metric_target == 1.0
    searcher.on_trial_complete("t1", {"loss": worse, "precision": 0.9, "time_total_s": 1, "config": config})
    assert searcher._metric_constraint_satisfied
    assert searcher._metric_target == worse


@pytest.mark.parametrize(
    "mode, reward, worse, better, sign", [("min", 0.1, 0.8, 0.05, "<="), ("max", 1.9, 1.2, 1.95, ">=")]
)
def test_evaluated_reward_can_prove_the_metric_constraint(mode, reward, worse, better, sign):
    from flaml import tune

    # the constraint is on the objective itself, so the reward alone shows that it holds
    searcher = CFO(
        metric="loss",
        mode=mode,
        space={"x": tune.uniform(-5, 5)},
        low_cost_partial_config={"x": -5.0},
        metric_constraints=[("loss", sign, 1.0)],
        points_to_evaluate=[{"x": 3.0}],
        evaluated_rewards=[reward],
    )
    config = searcher.suggest("t1")
    assert searcher._metric_constraint_satisfied
    # a feasible result has to be better to become the target
    for trial_id, loss, target in [("t1", worse, reward), ("t2", better, better)]:
        config = config or searcher.suggest(trial_id)
        searcher.on_trial_complete(trial_id, {"loss": loss, "time_total_s": 1, "config": config})
        assert searcher._metric_target == target
        config = None


@pytest.mark.parametrize(
    "reward, constraints",
    [
        # the reward violates the constraint on the objective
        (2.0, [("loss", "<=", 1.0)]),
        # the reward shows that one constraint holds, but not the other
        (0.1, [("loss", "<=", 1.0), ("precision", ">=", 0.5)]),
        # the cost of the evaluated point is unknown: the search assumes 1, which neither satisfies the
        # constraints on the cost nor violates them
        (0.1, [("time_total_s", "<=", 10)]),
        (0.1, [("time_total_s", ">=", 10)]),
        (0.1, [("time_total_s", "<=", 10), ("time_total_s", ">=", 10)]),
        # the metric is unknown for a reward, not missing
        (0.1, [("precision", ">=", 0.5, "skip")]),
    ],
)
def test_evaluated_reward_that_does_not_prove_the_metric_constraints(reward, constraints):
    from flaml import tune

    searcher = CFO(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(-5, 5)},
        low_cost_partial_config={"x": -5.0},
        cost_attr="time_total_s",
        metric_constraints=constraints,
        points_to_evaluate=[{"x": 3.0}],
        evaluated_rewards=[reward],
    )
    config = searcher.suggest("t1")
    assert not searcher._metric_constraint_satisfied
    # only a violation that the reward shows is penalized
    assert (searcher._metric_target == reward) == (reward <= 1.0)
    # a result known to be feasible takes over with a worse loss
    result = {"loss": 0.8, "precision": 0.9, "time_total_s": 10, "config": config}
    searcher.on_trial_complete("t1", result)
    assert searcher._metric_constraint_satisfied
    assert searcher._metric_target == 0.8


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize(
    "mode, rewards, constraints, start",
    [
        # only the second reward satisfies the constraint, although the first one is better
        ("min", [0.1, 0.8], [("loss", ">=", 0.5)], 1),
        ("max", [0.9, 0.2], [("loss", "<=", 0.5)], 1),
        # the best one of those that satisfy it
        ("min", [0.8, 0.1, 0.6], [("loss", ">=", 0.5)], 2),
        ("max", [0.2, 0.9, 0.4], [("loss", "<=", 0.5)], 2),
        ("min", [0.1, 0.9, 0.7], [("loss", ">=", 0.5), ("loss", "<=", 0.8)], 2),
        # none satisfies it, so the one that violates it the least
        ("min", [0.1, 0.4, 0.2], [("loss", ">=", 0.5)], 1),
        ("max", [0.9, 0.6, 0.8], [("loss", "<=", 0.5)], 1),
        # the rewards don't show whether a constraint on another metric holds
        ("min", [0.8, 0.1], [("precision", ">=", 0.5)], 1),
        ("min", [0.8, 0.1], [("precision", ">=", 0.5, "skip")], 1),
        ("min", [0.8, 0.1, 0.6], [("loss", ">=", 0.5), ("precision", ">=", 0.5)], 2),
        ("min", [0.8, 0.1], None, 1),
        # the reward of a failed trial satisfies the constraint, but its point is no start point
        ("min", [0.1, math.inf], [("loss", ">=", 0.5)], 0),
        ("max", [0.9, -math.inf], [("loss", "<=", 0.5)], 0),
        ("min", [math.inf, 0.1, 0.4], [("loss", ">=", 0.5)], 2),
        ("min", [math.nan, 0.8], [("loss", ">=", 0.5)], 1),
        # nor when it is better than any finite reward
        ("min", [0.4, -math.inf], [("loss", "<=", 0.5)], 0),
        ("max", [math.inf, 0.6], None, 1),
        ("min", [math.nan, 0.8, 0.1], None, 2),
    ],
)
def test_search_starts_from_the_best_feasible_reward(searcher, mode, rewards, constraints, start):
    from flaml import BlendSearch, tune

    points = [{"x": 0.2}, {"x": 0.8}, {"x": 0.6}][: len(rewards)]
    search = {"CFO": CFO, "BlendSearch": BlendSearch}[searcher](
        metric="loss",
        mode=mode,
        space={"x": tune.uniform(0, 1)},
        points_to_evaluate=points,
        evaluated_rewards=rewards,
        metric_constraints=constraints,
    )
    assert [result["config"] for result in search._result.values()] == [points[start]]
    holds = all(
        name == "loss" and (rewards[start] <= threshold if sign == "<=" else rewards[start] >= threshold)
        for name, sign, threshold, *_ in constraints or []
    )
    assert search._metric_constraint_satisfied == holds
    violated = constraints is not None and not holds and len(constraints) == 1 and constraints[0][0] == "loss"
    # only the reward of a point that violates a constraint is penalized
    assert (search.metric_target == rewards[start]) == (not violated)


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize("new_points", [[], [{"x": 0.6}]], ids=["evaluated_points", "new_point"])
@pytest.mark.parametrize(
    "mode, rewards, constraints",
    [
        ("min", [math.inf, math.inf], [("loss", ">=", 0.5)]),
        ("max", [-math.inf, -math.inf], [("loss", "<=", 0.5)]),
        ("min", [math.inf, math.nan], [("loss", "<=", 0.5)]),
        ("min", [math.nan, math.inf], None),
        ("max", [-math.inf], None),
    ],
)
def test_search_does_not_start_from_failed_rewards(searcher, mode, rewards, constraints, new_points):
    from flaml import BlendSearch, tune

    search = {"CFO": CFO, "BlendSearch": BlendSearch}[searcher](
        metric="loss",
        mode=mode,
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.3},
        points_to_evaluate=[{"x": 0.2}, {"x": 0.8}][: len(rewards)] + new_points,
        evaluated_rewards=rewards,
        metric_constraints=constraints,
    )
    # no result or local search comes from the failed points
    assert not search._result
    assert len(search._search_thread_pool) == 1
    assert search.suggest("t1") == (new_points or [{"x": 0.3}])[0]


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("failed", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("finite", [[], [0.5]], ids=["all_failed", "one_finite"])
def test_global_search_does_not_get_failed_rewards(mode, failed, finite):
    from flaml import BlendSearch, tune

    # it only gets the rewards if the search space is set after the constructor, see define-by-run there
    searcher = BlendSearch(
        metric="loss",
        mode=mode,
        points_to_evaluate=[{"x": 0.2}, {"x": 0.8}][: 1 + len(finite)],
        evaluated_rewards=[failed, *finite],
    )
    searcher.set_search_properties("loss", mode, {"x": tune.uniform(0, 1)})
    trials = searcher._gs._ot_study.trials
    assert [(trial.state.name, trial.params, trial.value) for trial in trials] == [
        ("COMPLETE", {"x": 0.8}, reward) for reward in finite
    ]
    # the local search starts from the same point
    assert [result["loss"] for result in searcher._result.values()] == finite


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("new_points", [[], [{"x": 0.6}]], ids=["evaluated_points", "new_point"])
def test_global_search_gets_each_finite_reward_with_its_point(mode, new_points):
    from flaml import BlendSearch, tune

    searcher = BlendSearch(
        metric="loss",
        mode=mode,
        points_to_evaluate=[{"x": 0.2}, {"x": 0.8}, {"x": 0.4}] + new_points,
        evaluated_rewards=[0.7, math.nan, 0.1],
    )
    searcher.set_search_properties("loss", mode, {"x": tune.uniform(0, 1)})
    trials = searcher._gs._ot_study.trials
    assert [(trial.params, trial.value) for trial in trials] == [({"x": 0.2}, 0.7), ({"x": 0.4}, 0.1)]
    # a point without a reward is still to be evaluated
    assert searcher._points_to_evaluate == new_points
    if new_points:
        assert searcher.suggest("t1") == new_points[0]


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize(
    "points, rewards",
    [
        ([{"x": 0.2}], [0.8, 0.1]),
        ([{"x": 0.2}], [0.1, 0.8]),
        # also if only one of the rewards is finite
        ([{"x": 0.2}], [0.8, math.nan]),
        ([{"x": 0.2}], [math.nan, 0.8]),
        ([], [0.8]),
        (None, [0.8]),
    ],
)
def test_more_evaluated_rewards_than_points_are_rejected(searcher, points, rewards):
    from flaml import BlendSearch

    with pytest.raises(ValueError, match=rf"more rewards \({len(rewards)}\) than .* \({len(points or [])}\)"):
        {"CFO": CFO, "BlendSearch": BlendSearch}[searcher](
            metric="loss", mode="min", points_to_evaluate=points, evaluated_rewards=rewards
        )


def test_evaluated_reward_is_kept_when_the_metric_is_the_cost():
    from flaml import tune

    searcher = CFO(
        metric="time_total_s",
        mode="min",
        space={"x": tune.uniform(-5, 5)},
        cost_attr="time_total_s",
        points_to_evaluate=[{"x": 3.0}],
        evaluated_rewards=[42.0],
    )
    searcher.suggest("t1")
    assert searcher._metric_target == 42.0


@pytest.mark.parametrize(
    "value, constraint, satisfied",
    [
        # a trial can report only a number, which shows whether a constraint on the metric itself holds
        (0.5, ("loss", "<=", 1), True),
        (1, ("loss", "<=", 1), True),
        (0.5, ("time_total_s", "<=", 10), False),
        # or a dict without the cost, for which the search uses the sequence number or 1
        ({"default": 0.5}, ("time_total_s", "<=", 10), False),
        ({"default": 0.5, "sequence": 3}, ("time_total_s", "<=", 10), False),
        ({"default": 0.5, "time_total_s": 3}, ("time_total_s", "<=", 10), True),
    ],
)
def test_nni_tuner_does_not_check_metric_constraints_on_an_assumed_cost(monkeypatch, value, constraint, satisfied):
    from flaml import tune
    from flaml.tune.searcher import blendsearch

    # like the function of nni, which may not be installed
    monkeypatch.setattr(
        blendsearch, "extract_scalar_reward", lambda value: value["default"] if isinstance(value, dict) else value
    )
    tuner = blendsearch.BlendSearchTuner(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(-5, 5)},
        cost_attr="time_total_s",
        metric_constraints=[constraint],
    )
    tuner.receive_trial_result(1, tuner.suggest("1"), value)
    assert tuner._metric_constraint_satisfied == satisfied


def test_nni_tuner_reads_reported_metric_constraints():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import BlendSearchTuner

    tuner = BlendSearchTuner(
        metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[("c", "<=", 1)]
    )
    config = tuner.suggest("1")
    tuner.receive_trial_result(1, config, {"default": 0.5, "c": 0.2})
    assert tuner._metric_constraint_satisfied


def test_metric_constraint_violations_of_special_values():
    from flaml.tune._objectives import _metric_constraint_violations

    assert _metric_constraint_violations({"p": float("inf")}, [("p", ">=", float("inf"))]) == [0]
    assert _metric_constraint_violations({"p": np.array(0.25)}, [("p", "<=", 0.5)]) == [-0.25]
    # a 0-d array threshold is read like a 0-d array value
    assert _metric_constraint_violations({"p": 0.25}, [("p", "<=", np.array(0.5))]) == [-0.25]
    # a violation that rounds to zero as a float still counts
    assert _metric_constraint_violations({"p": float(2**60)}, [("p", ">=", 2**60 + 1)])[0] > 0
    assert _metric_constraint_violations({"p": float(2**60)}, [("p", "<=", 2**60 - 1)])[0] > 0
    assert _metric_constraint_violations({"p": float(2**60)}, [("p", "<=", 2**60 + 1)])[0] <= 0
    # numerically equal values give the same, exact violation
    assert _metric_constraint_violations({"p": 2**60}, [("p", ">=", 2**60 + 1)]) == [1.0]
    assert _metric_constraint_violations({"p": float(2**60)}, [("p", ">=", 2**60 + 1)]) == [1.0]
    # a satisfied constraint whose gap doesn't fit in a float
    n = 2**1023
    assert _metric_constraint_violations({"p": -n}, [("p", "<=", n)]) == [-float("inf")]
    assert _metric_constraint_violations({"p": n}, [("p", ">=", -n)]) == [-float("inf")]
    assert _metric_constraint_violations({"p": n}, [("p", "<=", -n)]) == [float("inf")]
    # NumPy's extended float has no Python type
    assert _metric_constraint_violations({"p": np.longdouble(1)}, [("p", "<=", Decimal("0.5"))]) == [0.5]
    assert _metric_constraint_violations({"p": np.longdouble("inf")}, [("p", "<=", Fraction(1, 2))]) == [float("inf")]
    assert _metric_constraint_violations({"p": np.longdouble("nan")}, [("p", "<=", 1)]) == [float("inf")]
    assert _metric_constraint_violations({"p": 1}, [("p", "<=", np.longdouble("inf"))]) == [-float("inf")]
    # mixed Decimal and float
    assert _metric_constraint_violations({"p": Decimal("0")}, [("p", "<=", 0.5)]) == [-0.5]
    assert _metric_constraint_violations({"p": Decimal("1")}, [("p", "<=", 0.5)]) == [0.5]
    # tiny positive gaps keep their size
    assert _metric_constraint_violations({"p": 1e-310}, [("p", "<=", 0)]) == [1e-310]
    assert _metric_constraint_violations({"p": 1e-309}, [("p", "<=", 0)]) == [1e-309]
    # an exact gap too small for a float still counts as a violation
    assert _metric_constraint_violations({"p": Fraction(1, 10**400)}, [("p", "<=", 0)])[0] > 0
    assert _metric_constraint_violations({"p": np.float32(0.75)}, [("p", "<=", 0.5)]) == [0.25]
    # integers, Fractions and Decimals beyond the float range are numbers, as values and thresholds
    huge = 10**400
    assert _metric_constraint_violations({"p": huge}, [("p", ">=", 0)]) == [-float("inf")]
    assert _metric_constraint_violations({"p": huge}, [("p", "<=", 0)]) == [float("inf")]
    assert _metric_constraint_violations({"p": huge}, [("p", "<=", huge + 1)]) == [-1.0]
    assert _metric_constraint_violations({"p": Fraction(huge, 3)}, [("p", ">=", 0)]) == [-float("inf")]
    assert _metric_constraint_violations({"p": Decimal("1e400")}, [("p", ">=", 0)]) == [-float("inf")]
    assert _metric_constraint_violations({"p": Decimal("NaN")}, [("p", ">=", 0)]) == [float("inf")]
    # a reported signaling NaN is infeasible, not an invalid constraint
    assert _metric_constraint_violations({"p": Decimal("sNaN")}, [("p", ">=", 0)]) == [float("inf")]
    assert _metric_constraint_violations({"p": 0}, [("p", "<=", huge)]) == [-float("inf")]


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant, reason="np.longdouble is as precise as a float"
)
@pytest.mark.parametrize("bound", [1, 1.0, Decimal(1), Fraction(1), np.longdouble(1), np.array(np.longdouble(1))])
def test_constraint_violation_keeps_the_digits_of_longdouble(bound):
    from flaml import tune
    from flaml.tune._objectives import _metric_constraint_violations

    # as a float, it would be 1.0
    above = np.longdouble(1) + np.longdouble(2) ** -60
    for value, sign, threshold in ((above, "<=", bound), (bound, ">=", above)):
        constraints = [("p", sign, threshold)]
        assert _metric_constraint_violations({"p": value}, constraints) == [2.0**-60]
        searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(0, 1)}, metric_constraints=constraints)
        searcher.on_trial_complete("t0", {"loss": 0.5, "p": value, "config": searcher.suggest("t0")})
        assert not searcher._metric_constraint_satisfied
        # the infeasible trial has the better loss
        results = iter([{"loss": 0.1, "p": value}, {"loss": 0.2, "p": 1 if sign == "<=" else 2}])
        analysis = tune.run(
            lambda config: next(results),
            config={"x": tune.uniform(0, 1)},
            metric="loss",
            mode="min",
            metric_constraints=constraints,
            num_samples=2,
            verbose=0,
        )
        assert analysis.best_result["loss"] == 0.2


def test_large_constraint_violation_is_not_penalized_more_than_a_missing_value():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import PENALTY

    def lagrange(*reports, constraint=("model_bytes", "<=", 1e9)):
        searcher = CFO(
            metric="loss",
            mode="min",
            space={"x": tune.uniform(-5, 5)},
            metric_constraints=[constraint],
        )
        for i, report in enumerate(reports):
            result = {"loss": 0.0, **report, "config": searcher.suggest(f"t{i}")}
            searcher.on_trial_complete(f"t{i}", result)
        return result["loss_lagrange"]

    small = lagrange({"model_bytes": 1e9 + 1})
    large = lagrange({"model_bytes": 2e10})
    larger = lagrange({"model_bytes": 5e10})
    infinite = lagrange({"model_bytes": float("inf")})
    missing = lagrange({})
    assert 0 < small < large < larger < infinite == missing
    # the product of the coefficient and the violation overflows to inf for these
    huge = lagrange({"model_bytes": sys.float_info.max})
    huge_ge = lagrange({"score": -sys.float_info.max}, constraint=("score", ">=", 1.0))
    # a feasible result first resets the coefficient to 1, so that it grows with the huge violation
    after_huge = lagrange({"model_bytes": 0.0}, {"model_bytes": sys.float_info.max}, {"model_bytes": 2e9})
    # each product overflows, so each penalty reaches the missing-value term. For after_huge this
    # shows that the coefficient grew: with a coefficient of 1, the last violation of 1e9 would give
    # a penalty of about 1e9.
    for value in (huge, huge_ge, after_huge):
        assert np.isfinite(value)
        assert value == missing
    # a tiny violation keeps its tiny penalty: the initial coefficient times the violation
    tiny = lagrange({"c": 1e-300}, constraint=("c", "<=", 0.0))
    assert math.isclose(tiny, PENALTY * 1e-300, rel_tol=1e-9, abs_tol=0)


def _cost_constrained_cfo(mode, threshold=1.0):
    from flaml import tune

    return CFO(
        metric="reward" if mode == "max" else "loss",
        mode=mode,
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.2},
        metric_constraints=[("cost", "<=", threshold)],
    )


def _complete(searcher, trial_id, objective, cost):
    result = {searcher._ls.metric.replace(searcher.lagrange, ""): objective, "time_total_s": 1}
    # CFO suggests nothing more until a pending trial completes; any other point is a result too
    result["config"] = searcher.suggest(trial_id) or {"x": len(searcher._result) / 100}
    if cost is not None:
        result["cost"] = cost
    searcher.on_trial_complete(trial_id, result)
    return result[searcher._ls.metric]


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
@pytest.mark.parametrize("cost", [1e30, float("inf"), None])
def test_feasible_result_keeps_the_metric_target(mode, sign, cost):
    # a violating trial whose objective is far better than a feasible one's can score better, since
    # the penalty is bounded; it doesn't replace the feasible result as the target
    searcher = _cost_constrained_cfo(mode)
    _complete(searcher, "feasible", 0.0, 0.5)
    penalized = _complete(searcher, "violating", -sign * 1e21, cost)
    assert np.isfinite(penalized)
    assert searcher._metric_target == 0.0
    # a later, better feasible result still replaces it
    _complete(searcher, "better", -sign * 1.0, 0.5)
    assert searcher._metric_target == -sign * 1.0


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
def test_feasible_result_replaces_a_supplied_metric_target(mode, sign):
    # the supplied target can come from a violating trial, as the best loss of AutoML can
    searcher = _cost_constrained_cfo(mode)
    searcher.set_search_properties(metric=None, mode=None, metric_target=0.1 * sign)
    assert searcher._metric_target == 0.1 * sign
    _complete(searcher, "feasible", 0.2 * sign, 0.5)
    assert searcher._metric_target == 0.2 * sign


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
def test_supplying_the_verified_metric_target_again_keeps_it(mode, sign):
    # AutoML passes its best loss to the searcher before each trial
    searcher = _cost_constrained_cfo(mode)
    _complete(searcher, "feasible", 0.5 * sign, 0.5)
    searcher.set_search_properties(metric=None, mode=None, metric_target=0.5 * sign)
    _complete(searcher, "violating", 0.0, 1.25)
    assert searcher._metric_target == 0.5 * sign
    # another target can come from a violating trial of another learner
    searcher.set_search_properties(metric=None, mode=None, metric_target=0.4 * sign)
    _complete(searcher, "feasible again", 0.45 * sign, 0.5)
    assert searcher._metric_target == 0.45 * sign


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
def test_violating_result_sets_the_metric_target_until_a_feasible_one(mode, sign):
    searcher = _cost_constrained_cfo(mode)
    first = _complete(searcher, "violating", 5.0 * sign, 2.0)
    assert searcher._metric_target == first
    # a better violating result improves it, and any feasible result replaces it
    second = _complete(searcher, "less violating", 4.0 * sign, 1.5)
    assert searcher._metric_target == second
    _complete(searcher, "feasible", 100.0 * sign, 0.5)
    assert searcher._metric_target == 100.0 * sign


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
def test_penalty_keeps_the_order_of_objective_and_violation(mode, sign):
    # with the same penalty coefficient, a trial with a worse objective and a larger violation never
    # scores better, also beyond 1e20
    for better, worse in [((2e10, 3e10), (1e10, 4e10)), ((1e30, 2e30), (1e29, 3e30)), ((5.0, 2.0), (4.0, 3.0))]:
        scores = []
        for objective, cost in (better, worse):
            searcher = _cost_constrained_cfo(mode, threshold=1e10 if objective > 100 else 1.0)
            # better and worse are given as rewards; a loss is their negative
            scores.append(_complete(searcher, "t", objective if mode == "max" else -objective, cost))
        assert scores[0] * -sign > scores[1] * -sign


@pytest.mark.parametrize("mode, sign", [("min", 1), ("max", -1)])
@pytest.mark.parametrize("cost", [1e300, float("inf"), None])
def test_penalized_objective_stays_finite(mode, sign, cost):
    # the penalty term is bounded, so a finite objective near the float range stays finite
    for objective in (1e300, -1e300, sys.float_info.max, -sys.float_info.max):
        searcher = _cost_constrained_cfo(mode, threshold=0.0)
        assert np.isfinite(_complete(searcher, "t", objective, cost))


def test_metric_constraints_must_match_search_alg():
    from flaml import tune

    constraints = [("margin", ">=", 0), ("loss", "<=", 1)]

    def run(metric_constraints):
        return tune.run(
            lambda config: {"loss": config["x"], "margin": config["x"]},
            config={"x": tune.uniform(0, 1)},
            search_alg=CFO(metric="loss", mode="min", metric_constraints=constraints),
            metric="loss",
            mode="min",
            num_samples=1,
            metric_constraints=metric_constraints,
        )

    # the order doesn't matter
    run(constraints[::-1])
    with pytest.raises(ValueError, match="differs from the metric_constraints"):
        run([])
    # a searcher without constraints wouldn't penalize the explicit ones
    with pytest.raises(ValueError, match="differs from the metric_constraints"):
        tune.run(
            lambda config: {"loss": config["x"], "margin": config["x"]},
            config={"x": tune.uniform(0, 1)},
            search_alg=CFO(metric="loss", mode="min"),
            num_samples=1,
            metric_constraints=constraints,
        )
    # a 0-d array threshold is accepted
    tune.run(
        lambda config: {"loss": config["x"], "margin": config["x"]},
        config={"x": tune.uniform(0, 1)},
        metric="loss",
        mode="min",
        num_samples=1,
        metric_constraints=[("margin", ">=", np.array(0.0))],
    )


@pytest.mark.parametrize(
    "constraints, others, same",
    [
        # np.longdouble can't be compared with a Decimal, so these can't be sorted by threshold
        (
            [("m", "<=", np.longdouble(1)), ("m", "<=", Decimal("0.5"))],
            [("m", "<=", Fraction(1, 2)), ("m", "<=", 1)],
            True,
        ),
        ([("m", "<=", math.inf)], [("m", "<=", Decimal("Infinity"))], True),
        ([("m", "<=", math.inf)], [("m", "<=", 10**400)], False),
        # equal in NumPy 2, but 0.1000000005 satisfies only the first one
        ([("m", "<=", np.float32(0.1))], [("m", "<=", 0.1)], False),
        ([("m", "<=", 2**53)], [("m", "<=", np.int64(2**53 + 1))], False),
        ([("m", "<=", 1, "skip")], [("m", "<=", 1.0, "skip")], True),
        ([("m", "<=", 1, "skip")], [("m", "<=", 1)], False),
    ],
    ids=["mixed_types", "infinite", "beyond_float", "float32", "large_int", "skip", "skip_differs"],
)
def test_constraints_of_searcher_and_run_are_compared_exactly(constraints, others, same):
    from flaml import CFO, tune

    def run():
        tune.run(
            lambda config: {"loss": config["x"], "m": config["x"]},
            config={"x": tune.uniform(0, 1)},
            search_alg=CFO(metric="loss", mode="min", metric_constraints=constraints),
            num_samples=1,
            metric_constraints=others,
        )

    if same:
        run()
    else:
        with pytest.raises(ValueError, match="differs from the metric_constraints"):
            run()


@pytest.mark.parametrize(
    "constraint, message",
    [
        (("loss", "=>", 0), "must be '<=' or '>='"),
        (("loss", "<="), r"must be a \(metric, sign, threshold\) tuple"),
        (("loss", "<=", float("nan")), "must be a number other than NaN"),
        # Decimal.is_nan() recognizes a signaling NaN without converting it; float() of it would raise
        (("loss", "<=", Decimal("sNaN")), "must be a number other than NaN"),
        (("loss", "<=", "1"), "must be a number other than NaN"),
        (("loss", "<=", 1, "ignore"), "must be 'skip'"),
        (("loss", "<=", 1, None), "must be 'skip'"),
        (("loss", "<=", 1, "skip", "skip"), r"must be a \(metric, sign, threshold\) tuple"),
    ],
)
def test_metric_constraint_sign_is_checked(constraint, message):
    from flaml import tune

    # by a searcher used without tune.run, before any trial
    with pytest.raises(ValueError, match=message):
        CFO(metric="loss", mode="min", metric_constraints=[constraint])
    with pytest.raises(ValueError, match=message):
        tune.run(
            lambda config: {"loss": config["x"]},
            config={"x": tune.uniform(0, 1)},
            metric="loss",
            mode="min",
            num_samples=1,
            metric_constraints=[constraint],
        )


def test_passing_search_alg():
    from flaml import tune

    # search_space
    so_search_space = {
        "steps": 100,
        "width": tune.uniform(0, 20),
        "height": tune.uniform(-100, 100),
    }
    mo_search_space = {
        "x1": tune.uniform(lower=0.000001, upper=1.0),
        "x2": tune.uniform(lower=0.000001, upper=1.0),
    }

    # lexicographic objectives
    lexico_objectives = {}
    lexico_objectives["metrics"] = ["brain", "currin"]
    lexico_objectives["tolerances"] = {"brain": 10.0, "currin": 0.0}
    lexico_objectives["targets"] = {"brain": 0.0, "currin": 0.0}
    lexico_objectives["modes"] = ["min", "min"]

    ## Passing search_alg through string
    # Non lexico tune
    tune.run(
        _easy_objective,
        search_alg="BlendSearch",
        metric="mean_loss",
        mode="min",
        num_samples=10,
        config=so_search_space,
    )
    # lexico tune
    tune.run(
        _BraninCurrin, search_alg="CFO", num_samples=10, config=mo_search_space, lexico_objectives=lexico_objectives
    )
    tune.run(
        _BraninCurrin,
        search_alg="BlendSearch",
        num_samples=10,
        config=mo_search_space,
        lexico_objectives=lexico_objectives,
    )

    ## Passing search_alg through instance
    so_bs = BlendSearch(time_budget_s=5, metric="mean_loss", mode="min")
    # TODO: We will change CFO into blendsearch in the future
    mo_bs = CFO(time_budget_s=5)
    # Non lexico tune
    tune.run(
        _easy_objective,
        search_alg=so_bs,
        metric="mean_loss",
        mode="min",
        num_samples=10,
        config=so_search_space,
    )
    # lexico tune
    tune.run(
        _BraninCurrin,
        search_alg=mo_bs,
        num_samples=10,
        config=mo_search_space,
        lexico_objectives=lexico_objectives,
    )


def test_points_to_evaluate_not_modified():
    from flaml import tune

    points = [{"x": 1.0}, {"x": 2.0}]
    seen = []

    def evaluate(config):
        seen.append(config["x"])
        return {"loss": config["x"] ** 2}

    for _ in range(2):
        tune.run(
            evaluate,
            config={"x": tune.uniform(-5, 5)},
            metric="loss",
            mode="min",
            points_to_evaluate=points,
            num_samples=2,
        )
    assert points == [{"x": 1.0}, {"x": 2.0}]
    # the second run evaluates the same points again
    assert seen == [1.0, 2.0, 1.0, 2.0]


def test_hierarchical_points_to_evaluate_not_modified():
    # the nested dictionaries of a hierarchical space's points stay as given, too
    import copy

    from flaml import tune

    points = [{"m": {"x": 1.0}}, {"m": {"y": 2}}]
    given = copy.deepcopy(points)
    tune.run(
        lambda config: {"loss": config["m"].get("x", 0) + config["m"].get("y", 0)},
        config={"m": tune.choice([{"x": tune.uniform(0, 5)}, {"y": tune.randint(0, 5)}])},
        metric="loss",
        mode="min",
        points_to_evaluate=points,
        num_samples=30,
    )
    assert points == given


@pytest.mark.parametrize(
    "searcher_kwargs",
    [
        {},
        {"metric": "loss", "mode": "min"},
        {"experimental": True},
        {"metric": "loss", "mode": "min", "metric_constraints": [("cost", "<=", 3)]},
    ],
)
def test_hierarchical_space_given_to_blendsearch_by_run(searcher_kwargs):
    from flaml import tune

    def get_space():
        return {
            "model": tune.choice([{"name": "a", "x": tune.randint(0, 5)}, {"name": "b", "y": tune.uniform(0, 1)}]),
            "const": 7,
        }

    def get_configs(space, search_alg):
        configs = []

        def evaluate(config):
            configs.append(config)
            loss = config["model"].get("x", config["model"].get("y"))
            return {"loss": loss, "cost": 5 - loss}

        tune.run(evaluate, space, metric="loss", mode="min", num_samples=20, search_alg=search_alg)
        return configs

    configs = get_configs(get_space(), BlendSearch(**searcher_kwargs))

    assert {config["model"]["name"] for config in configs} == {"a", "b"}
    # same configs as when the searcher is created with the space
    constructor_kwargs = {**searcher_kwargs, "space": get_space(), "metric": "loss", "mode": "min"}
    assert configs == get_configs(None, BlendSearch(**constructor_kwargs))


def test_xgboost_bs():
    _test_xgboost()


def _test_xgboost_cfo():
    _test_xgboost("CFO")


def test_xgboost_cfocat():
    _test_xgboost("CFOCat")


def _test_xgboost_dragonfly():
    _test_xgboost("Dragonfly")


def _test_xgboost_skopt():
    _test_xgboost("SkOpt")


def _test_xgboost_nevergrad():
    _test_xgboost("Nevergrad")


def _test_xgboost_zoopt():
    _test_xgboost("ZOOpt")


def _test_xgboost_ax():
    _test_xgboost("Ax")


def __test_xgboost_hyperopt():
    _test_xgboost("HyperOpt")


def _test_xgboost_optuna():
    _test_xgboost("Optuna")


def _test_xgboost_asha():
    _test_xgboost("ASHA")


def _test_xgboost_bohb():
    _test_xgboost("BOHB")


def test_config_rejected_by_config_constraints_is_not_a_trial():
    from flaml import tune

    space = {"x": tune.uniform(-10, 10)}
    lexico = {"metrics": ["f1", "f2"], "modes": ["min", "min"], "tolerances": {"f1": 0}, "targets": {"f1": 0}}
    for kwargs in [{}, {"metric": "f2"}]:
        searcher = CFO(
            metric="f1",
            mode="min",
            space=space,
            low_cost_partial_config={"x": -10.0},
            config_constraints=[(lambda config: config["x"], ">=", 0)],
        )
        # the low-cost start point x=-10 violates the config constraint, so it is rejected without a trial
        assert searcher.suggest("t0") is None
        assert searcher._result and not searcher._trial_proposed_by
        tune.run(
            lambda config: {"f1": 0.0, "f2": (config["x"] - 7) ** 2},
            config=space,
            search_alg=searcher,
            lexico_objectives=lexico,
            num_samples=3,
            use_ray=False,
            **kwargs,
        )
        assert searcher.lexico_objectives is not None
        assert searcher.metric == kwargs.get("metric", "f1")


def test_rejected_config_markers_do_not_hide_completed_trials():
    from flaml import tune

    space = {"x": tune.uniform(-10, 10)}
    lexico = {"metrics": ["f1", "f2"], "modes": ["min", "min"], "tolerances": {"f1": 0}, "targets": {"f1": 0}}

    def evaluate(config):
        return {"f1": 0.0, "f2": (config["x"] - 7) ** 2}

    searcher = CFO(
        metric="f1",
        mode="min",
        space=space,
        points_to_evaluate=[{"x": -10.0}, {"x": 5.0}],
        config_constraints=[(lambda config: config["x"], ">=", 0)],
    )
    assert searcher.suggest("t0") is None
    # a feasible config follows the rejected one
    analysis = tune.run(evaluate, config=space, search_alg=searcher, num_samples=3, use_ray=False)
    assert any(trial.last_result.get("f2") is not None for trial in analysis.trials)
    assert searcher._has_run_trials()
    # attaching objectives would restart the search and drop those trials
    with pytest.raises(ValueError, match="already run trials"):
        tune.run(evaluate, config=space, search_alg=searcher, lexico_objectives=lexico, num_samples=1, use_ray=False)

    # an evaluation that replaces the placeholder of a rejected config is a trial
    searcher = CFO(
        metric="f1",
        mode="min",
        space=space,
        low_cost_partial_config={"x": -10.0},
        config_constraints=[(lambda config: config["x"], ">=", 0)],
    )
    assert searcher.suggest("t0") is None
    assert not searcher._has_run_trials()
    (signature,) = searcher._config_constraint_signatures
    searcher._trial_signatures["t1"] = signature
    searcher.on_trial_complete("t1", {"f1": 0.0, "config": {"x": -10.0}})
    assert not searcher._config_constraint_signatures
    assert searcher._has_run_trials()
    # resetting the search drops the markers with the results
    searcher.suggest("t2")
    searcher._init_search()
    assert searcher._result == {} and searcher._config_constraint_signatures == set()


@pytest.mark.parametrize("searcher, counts", [("CFO", False), ("RandomSearch", True)])
@pytest.mark.parametrize("change", ["objectives", "metric", None])
def test_failed_trial_counts_as_run_only_for_random_search(searcher, counts, change):
    import flaml
    from flaml import tune

    objectives = {
        "metrics": ["loss", "score"],
        "modes": ["min", "max"],
        "tolerances": {"loss": 0, "score": 0},
        "targets": {"loss": 0, "score": 1},
    }

    def fail(config):
        raise RuntimeError("no result")

    # the searcher has the objectives from the start, unless the second call adds them
    configured = {} if change == "objectives" else {"lexico_objectives": objectives}
    search_alg = getattr(flaml, searcher)(metric="loss", mode="min", space={"x": tune.uniform(0, 1)}, **configured)
    with pytest.raises(RuntimeError, match="no result"):
        tune.run(fail, search_alg=search_alg, num_samples=1, use_ray=False)
    assert search_alg._has_run_trials() == counts

    def run():
        kwargs = {"objectives": {"lexico_objectives": objectives}, "metric": {"metric": "score"}}.get(change, {})
        return tune.run(
            lambda config: {"loss": 0.5, "score": config["x"]},
            search_alg=search_alg,
            num_samples=2,
            use_ray=False,
            **kwargs,
        )

    if counts and change:
        # it ignores that the trial is complete, so its objectives and metric can't change any more
        with pytest.raises(ValueError, match="already run trials"):
            run()
        assert (search_alg.metric, search_alg.mode) == ("loss", "min")
    else:
        assert len(run().trials) == 2
        assert (search_alg.metric, search_alg.mode) == (("score", "max") if change == "metric" else ("loss", "min"))


def test_random_search_counts_every_suggested_config():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import RandomSearch

    def create(searcher, **kwargs):
        searcher = searcher(metric="loss", mode="min", space={"x": tune.uniform(0, 1)}, **kwargs)
        assert not searcher._has_run_trials()
        return searcher

    empty = {"points_to_evaluate": [{}], "allow_empty_config": True}
    for kwargs in ({}, {"points_to_evaluate": [{"x": 0.5}]}, empty):
        searcher = create(RandomSearch, **kwargs)
        assert searcher.suggest("t0") is not None
        assert searcher._has_run_trials()
        searcher.on_trial_complete("t0", error=True)
        assert searcher._has_run_trials()
    # a queued point that violates a config constraint isn't suggested
    searcher = create(
        RandomSearch, points_to_evaluate=[{"x": 0.2}], config_constraints=[(lambda config: config["x"], ">=", 0.5)]
    )
    assert searcher.suggest("t0") is None
    assert not searcher._has_run_trials()
    # the other searchers keep no result of an empty config, so it doesn't count
    searcher = create(CFO, **empty)
    assert searcher.suggest("t0") == {}
    searcher.on_trial_complete("t0", {"loss": 1.0, "config": {}})
    assert not searcher._has_run_trials()


@pytest.mark.parametrize("points", [None, [{"x": 0.5}]])
def test_cfo_suggests_the_empty_config_only_once(points):
    # without low-cost values, the start point of a restart is random, not the default values again
    from flaml import tune

    searcher = CFO(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        points_to_evaluate=points,
        metric_constraints=[("m", "<=", 1)],
        allow_empty_config=True,
    )
    configs = []
    for i in range(20):
        config = searcher.suggest(f"t{i}")
        if config is not None:
            configs.append(config)
            # the first three trials violate the constraint, so that no local search starts from them
            result = {"loss": 1.0 - 0.01 * i, "m": 5 if len(configs) <= 3 else 0, "config": config}
            searcher.on_trial_complete(f"t{i}", result)
    assert configs.count({}) == 1
    assert len({config["x"] for config in configs if config}) == len(configs) - 1 > 5


def _suggest_and_complete(searcher, n, result):
    configs = []
    for i in range(n):
        config = searcher.suggest(f"t{i}")
        if config is not None:
            configs.append(config)
            searcher.on_trial_complete(f"t{i}", {**result(config), "config": config})
    return configs


@pytest.mark.parametrize("points", [[{"x": 0.5}, {}], [{}, {"x": 0.5}]])
@pytest.mark.parametrize("rewards", [None, [1.0]])
def test_cfo_starts_no_local_search_from_the_empty_config(points, rewards):
    from flaml import tune

    if rewards and not points[0]:
        pytest.skip("An empty config can't have a reward.")
    searcher = CFO(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        points_to_evaluate=points,
        evaluated_rewards=rewards,
        allow_empty_config=True,
    )
    # the default values are the best, so the local search starts from the other point
    configs = _suggest_and_complete(searcher, 10, lambda config: {"loss": 1 + config["x"] if config else 0.0})
    assert configs.count({}) == 1
    assert len(configs) > 5
    if rewards:
        # the first config after the empty one comes from the local search
        assert searcher._thread_count == 2 and abs(configs[1]["x"] - 0.5) <= 0.1 + 1e-9


def test_empty_config_is_suggested_again_when_asked_for():
    from flaml import tune

    kwargs = {"metric": "loss", "mode": "min", "allow_empty_config": True}
    # points given by the user
    searcher = CFO(space={"x": tune.uniform(0, 1)}, points_to_evaluate=[{}, {}, {"x": 0.75}], **kwargs)
    assert _suggest_and_complete(searcher, 3, lambda config: {"loss": 1.0}) == [{}, {}, {"x": 0.75}]
    # another metric starts a new search
    searcher.set_search_properties("score", "max")
    assert searcher.suggest("new") == {}
    # there is nothing to tune
    for space in ({}, {"x": 1}):
        for searcher in (BlendSearch(space=space, **kwargs), CFO(space=space, **kwargs)):
            assert _suggest_and_complete(searcher, 4, lambda config: {"loss": 1.0}) == [{}] * 4


def test_random_search_forgets_its_suggestions_only_when_it_is_reset():
    from flaml import tune
    from flaml.tune.searcher.blendsearch import RandomSearch

    searcher = RandomSearch(metric="loss", mode="min", space={"x": tune.uniform(0, 1)})
    searcher.suggest("t0")
    restored = pickle.loads(pickle.dumps(searcher))
    assert restored._has_run_trials()
    # one saved by an earlier version doesn't know whether it has suggested a config
    del restored._has_suggested
    assert not restored._has_run_trials()
    assert restored.suggest("t1") is not None
    assert restored._has_run_trials()
    # another metric restarts the search
    searcher.set_search_properties("score", "max")
    assert not searcher._has_run_trials()
    assert searcher.suggest("t1") is not None
    assert searcher._has_run_trials()


def test_queued_evaluated_rewards_count_as_trials():
    from flaml import tune

    lexico = {"metrics": ["f1", "f2"], "modes": ["min", "min"], "tolerances": {"f1": 0}, "targets": {"f1": 0}}
    # no space yet, so the rewards wait in a queue until the search starts
    searcher = CFO(metric="f1", mode="min", points_to_evaluate=[{"x": 1.0}], evaluated_rewards=[3.0])
    assert searcher._has_run_trials()
    with pytest.raises(ValueError, match="already run trials"):
        tune.run(
            lambda config: {"f1": 0.0, "f2": config["x"] ** 2},
            config={"x": tune.uniform(-10, 10)},
            search_alg=searcher,
            lexico_objectives=lexico,
            num_samples=1,
            use_ray=False,
        )


def test_lexico_objectives_given_to_tune_run_reach_the_searcher():
    from flaml import BlendSearch, tune
    from flaml.tune.searcher.blendsearch import RandomSearch
    from flaml.tune.searcher.cfo_cat import CFOCat
    from flaml.tune.searcher.suggestion import ConcurrencyLimiter

    def lexico(modes=("min", "min")):
        return {"metrics": ["f1", "f2"], "modes": list(modes), "tolerances": {"f1": 0}, "targets": {"f1": 0}}

    space = {"x": tune.uniform(-10, 10)}

    def run(searcher, lexico_objectives, **kwargs):
        return tune.run(
            lambda config: {"f1": 0.0, "f2": (config["x"] - 7) ** 2},
            config=space,
            search_alg=searcher,
            lexico_objectives=lexico_objectives,
            num_samples=20,
            **kwargs,
        )

    def f2_values(analysis):
        return [trial.last_result["f2"] for trial in analysis.trials]

    # f1 is constant, so only f2 can guide the search
    expected = f2_values(run(CFO(low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico()), lexico()))
    assert f2_values(run(CFO(low_cost_partial_config={"x": -10.0}), lexico())) == expected
    # a searcher with its space already set gets the objectives too
    late = CFO(space=space, low_cost_partial_config={"x": -10.0})
    assert f2_values(run(late, lexico())) == expected
    assert late._ls.lexico_objectives["metrics"] == ["f1", "f2"]
    # so does a wrapped searcher; a given metric is used, with the mode of that objective
    wrapped = CFO(low_cost_partial_config={"x": -10.0})
    run(ConcurrencyLimiter(wrapped, max_concurrent=1), lexico(("max", "min")), metric="f2")
    assert (wrapped.metric, wrapped.mode) == ("f2", "min")
    # without a metric, the first objective and its mode
    wrapped = CFO(low_cost_partial_config={"x": -10.0})
    run(ConcurrencyLimiter(wrapped, max_concurrent=1), lexico(("max", "min")))
    assert (wrapped.metric, wrapped.mode) == ("f1", "max")
    assert wrapped._ls.lexico_objectives["modes"] == ["max", "min"]
    # without lexico_objectives in tune.run, those of the searcher rank the trials
    ranking = CFO(low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    analysis = run(ranking, None)
    assert f2_values(analysis) == expected and analysis.best_result["f2"] == min(expected)
    # the analysis reads the searcher's own dict, so it sees tolerances the search sees
    assert analysis.lexico_objectives is ranking.lexico_objectives
    # also those of a CFO subclass
    cat = CFOCat(low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    analysis = run(cat, None)
    assert analysis.best_result["f2"] == min(f2_values(analysis))
    # a metric given to tune.run takes its mode from the searcher's objectives
    inherited = CFO(low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico(("max", "min")))
    run(inherited, None, metric="f2")
    assert (inherited.metric, inherited.mode) == ("f2", "min")

    # the caller's dict is not changed, and the searcher and its local search share the filled-in copy
    objectives = {"metrics": ["f1", "f2"]}
    bare = CFO(low_cost_partial_config={"x": -10.0})
    run(bare, objectives)
    assert objectives == {"metrics": ["f1", "f2"]}
    assert bare._ls.lexico_objectives == {
        "metrics": ["f1", "f2"],
        "modes": ["min", "min"],
        "tolerances": {"f1": 0, "f2": 0},
        "targets": {"f1": -float("inf"), "f2": -float("inf")},
    }
    assert bare.lexico_objectives is bare._ls.lexico_objectives
    # also with the local searches the searcher creates
    local = bare._ls.create({"x": 0.0}, {"f1": 0.0, "f2": 1.0}, 1.0, bare._ls.space)
    assert local.lexico_objectives is bare.lexico_objectives
    created = CFO(space=space, lexico_objectives=objectives)
    created.lexico_objectives["tolerances"]["f1"] = 0.5
    assert created._ls.lexico_objectives["tolerances"]["f1"] == 0.5

    # a CFO subclass also takes objectives given to tune.run, with or without its own
    cat = CFOCat(low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    run(cat, lexico())
    cat = CFOCat(low_cost_partial_config={"x": -10.0})
    run(cat, lexico())
    assert type(cat._ls).__name__ == "FLOW2Cat"
    assert cat._ls.lexico_objectives is cat.lexico_objectives
    cat_local = cat._ls.create({"x": 0.0}, {"f1": 0.0, "f2": 1.0}, 1.0, cat._ls.space)
    assert cat_local.lexico_objectives is cat.lexico_objectives

    # the searcher's own metric, if an objective, takes the objective's mode
    own = CFO(metric="f2", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico(("min", "max")))
    run(own, None)
    assert (own.metric, own.mode) == ("f2", "max")
    # also with a mode alone, which is checked against the searcher's metric
    own = CFO(metric="f2", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    run(own, None, mode="min")
    assert (own.metric, own.mode) == ("f2", "min")
    with pytest.raises(ValueError, match="mode 'max' differs from the mode 'min' of 'f2'"):
        run(CFO(metric="f2", lexico_objectives=lexico()), None, mode="max")
    # a searcher mode that differs from the objective's mode raises in every call form
    for kwargs in [{}, {"metric": "f2"}, {"mode": "min"}]:
        conflicting = CFO(metric="f2", mode="max", lexico_objectives=lexico())
        with pytest.raises(ValueError, match="the mode of search_alg 'max' differs from the mode 'min' of 'f2'"):
            run(conflicting, None, **kwargs)

    # the searcher's own metric may be one that isn't an objective when it is given; it keeps its mode or
    # takes a given one. Without a given metric, a searcher that has run trials keeps it too
    def report_loss(config):
        return {"loss": 1.0, "f1": 0.0, "f2": (config["x"] - 7) ** 2}

    for kwargs, expected_mode in [({"metric": "loss"}, "min"), ({"metric": "loss", "mode": "max"}, "max")]:
        own = CFO(metric="loss", mode="min", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
        tune.run(report_loss, config=space, search_alg=own, num_samples=3, **kwargs)
        assert (own.metric, own.mode) == ("loss", expected_mode)
        tune.run(report_loss, config=space, search_alg=own, num_samples=5)
        assert (own.metric, own.mode) == ("loss", expected_mode)
    # but a new searcher whose metric isn't an objective uses the first objective, with the objectives given
    # again or not, so that the evaluation only needs to report the objectives
    for objectives in [lexico(), None]:
        own = CFO(metric="loss", mode="min", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
        run(own, objectives)
        assert (own.metric, own.mode) == ("f1", "min")
    # also with a mode alone: a new searcher uses the first objective, whose mode the given one must match,
    # while a used searcher keeps its own metric, and a different mode for it would restart the search
    own = CFO(metric="loss", mode="min", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    run(own, None, mode="min")
    assert (own.metric, own.mode) == ("f1", "min")
    with pytest.raises(ValueError, match="mode 'max' differs from the mode 'min' of 'f1'"):
        run(CFO(metric="loss", mode="min", lexico_objectives=lexico()), None, mode="max")
    used = CFO(metric="loss", mode="min", low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
    tune.run(report_loss, config=space, search_alg=used, num_samples=3, metric="loss")
    tune.run(report_loss, config=space, search_alg=used, num_samples=5, mode="min")
    assert (used.metric, used.mode) == ("loss", "min")
    with pytest.raises(ValueError, match="search_alg has already run trials with metric 'loss' and mode 'min'"):
        tune.run(report_loss, config=space, search_alg=used, num_samples=7, mode="max")
    # when tune.run attaches its objectives, a searcher metric that isn't an objective is replaced by the
    # first objective, so the evaluation only needs to report the objectives; an objective is kept
    for metric, expected in [("loss", ("f1", "min")), ("f2", ("f2", "min"))]:
        attached = CFO(metric=metric, mode="min", low_cost_partial_config={"x": -10.0})
        run(attached, lexico())
        assert (attached.metric, attached.mode) == expected
    with pytest.raises(ValueError, match="metric 'loss' is not one of the lexico_objectives"):
        run(CFO(metric="loss", mode="min", low_cost_partial_config={"x": -10.0}), lexico(), metric="loss")

    # running a used searcher again, with the same objectives or none, doesn't reset it
    for objectives, metric in [(lexico(), "f2"), (None, "f1"), (lexico(), None)]:
        used = CFO(metric=metric, low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico())
        run(used, None)
        pool = used._search_thread_pool
        run(used, objectives, **({"metric": metric} if metric else {}))
        assert used._search_thread_pool is pool
        assert used.metric == (metric or "f1")
    # also when tune.run gives the objectives and the same non-first metric on both calls
    for kwargs in [{"metric": "f2", "mode": "min"}, {"metric": "f2"}, {}]:
        used = CFO(low_cost_partial_config={"x": -10.0})
        run(used, lexico(), **kwargs)
        pool, first_results = used._search_thread_pool, dict(used._result)
        run(used, lexico(), **kwargs)
        assert used._search_thread_pool is pool
        assert first_results.items() <= used._result.items()
        assert used.metric == kwargs.get("metric", "f1")
    # a used searcher whose metric or mode would change raises instead of restarting its search
    used = CFO(metric="f1", space=space, low_cost_partial_config={"x": -10.0}, lexico_objectives=lexico(("max", "min")))
    config = used.suggest("t0")
    used.on_trial_complete("t0", {"f1": 0.0, "f2": 1.0, "config": config})
    pool = used._search_thread_pool
    with pytest.raises(ValueError, match="restarts the search"):
        run(used, None)
    with pytest.raises(ValueError, match="restarts the search"):
        run(used, None, metric="f2")
    assert used._search_thread_pool is pool
    # the metric tune.run would use can't be training_iteration
    with pytest.raises(ValueError, match="training_iteration is reserved"):
        run(CFO(metric="training_iteration", lexico_objectives={"metrics": ["f1", "training_iteration"]}), None)
    # nor any later objective, given by tune.run or the searcher's own
    later = {"metrics": ["f1", "training_iteration"]}
    for searcher, objectives in [
        (CFO(low_cost_partial_config={"x": -10.0}), later),
        (CFO(lexico_objectives=later), None),
    ]:
        with pytest.raises(ValueError, match="training_iteration is reserved"):
            run(searcher, objectives)

    used = CFO(low_cost_partial_config={"x": -10.0})
    run(used, None, metric="f2", mode="min")
    # RandomSearch samples without recording them like CFO does
    used_random = RandomSearch(low_cost_partial_config={"x": -10.0})
    run(used_random, None, metric="f2", mode="min")
    for searcher, objectives, message in [
        (used, lexico(), "has already run trials"),
        (used_random, lexico(), "has already run trials"),
        (CFO(lexico_objectives=lexico()), lexico(("min", "max")), "differs from"),
        (BlendSearch(), lexico(), "must be CFO"),
        (BlendSearch(lexico_objectives=lexico()), None, "only CFO and its subclasses"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(searcher, objectives)
    for kwargs, message in [
        ({"metric": "other"}, "is not one of the lexico_objectives"),
        ({"metric": "f2", "mode": "max"}, "differs from the mode"),
        # a mode alone is checked against the metric tune.run uses, the first objective
        ({"mode": "max"}, "differs from the mode 'min' of 'f1'"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(CFO(lexico_objectives=lexico()), None, **kwargs)
    # also when the metric is the searcher's own
    with pytest.raises(ValueError, match="differs from the mode"):
        run(CFO(metric="f1", lexico_objectives=lexico()), None, metric="f1", mode="max")


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, object])
def test_one_element_arrays_are_read_as_numbers(dtype):
    # both as the reported value and as the threshold
    from flaml.tune._objectives import _metric_constraint_violations

    def violations(value, sign, threshold):
        constraint = ("m", sign, np.array([threshold], dtype=dtype))
        return _metric_constraint_violations({"m": np.array([[value]], dtype=dtype)}, [constraint])

    assert violations(0, "<=", 1) == [-1]
    assert violations(0, ">=", 1) == [1]
    assert violations(1, ">=", 1) == [0]


@pytest.mark.parametrize("search_alg", ["BlendSearch", "CFO", "CFOCat", "RandomSearch"])
def test_search_alg_by_name(search_alg, monkeypatch):
    from flaml import tune
    from flaml.tune.searcher import blendsearch, cfo_cat

    searcher_class = getattr(cfo_cat if search_alg == "CFOCat" else blendsearch, search_alg)
    created = []
    init = searcher_class.__init__

    def record(self, *args, **kwargs):
        created.append(type(self))
        init(self, *args, **kwargs)

    monkeypatch.setattr(searcher_class, "__init__", record)
    analysis = tune.run(
        lambda config: {"loss": (config["x"] - 1) ** 2 + (config["c"] != "b")},
        config={"x": tune.uniform(-5, 5), "c": tune.choice(["a", "b", "c"])},
        metric="loss",
        mode="min",
        num_samples=5,
        search_alg=search_alg,
        use_ray=False,
    )
    assert created == [searcher_class]
    assert len(analysis.trials) == 5


if __name__ == "__main__":
    test_nested_run()
    test_nested_space()
    test_run_training_function_return_value()
    test_passing_search_alg()
    test_xgboost_bs()
