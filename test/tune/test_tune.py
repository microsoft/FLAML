"""Require: pip install flaml[test,ray]
"""
import logging
import math
import os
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
        for name, sign, threshold in constraints or []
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
    "constraint, message",
    [
        (("loss", "=>", 0), "must be '<=' or '>='"),
        (("loss", "<="), r"must be a \(metric, sign, threshold\) tuple"),
        (("loss", "<=", float("nan")), "must be a number other than NaN"),
        # Decimal.is_nan() recognizes a signaling NaN without converting it; float() of it would raise
        (("loss", "<=", Decimal("sNaN")), "must be a number other than NaN"),
        (("loss", "<=", "1"), "must be a number other than NaN"),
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


if __name__ == "__main__":
    test_nested_run()
    test_nested_space()
    test_run_training_function_return_value()
    test_passing_search_alg()
    test_xgboost_bs()
