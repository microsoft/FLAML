"""Require: pip install flaml[test,ray]
"""
import logging
import math
import os
import pickle
import sys
import time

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


if __name__ == "__main__":
    test_nested_run()
    test_nested_space()
    test_run_training_function_return_value()
    test_passing_search_alg()
    test_xgboost_bs()
