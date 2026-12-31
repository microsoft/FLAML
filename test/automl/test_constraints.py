import re
import sys
from decimal import Decimal
from fractions import Fraction
from functools import partial
from urllib.error import URLError

import numpy as np
import pytest
from sklearn.datasets import fetch_openml
from sklearn.externals._arff import ArffException
from sklearn.model_selection import train_test_split

from flaml import tune
from flaml.automl import AutoML, size

dataset = "credit-g"


def test_metric_constraints():
    # impose metric constrains via "pred_time_limit"
    automl = AutoML()

    automl_settings = {
        "estimator_list": ["xgboost"],
        "task": "classification",
        "log_file_name": f"test/constraints_{dataset}.log",
        "n_jobs": 1,
        "log_type": "all",
        "retrain_full": "budget",
        "keep_search_state": True,
        "time_budget": 5,
        "pred_time_limit": 5.1e-05,
    }

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl.estimator_list)
    print(automl.search_space)
    print(automl.points_to_evaluate)
    config = automl.best_config.copy()
    config["learner"] = automl.best_estimator
    automl.trainable(config)
    print("metric constraints used in automl", automl.metric_constraints)

    analysis = tune.run(
        automl.trainable,
        automl.search_space,
        metric="val_loss",
        mode="min",
        low_cost_partial_config=automl.low_cost_partial_config,
        points_to_evaluate=automl.points_to_evaluate,
        cat_hp_cost=automl.cat_hp_cost,
        resource_attr=automl.resource_attr,
        min_resource=automl.min_resource,
        max_resource=automl.max_resource,
        time_budget_s=automl._state.time_budget,
        config_constraints=[(partial(size, automl._state.learner_classes), "<=", automl._mem_thres)],
        metric_constraints=automl.metric_constraints,
        num_samples=5,
    )
    if analysis.trials:
        print(analysis.trials[-1])


def custom_metric(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val,
    weight_train,
    *args,
):
    import time

    from sklearn.metrics import log_loss

    start = time.time()
    y_pred = estimator.predict_proba(X_val)
    pred_time = (time.time() - start) / len(X_val)
    val_loss = log_loss(y_val, y_pred, labels=labels, sample_weight=weight_val)
    y_pred = estimator.predict_proba(X_train)
    train_loss = log_loss(y_train, y_pred, labels=labels, sample_weight=weight_train)
    alpha = 0.5
    return val_loss * (1 + alpha) - alpha * train_loss, {
        "val_loss": val_loss,
        "val_train_loss_gap": val_loss - train_loss,
        "pred_time": pred_time,
    }


def test_metric_constraints_custom():
    automl = AutoML()
    # When you are providing a custom metric function, you can also specify constraints
    # on one or more of the metrics reported via the second object, i.e., a metrics_to_log dictionary,
    # returned by the custom metric function.
    # For example, in the following code, we add a constraint on the `pred_time` metrics and `val_train_loss_gap` metric
    # reported in `custom_metric` defined above, respectively.
    automl_settings = {
        "estimator_list": ["xgboost"],
        "task": "classification",
        "log_file_name": f"test/constraints_custom_{dataset}.log",
        "n_jobs": 1,
        "metric": custom_metric,
        "log_type": "all",
        "retrain_full": "budget",
        "keep_search_state": True,
        "time_budget": 1,
        "metric_constraints": [
            ("pred_time", "<=", 5.1e-05),
            ("val_train_loss_gap", "<=", 0.05),
        ],
    }

    try:
        X, y = fetch_openml(name=dataset, return_X_y=True)
    except (ArffException, ValueError, URLError):
        from sklearn.datasets import make_classification

        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
    print(automl.estimator_list)
    print(automl.search_space)
    print(automl.points_to_evaluate)
    print(f"Best minimization objective on validation data: {automl.best_loss:.4g}")
    print(
        "pred_time of the best config on validation data: {:.4g}".format(automl.metrics_for_best_config[1]["pred_time"])
    )
    print(
        "val_train_loss_gap of the best config on validation data: {:.4g}".format(
            automl.metrics_for_best_config[1]["val_train_loss_gap"]
        )
    )

    config = automl.best_config.copy()
    config["learner"] = automl.best_estimator
    automl.trainable(config)
    print("metric constraints in automl", automl.metric_constraints)

    analysis = tune.run(
        automl.trainable,
        automl.search_space,
        metric="val_loss",
        mode="min",
        low_cost_partial_config=automl.low_cost_partial_config,
        points_to_evaluate=automl.points_to_evaluate,
        cat_hp_cost=automl.cat_hp_cost,
        resource_attr=automl.resource_attr,
        min_resource=automl.min_resource,
        max_resource=automl.max_resource,
        time_budget_s=automl._state.time_budget,
        config_constraints=[(partial(size, automl._state.learner_classes), "<=", automl._mem_thres)],
        metric_constraints=automl.metric_constraints,
        num_samples=5,
    )
    if analysis.trials:
        print(analysis.trials[-1])


def _fit_with_metric(metric, metric_constraints, estimator_list=("lgbm",), **kwargs):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=list(estimator_list),
        n_jobs=1,
        seed=1,
        metric_constraints=metric_constraints,
        **{"verbose": 0, "eval_method": "holdout", **kwargs},
    )
    return automl


def _mean_as_scalar_array(losses, log_metrics):
    # the function gets the losses as the metric returned them
    return np.asarray(np.mean([loss.item() for loss in losses])), {}


@pytest.mark.parametrize(
    "eval_method, cv_score_agg_func", [("holdout", None), ("cv", None), ("cv", _mean_as_scalar_array)]
)
def test_custom_metric_with_scalar_array_loss(eval_method, cv_score_agg_func):
    from sklearn.datasets import make_classification

    def metric(*args):
        return np.array(0.1), {}

    X, y = make_classification(n_samples=60, n_features=5, random_state=0)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=["lrl1"],
        eval_method=eval_method,
        n_splits=3,
        cv_score_agg_func=cv_score_agg_func,
        max_iter=2,
        n_jobs=1,
        verbose=0,
    )
    assert automl.model is not None
    assert automl.best_loss == pytest.approx(0.1)


def test_best_model_satisfies_metric_constraints():
    def metric(X_val, y_val, estimator, *args):
        n_trees = estimator.params["n_estimators"]
        return n_trees, {"n_trees": n_trees}

    def best_n_trees(metric_constraints):
        automl = _fit_with_metric(
            metric, metric_constraints, max_iter=4, starting_points={"lgbm": [{"n_estimators": 4}, {"n_estimators": 8}]}
        )
        assert automl.model.estimator.n_estimators == automl.best_config["n_estimators"]
        return automl.best_config["n_estimators"]

    assert best_n_trees([]) == 4
    assert best_n_trees([("n_trees", ">=", 5)]) >= 5


def test_best_estimator_satisfies_metric_constraints():
    def metric(X_val, y_val, estimator, *args):
        is_lgbm = type(estimator).__name__ == "LGBMEstimator"
        return (0.0, {"ok": 0}) if is_lgbm else (1.0, {"ok": 1})

    assert _fit_with_metric(metric, [], ["lgbm", "rf"], max_iter=6).best_estimator == "lgbm"
    assert _fit_with_metric(metric, [("ok", ">=", 1)], ["lgbm", "rf"], max_iter=6).best_estimator == "rf"


def test_non_finite_loss_is_never_the_best(caplog, monkeypatch):
    from flaml.automl.logger import logger

    monkeypatch.setattr(logger, "propagate", True)
    losses = iter([float("nan"), float("inf")])

    def metric(X_val, y_val, estimator, *args):
        # the first two trials, with NaN and infinite losses, are the only ones that satisfy "ok"
        loss = next(losses, None)
        return (loss, {"ok": 1}) if loss is not None else (1.0, {"ok": 0})

    # verbose=2 shows warnings
    automl = _fit_with_metric(metric, [("ok", ">=", 1)], max_iter=4, verbose=2)
    assert automl.best_loss == 1.0
    assert "No trial satisfied metric_constraints" in caplog.text

    # without a search, the constraints aren't checked
    _fit_with_metric(metric, [("ok", ">=", 1)], max_iter=1, verbose=2)
    assert "metric_constraints are not checked when max_iter < 2" in caplog.text


@pytest.mark.parametrize("metric_constraints", [None, [("n_trees", ">=", 1)]])
@pytest.mark.parametrize(
    "offset",
    [Fraction(1, 2), 10**20, Decimal("0.5"), -(10**400)],
    ids=["fraction", "1e20", "decimal", "int_beyond_float"],
)
def test_custom_loss_of_any_real_type(offset, metric_constraints):
    # a custom metric can return any real number, also one that np.isfinite rejects
    def metric(X_val, y_val, estimator, *args):
        n_trees = estimator.params["n_estimators"]
        return offset + n_trees, {"n_trees": n_trees}

    # with a constraint that every trial satisfies, the loss is penalized by nothing and checked as is
    automl = _fit_with_metric(metric, metric_constraints, max_iter=3)
    assert automl.best_loss == offset + automl.model.estimator.n_estimators


@pytest.mark.parametrize(
    "better, worse", [(Decimal("0.1"), Decimal("0.2")), (-(10**400), 0.5)], ids=["decimal", "int_beyond_float"]
)
def test_loss_of_any_real_type_with_two_learners(better, worse):
    # the time for the worse learner to catch up is estimated from the losses and the times, which are floats
    def metric(X_val, y_val, estimator, *args):
        return (better if type(estimator).__name__ == "LGBMEstimator" else worse), {}

    automl = _fit_with_metric(metric, None, ["lgbm", "rf"], max_iter=6)
    assert automl.best_estimator == "lgbm"
    assert automl.best_loss_per_estimator == {"lgbm": better, "rf": worse}


@pytest.mark.parametrize("target", [Decimal("0.05"), -(10**400)], ids=["decimal", "int_beyond_float"])
def test_metric_target_of_any_real_type(target):
    # AutoML sets its best loss as the target, and BlendSearch estimates from it when each thread catches up
    from flaml.tune.searcher.blendsearch import BlendSearch

    search = BlendSearch(metric="loss", mode="min", space={"x": tune.uniform(0, 1)}, low_cost_partial_config={"x": 0.2})
    search.set_search_properties(metric_target=target)
    completed = 0
    for i in range(12):
        config = search.suggest(f"t{i}")
        if config is not None:
            completed += 1
            result = {"loss": 1.0 - i / 20, "time_total_s": 1.0 + i, "config": config}
            search.on_trial_complete(f"t{i}", result)
    assert completed >= 4
    # none of the losses reaches the target
    assert search._metric_target <= 0.05


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("threshold", [None, 1.0, 0.1], ids=["unconstrained", "satisfied", "violated"])
def test_decimal_losses_search_like_floats(searcher, mode, threshold):
    # the searchers compute with floats, which a Decimal doesn't mix with
    from flaml.tune.searcher import blendsearch

    def run(number):
        search = getattr(blendsearch, searcher)(
            metric="loss",
            mode=mode,
            space={"x": tune.uniform(0, 1)},
            low_cost_partial_config={"x": 0.2},
            **({} if threshold is None else {"metric_constraints": [("m", "<=", threshold)]}),
        )
        losses = [number(loss) for loss in ("0.5", "0.4", "0.6", "0.3", "0.7", "0.2")]
        configs = []
        for i in range(30):
            trial_id = f"trial_{i}"
            config = search.suggest(trial_id)
            configs.append(config)
            if config is None:
                continue
            loss = losses.pop(0)
            result = {"loss": loss, "m": 0.5, "time_total_s": 1.0, "training_iteration": 1, "config": config}
            search.on_trial_result(trial_id, dict(result))
            result["training_iteration"] = 2
            search.on_trial_complete(trial_id, result)
            # the result keeps the reported loss for the analysis
            assert result["loss"] is loss
            if not losses:
                break
        assert not losses
        local = [thread.obj_best1 for thread_id, thread in search._search_thread_pool.items() if thread_id]
        # a feasible completion starts the local search
        assert local or threshold == 0.1
        return configs, search._metric_target, local

    assert run(Decimal) == run(float)


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize("metric_constraints", [None, [("m", "<=", 1.0)]])
def test_successive_fraction_improvements_on_one_thread(searcher, metric_constraints):
    # the first objective replaces the float inf placeholder of the thread's best objective
    from flaml.tune.searcher import blendsearch

    kwargs = {"metric_constraints": metric_constraints} if metric_constraints else {}
    search = getattr(blendsearch, searcher)(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.2},
        **kwargs,
    )
    losses = []
    for i in range(20):
        trial_id = f"trial_{i}"
        config = search.suggest(trial_id)
        if config is None:
            continue
        losses.append(Fraction(100 - i, 2))
        search.on_trial_complete(trial_id, {"loss": losses[-1], "m": 0.5, "time_total_s": 1.0, "config": config})
    # the TypeError came at the fourth improvement
    assert len(losses) >= 4
    threads = [thread for thread_id, thread in search._search_thread_pool.items() if thread_id]
    assert any(thread.obj_best1 == min(losses) for thread in threads)


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
def test_incomparable_constraint_value_is_a_violation(searcher):
    # comparing a Decimal NaN raises InvalidOperation, and comparing pd.NA gives pd.NA, which isn't a Boolean;
    # the searcher counts both as a violation, like a float NaN, for intermediate and completed results
    import pandas as pd

    from flaml.tune.searcher import blendsearch

    search = getattr(blendsearch, searcher)(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.2},
        metric_constraints=[("m", "<=", 1.0)],
    )
    for i, (m, violated) in enumerate([(Decimal("NaN"), True), (Decimal("sNaN"), True), (pd.NA, True), (0.5, False)]):
        trial_id = f"trial_{i}"
        config = search.suggest(trial_id)
        result = {"loss": 1.0, "m": m, "time_total_s": 1.0, "training_iteration": 1, "config": config}
        search.on_trial_result(trial_id, result)
        assert (result["loss_lagrange"] > 1.0) == violated
        search.on_trial_complete(trial_id, {**result, "training_iteration": 2})


# np.longdouble has more digits than a float on Linux for x86-64, for example, but not on Windows
extended_precision = pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant, reason="np.longdouble is as precise as a float"
)


@pytest.mark.parametrize("flattened", [False, True], ids=["nested", "flattened"])
@pytest.mark.parametrize(
    "name, result, holds",
    [
        # a custom metric returns one val_loss to minimize and logs another, which the constraint is about
        ("val_loss", {"val_loss": 5.0, "metric_for_logging": {"val_loss": 0.2}}, True),
        ("val_loss", {"val_loss": 0.1, "metric_for_logging": {"val_loss": 0.9}}, False),
        ("val_loss", {"val_loss": 0.1, "metric_for_logging": {"gap": 0.9}}, True),
        ("val_loss", {"val_loss": 0.9}, False),
        ("gap", {"val_loss": 0.5, "metric_for_logging": {"gap": 0.1}}, True),
        ("gap", {"val_loss": 0.1, "metric_for_logging": {"gap": 0.9}}, False),
        ("gap", {"val_loss": 0.1, "metric_for_logging": {"gap": float("nan")}}, False),
        ("train/gap", {"val_loss": 0.5, "metric_for_logging": {"train": {"gap": 0.1}}}, True),
        ("train/gap", {"val_loss": 0.1, "metric_for_logging": {"train": {"gap": 0.9}}}, False),
        ("recall/1", {"val_loss": 0.5, "metric_for_logging": {"recall": {0: 0.9, 1: 0.1}}}, True),
        ("val_loss", {"val_loss": 0.1, "metric_for_logging": {0: {"gap": 0.9}}}, True),
        # AutoML measures pred_time itself, also if a custom metric logs its own
        ("pred_time", {"val_loss": 0.5, "pred_time": 0.1, "metric_for_logging": {"pred_time": 0.9}}, True),
        ("pred_time", {"val_loss": 0.1, "pred_time": 0.9, "metric_for_logging": {"pred_time": 0.1}}, False),
    ],
)
def test_search_and_selection_check_the_same_value(name, result, holds, flattened):
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune.searcher.blendsearch import CFO
    from flaml.tune.trial import flatten_dict

    constraint = (name, "<=", 0.2)
    # Ray Tune flattens the results it passes to a searcher
    result = flatten_dict(result) if flattened else result
    searcher = CFO(metric="val_loss", mode="min", space={"x": tune.uniform(0, 1)}, metric_constraints=[constraint])
    objective, satisfied, unknown = searcher._penalized_objective(result, update_penalty=False)
    assert not unknown
    assert satisfied == holds
    assert (objective == result["val_loss"]) == holds
    assert satisfies_metric_constraints(result, [constraint]) == holds


@pytest.mark.parametrize("name", ["val_loss", "n_trees"])
def test_automl_search_learns_from_a_logged_constraint(name):
    # more trees are better, but only the trials with at most 8 are feasible
    def metric(X_val, y_val, estimator, *args):
        n_trees = estimator.params["n_estimators"]
        return -n_trees, {name: n_trees}

    automl = _fit_with_metric(
        metric, [(name, "<=", 8)], max_iter=12, keep_search_state=True, starting_points={"lgbm": {"n_estimators": 8}}
    )
    state = automl._search_states["lgbm"]
    assert automl.best_config["n_estimators"] == 8
    results = [result for result in state.search_alg.searcher._result.values() if result]
    n_trees = [result["metric_for_logging"][name] for result in results]
    assert min(n_trees) <= 8 < max(n_trees)
    # the searcher tells the infeasible trials apart, although their val_loss is lower
    for result, n in zip(results, n_trees):
        assert (result["val_loss_lagrange"] > result["val_loss"]) == (n > 8)


def test_automl_selects_with_a_nested_logged_constraint():
    # random forest has the lower loss, but only extra trees satisfies the constraint
    def metric(X_val, y_val, estimator, *args):
        is_rf = "RandomForest" in type(estimator.estimator).__name__
        return 0.1 if is_rf else 0.2, {"group": {"gap": 0.9 if is_rf else 0.1}}

    automl = _fit_with_metric(metric, [("group/gap", "<=", 0.5)], max_iter=4, estimator_list=["rf", "extra_tree"])
    assert automl.best_estimator == "extra_tree"


@extended_precision
@pytest.mark.parametrize("bound", [1, 1.0, Decimal(1), Fraction(1), np.longdouble(1), np.float32(1)])
def test_constraint_keeps_the_digits_of_longdouble(bound):
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune._objectives import _metric_constraint_violations

    # as a float, it would be 1.0
    above = np.longdouble(1) + np.longdouble(2) ** -60
    for value, sign, threshold in ((above, "<=", bound), (bound, ">=", above)):
        constraint = ("m", sign, threshold)
        assert _metric_constraint_violations({"m": value}, [constraint]) == [2.0**-60]
        assert not satisfies_metric_constraints({"m": value}, [constraint])


@pytest.mark.parametrize(
    "score, valid, searchable",
    [
        (10**400, True, False),
        (Fraction(10**400, 3), True, False),
        (Decimal("1e400"), True, False),
        (1.5, True, True),
        (Fraction(1, 3), True, True),
        (float("inf"), False, False),
        (float("nan"), False, False),
        (Decimal("Infinity"), False, False),
        (Decimal("NaN"), False, False),
        ("1.0", False, False),
    ],
    ids=["int_beyond_float", "fraction_beyond_float", "decimal_beyond_float", "float", "fraction", "inf", "nan"]
    + ["decimal_inf", "decimal_nan", "str"],
)
def test_finite_score_is_checked_without_float_conversion(score, valid, searchable):
    # an int or Fraction beyond the float range is finite, and float() would round Decimal("1e400") to inf;
    # the searchers, which compute with floats, also need a finite float form
    from flaml.tune._objectives import _is_valid_score

    assert _is_valid_score(score) == valid
    assert _is_valid_score(score, float_finite=True) == searchable


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("metric_constraints", [None, [("m", "<=", 1.0)]])
def test_score_beyond_the_float_range_does_not_stop_the_search(searcher, mode, metric_constraints):
    # the searchers skip a score beyond the float range like inf, for intermediate and completed results,
    # while selecting the best trial accepts it; the next ordinary score sets the target
    from flaml.tune.searcher import blendsearch

    kwargs = {"metric_constraints": metric_constraints} if metric_constraints else {}
    search = getattr(blendsearch, searcher)(
        metric="loss",
        mode=mode,
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.2},
        **kwargs,
    )
    losses = [10**400, -(10**400), 3.0]
    for i in range(20):
        trial_id = f"trial_{i}"
        config = search.suggest(trial_id)
        if config is None:
            continue
        result = {"loss": losses.pop(0), "m": 0.5, "time_total_s": 1.0, "training_iteration": 1, "config": config}
        search.on_trial_result(trial_id, dict(result))
        search.on_trial_complete(trial_id, {**result, "training_iteration": 2})
        if not losses:
            break
    assert not losses
    assert search._metric_target == 3.0


@pytest.mark.parametrize(
    "loss, text",
    [(Fraction(1, 3), "3.3333e-01"), (Decimal("0.25"), "2.5000e-01"), (0.5, "5.0000e-01"), (10**400, str(10**400))],
    ids=["fraction", "decimal", "float", "int_beyond_float"],
)
def test_format_loss(loss, text):
    # Fraction has no "e" format before Python 3.12, and an int beyond the float range has no float
    from flaml.automl.automl import _format_loss

    assert _format_loss(loss) == text


@pytest.mark.parametrize("ensemble", [False, True])
def test_automl_with_losses_that_do_not_mix(ensemble):
    from flaml import AutoML

    losses = [np.int32(3), Decimal("1.5"), Fraction(5, 4), np.float32(1.375), Decimal("1.125"), 2]
    reported = []

    def metric(*args, **kwargs):
        reported.append(losses[len(reported) % len(losses)])
        return reported[-1], {}

    X = np.random.default_rng(0).normal(size=(60, 2))
    automl = AutoML()
    automl.fit(
        X,
        X[:, 0],
        task="regression",
        metric=metric,
        estimator_list=["rf", "extra_tree"],
        max_iter=6,
        time_budget=-1,
        eval_method="holdout",
        ensemble=ensemble,
        n_jobs=1,
        verbose=0,
    )
    assert {type(loss) for loss in reported} >= {Decimal, np.int32}
    assert automl.best_loss == Decimal("1.125")


def test_search_continues_when_loss_differences_overflow():
    # inf / inf gave a NaN weight for selecting the learner, which ended the search
    losses = []

    def metric(X_val, y_val, estimator, *args, **kwargs):
        losses.append(1.7e308 if "Extra" in type(estimator).__name__ else -1.7e308)
        return losses[-1], {}

    X = np.random.default_rng(0).normal(size=(60, 2))
    AutoML().fit(
        X,
        X[:, 0],
        task="regression",
        metric=metric,
        estimator_list=["rf", "extra_tree"],
        max_iter=8,
        time_budget=-1,
        eval_method="holdout",
        retrain_full=False,
        n_jobs=1,
        verbose=0,
    )
    assert len(set(losses)) == 2
    assert len(losses) == 8


def test_retained_model_is_checked_like_the_selection(monkeypatch):
    # a logged metric named trained_estimator is looked up in metric_for_logging for both
    from types import SimpleNamespace

    from flaml.automl.state import SearchState

    automl = AutoML()
    automl.mlflow_integration = SimpleNamespace(manual_log=True, _do_log_model=True, wait_model_futures=lambda: None)
    automl._log_type = "better"
    automl._state = SimpleNamespace(model_history=True, best_feasible=True, best_loss=0.5)
    retained = []
    search_state = SearchState.__new__(SearchState)
    search_state.metric_constraints = [("trained_estimator", "<=", 1)]
    monkeypatch.setattr(
        SearchState, "update", lambda self, result, time_used, retain_trial_model: retained.append(retain_trial_model)
    )
    result = {"val_loss": 0.4, "trained_estimator": object(), "metric_for_logging": {"trained_estimator": 0}}
    automl._update_search_state(search_state, result, 1.0)
    assert retained == [True]


@pytest.mark.parametrize(
    "result, satisfied",
    [
        ({"a": 1, "b": 2}, True),
        ({"a": 1.5, "b": 2}, False),
        ({"a": 1, "b": 1}, False),
        ({"metric_for_logging": {"a": 0, "b": 3}}, True),
        ({"b": 2}, False),
        ({"a": None, "b": 2}, False),
        ({"a": float("nan"), "b": 2}, False),
        # comparing a Decimal NaN raises InvalidOperation
        ({"a": Decimal("NaN"), "b": 2}, False),
        ({"metric_for_logging": {"a": 0, "b": Decimal("NaN")}}, False),
        # an unsigned value doesn't wrap around
        ({"a": np.uint8(0), "b": np.uint8(2)}, True),
        # comparing these with a threshold of another type raises, although the constraints hold
        ({"a": np.float32(0), "b": np.longdouble(2)}, True),
        # a logged metric goes before one of the same name in the result
        ({"a": 0, "b": 2, "metric_for_logging": {"a": 1.5}}, False),
        ({"a": 1.5, "b": 2, "metric_for_logging": {"a": 0}}, True),
        # a trial that is skipped for memory has no dictionary there
        ({"a": 0, "b": 2, "metric_for_logging": np.inf}, True),
        ({"b": 2, "metric_for_logging": np.inf}, False),
    ],
)
@pytest.mark.parametrize("thresholds", [(1, 2), (Fraction(1), Fraction(2)), (np.int8(1), np.uint8(2))])
def test_satisfies_metric_constraints(result, satisfied, thresholds):
    from flaml.automl.state import satisfies_metric_constraints

    constraints = [("a", "<=", thresholds[0]), ("b", ">=", thresholds[1])]
    assert satisfies_metric_constraints(result, constraints) == satisfied
    with pytest.raises(ValueError, match="must be '<=' or '>='"):
        satisfies_metric_constraints(result, [("a", "==", 1)])


def test_constraint_on_a_logged_validation_loss():
    # metric_constraints are documented to refer to metrics_to_log, so a val_loss that is logged there counts,
    # not the objective that the custom metric returns
    def metric(X_val, y_val, estimator, *args, **kwargs):
        n_estimators = estimator.params["n_estimators"]
        return float(n_estimators), {"val_loss": 1 / n_estimators, "pred_time": 0.0}

    automl = _fit_with_metric(metric, [("val_loss", "<=", 0.2)], max_iter=12, time_budget=-1)
    # the objective prefers fewer trees, and 4 would be the best of them
    assert automl.metrics_for_best_config[1]["val_loss"] == 0.2
    assert automl.best_loss == 5


def test_pred_time_constraint_reads_the_result():
    from flaml.automl.state import satisfies_metric_constraints

    result = {"pred_time": 2.0, "metric_for_logging": {"pred_time": 0.5}}
    assert not satisfies_metric_constraints(result, [("pred_time", "<=", 1.0)])


@pytest.mark.parametrize("hpo_method", ["cfo", "optuna"])
@pytest.mark.parametrize(
    "constraint",
    [
        ("val_loss", ">", 1),
        ("val_loss", "<="),
        ("val_loss", "<=", "1"),
        ("val_loss", "<=", float("nan")),
        ("val_loss", "<=", Decimal("NaN")),
        ("val_loss", "<=", Decimal("sNaN")),
        ("val_loss", "<=", np.array([float("nan")])),
        ("val_loss", "<=", np.array([0.5, 1.0])),
        ("val_loss", "<=", np.ma.masked),
        ("val_loss", "<=", 1, "ignore"),
        None,
        {},
    ],
)
def test_invalid_metric_constraint_raises_before_training(hpo_method, constraint):
    calls = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args, **kwargs):
        calls.append(1)
        return 0.0, {}

    X = np.arange(40.0).reshape(-1, 1)
    y = np.tile([0, 1], 20)
    # A valid Fraction threshold before the invalid item must not hide it.
    with pytest.raises(ValueError, match="must be a \\(metric, sign, threshold\\) tuple") as excinfo:
        AutoML().fit(
            X,
            y,
            task="classification",
            metric=metric,
            estimator_list=["lrl1"],
            hpo_method=hpo_method,
            max_iter=3,
            metric_constraints=[("pred_time", "<=", Fraction(1, 2)), constraint],
        )
    assert re.search(f"got {re.escape(repr(constraint))} in metric_constraints", str(excinfo.value))
    assert calls == []


@pytest.mark.parametrize(
    "threshold",
    [Fraction(9, 10), Decimal("0.9"), 10**20, 10**400, np.float32(2.0), np.array(0.9), np.array([0.9])],
    ids=["fraction", "decimal", "1e20", "1e400", "float32", "0d_array", "1d_array"],
)
@pytest.mark.parametrize("name", ["m", "val_loss"])
def test_metric_constraint_accepts_any_real_threshold(name, threshold):
    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args, **kwargs):
        # a nonzero loss, so that the search checks the val_loss constraint
        return 0.5, {"m": 0.5}

    X = np.arange(40.0).reshape(-1, 1)
    y = np.tile([0, 1], 20)
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        metric=metric,
        estimator_list=["lrl1"],
        max_iter=2,
        metric_constraints=[(name, "<=", threshold)],
    )
    assert automl.best_estimator == "lrl1"


@pytest.mark.parametrize(
    "loss, constraint",
    [
        # the violation 10**400 - 0.5 can't be a float
        (0.5, ("loss", ">=", 10**400)),
        # an integer subtraction works, but the float penalty would overflow
        (1, ("loss", ">=", 10**400)),
        # a zero value is compared too
        (0.0, ("loss", ">=", 10**400)),
        (0.0, ("loss", ">=", 1)),
        # the difference rounds to zero as a float
        (float(2**60), ("loss", ">=", 2**60 + 1)),
        (float(2**60), ("loss", "<=", 2**60 - 1)),
        # a float value with a violation too large for a float
        (-sys.float_info.max, ("loss", ">=", sys.float_info.max)),
        # a finite violation whose product with the penalty coefficient overflows
        (0.0, ("loss", ">=", 1e300)),
    ],
    ids=[
        "float-huge-int",
        "int-huge-int",
        "zero-huge-int",
        "zero-one",
        "rounds-to-zero-ge",
        "rounds-to-zero-le",
        "float-overflow",
        "weighted-overflow",
    ],
)
def test_search_handles_violated_extreme_threshold(loss, constraint):
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    config = searcher.suggest("t0")
    result = {"loss": loss, "config": config}
    searcher.on_trial_complete("t0", result)
    # the trial counts as infeasible, with a finite penalized objective, so it is still a valid result
    assert not searcher._metric_constraint_satisfied
    assert np.isfinite(result["loss_lagrange"])
    assert result["loss_lagrange"] >= loss
    assert searcher._valid_result(result)


def test_violation_is_exact():
    # float(2**60) against 2**60 + 1 is short by 1, not by the 0 that float subtraction gives
    from flaml.tune._objectives import _metric_constraint_violations
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(
        metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[("m", ">=", 2**60 + 1)]
    )
    assert _metric_constraint_violations({"m": float(2**60)}, [("m", ">=", 2**60 + 1)]) == [1.0]
    assert _metric_constraint_violations({"m": Fraction(1, 3)}, [("m", "<=", 0)]) == [1 / 3]
    config = searcher.suggest("t0")
    result = {"loss": 1.0, "m": float(2**60), "config": config}
    searcher.on_trial_complete("t0", result)
    # the infeasible loss of 1 doesn't beat a feasible loss of 1.1
    assert result["loss_lagrange"] > 1.1


@pytest.mark.parametrize(
    "value, sign, threshold, violation",
    [
        # as fractions, these would multiply an int32 by the denominator of 0.9, about 4.5e15
        (np.int32(0), ">=", 0.9, 0.9),
        (np.int8(3), "<=", 0.9, 2.1),
        (0.9, ">=", np.int32(3), 2.1),
        (np.int64(2**62), "<=", 0.5, 2.0**62),
        (np.uint8(2), "<=", 3 - 1.5, 0.5),
        # the difference is beyond the range of float32, but not of a float
        (np.float32(3e38), "<=", -3e38, 6e38),
        # NumPy can't compare or subtract these
        (np.int32(2), "<=", Decimal("1.5"), 0.5),
        (np.longdouble(2), "<=", Fraction(3, 2), 0.5),
        (np.float16(2), "<=", 10**400, None),
        (np.uint64(2), ">=", Decimal("1.5"), None),
        # rounded to float16, the threshold would be infinite too, and hold
        (np.float16("inf"), "<=", 1e5, float("inf")),
        (np.longdouble("-inf"), ">=", Fraction(3, 2), float("inf")),
        # a NaN has no size
        (np.longdouble("nan"), "<=", Decimal("1.5"), float("inf")),
    ],
)
def test_violation_of_numpy_numbers(value, sign, threshold, violation):
    from flaml.tune._objectives import _metric_constraint_violations

    [actual] = _metric_constraint_violations({"m": value}, [("m", sign, threshold)])
    if violation is None:
        assert actual <= 0
    else:
        assert actual == pytest.approx(violation, rel=1e-6)


@pytest.mark.parametrize("sign, holds", [(">=", False), ("<=", True)])
def test_numpy_float_is_compared_exactly(sign, holds):
    # np.float32(0.9) is a little less than 0.9, although NumPy 2 rounds 0.9 to float32 and finds them equal
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune.searcher.blendsearch import CFO

    value, constraint = np.float32(0.9), ("m", sign, 0.9)
    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    assert searcher._penalized_objective({"loss": 1.0, "m": value}, update_penalty=False)[1] == holds
    assert satisfies_metric_constraints({"m": value}, [constraint]) == holds


@pytest.mark.parametrize(
    "value, sign, threshold",
    [
        (np.float32(2**60), ">=", np.int64(2**60 + 1)),
        (np.float32(2**60), ">=", 2**60 + 1),
        (np.uint64(2**60 + 1), "<=", np.float32(2**60)),
        (np.float16(2048), ">=", 2049),
    ],
)
def test_numpy_float_is_compared_exactly_with_an_integer(value, sign, threshold):
    # NumPy would round the integer to the float, so that the constraint holds
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune.searcher.blendsearch import CFO

    constraint = ("m", sign, threshold)
    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    objective, satisfied, _ = searcher._penalized_objective({"loss": 1.0, "m": value}, update_penalty=False)
    assert objective > 1 and not satisfied
    assert not satisfies_metric_constraints({"m": value}, [constraint])


def _penalized_losses(values):
    # the penalized losses of trials with a loss of 1 and these values of m, under the constraint m <= 0
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[("m", "<=", 0)])
    objectives = []
    for i, m in enumerate(values):
        config = searcher.suggest(f"t{i}")
        result = {"loss": 1.0, "m": m, "config": config}
        searcher.on_trial_complete(f"t{i}", result)
        objectives.append(result["loss_lagrange"])
    assert np.isfinite(objectives).all()
    return objectives


@pytest.mark.parametrize(
    "larger, smaller",
    [
        (49e9, 39e9),
        (10**400, 10**100),
        (Decimal("1e400"), 10**100),
        (float("inf"), 1e100),
        (np.float32("inf"), 1e30),
    ],
    ids=["billions", "int_beyond_float", "decimal_beyond_float", "inf", "float32_inf"],
)
def test_penalty_keeps_the_order_of_large_violations(larger, smaller):
    # before a feasible trial the penalty coefficient is 1e10; violations of 49 and 39 billion
    # stay apart. The term approaches a cap, so the largest violations can tie, but never change places
    objectives = _penalized_losses([larger, smaller])
    assert objectives[0] > objectives[1] or smaller > 1e20 and objectives[0] == objectives[1]


@pytest.mark.parametrize("huge", [10**400, float("inf"), 1e300], ids=["int_beyond_float", "inf", "1e300"])
def test_huge_violation_keeps_later_trials_apart_from_feasible_ones(huge):
    # after the feasible first trial the coefficient starts at 1 and grows with the violations
    objectives = _penalized_losses([0, huge, 3e10, 2e10, 0])
    assert objectives[0] == objectives[4] == 1.0
    assert min(objectives[1:4]) > 1.0


MISSING = [{}, {"m": None}, {"m": float("nan")}, {"m": np.ma.masked}, {"m": np.array([None], dtype=object)}]


@pytest.mark.parametrize("mode", ["min", "max"])
@pytest.mark.parametrize("missing", MISSING, ids=["absent", "none", "nan", "masked", "array_of_none"])
def test_missing_constraint_value_is_a_violation_in_search_and_selection(missing, mode):
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune.searcher.blendsearch import CFO

    constraint = ("m", "<=", 0)
    assert not satisfies_metric_constraints(missing, [constraint])
    searcher = CFO(metric="loss", mode=mode, space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    penalties = []
    for i, values in enumerate([missing, {"m": 5.0}, {"m": 0.0}, missing, {"m": 5.0}]):
        # None if the search proposes a known config
        config = searcher.suggest(f"t{i}") or {"x": float(i)}
        result = {"loss": 1.0, "config": config, **values}
        searcher.on_trial_complete(f"t{i}", result)
        penalties.append((result["loss_lagrange"] - 1.0) * searcher._ls.metric_op)
        assert searcher._metric_constraint_satisfied == (i >= 2)
    # it counts more than the measured violation, before and after the first feasible trial, and doesn't
    # change the coefficient for the measured ones, which is 1 after the feasible trial
    assert penalties[0] == penalties[3] > penalties[1] > penalties[4] == 5.0
    assert penalties[2] == 0


@pytest.mark.parametrize("missing", MISSING, ids=["absent", "none", "nan", "masked", "array_of_none"])
def test_missing_value_of_a_skipped_constraint_is_not_penalized(missing, caplog):
    from flaml.automl.state import satisfies_metric_constraints
    from flaml.tune.searcher.blendsearch import CFO

    constraint = ("m", "<=", 0, "skip")
    assert satisfies_metric_constraints(missing, [constraint])
    for value in (5.0, "-1", np.array([-1, -1])):
        assert not satisfies_metric_constraints({"m": value}, [constraint])
    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    for i, (values, penalized) in enumerate([({"m": 5.0}, True), (missing, False)]):
        result = {"loss": 1.0, "config": searcher.suggest(f"t{i}") or {"x": float(i)}, **values}
        searcher.on_trial_complete(f"t{i}", result)
        assert (result["loss_lagrange"] > 1.0) == penalized
    assert searcher._metric_constraint_satisfied
    assert not _warnings(caplog)


@pytest.mark.parametrize("missing", [{}, {"gpu_memory": None}], ids=["absent", "none"])
@pytest.mark.parametrize("eval_method", ["holdout", "cv"])
@pytest.mark.parametrize("skip, best", [((), "rf"), (("skip",), "extra_tree")])
def test_automl_constraint_that_only_one_learner_reports(skip, best, eval_method, missing):
    def metric(X_val, y_val, estimator, *args, **kwargs):
        if type(estimator).__name__ == "ExtraTreesEstimator":
            return 0.1, dict(missing)
        return 0.2, {"gpu_memory": 4}

    constraints = [("gpu_memory", "<=", 8, *skip)]
    automl = _fit_with_metric(
        metric,
        constraints,
        ["rf", "extra_tree"],
        eval_method=eval_method,
        n_splits=3,
        max_iter=4,
        time_budget=-1,
        learner_selector="roundrobin",
    )
    assert automl.best_estimator == best
    assert automl.metric_constraints == constraints


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]


def test_missing_constraint_metric_is_named_in_one_warning(caplog):
    from flaml.tune.searcher.blendsearch import CFO

    constraints = [("m", "<=", 0), ("n", ">=", 1)]
    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=constraints)
    config = searcher.suggest("t0")
    # an intermediate report can lack a metric that the trial reports at its end
    searcher.on_trial_result("t0", {"loss": 1.0, "n": 2.0, "config": config})
    assert not _warnings(caplog)
    for i in range(2):
        searcher.on_trial_complete(f"t{i}", {"loss": 1.0, "n": 2.0, "config": config})
        config = searcher.suggest("t1")
    assert _warnings(caplog) == [
        "Trial result has no numeric value for 'm' in metric constraints; treating it as violated."
    ]


@pytest.mark.parametrize("searcher", ["CFO", "BlendSearch"])
def test_evaluated_rewards_are_not_penalized_for_other_metrics(searcher, caplog):
    # evaluated_rewards give only the objective, so the points can't show that the constraint is violated,
    # and the search goes on from them as without the constraint
    from flaml.tune.searcher import blendsearch

    def run(constraints):
        search = getattr(blendsearch, searcher)(
            metric="loss",
            mode="min",
            space={"x": tune.uniform(-5, 5)},
            low_cost_partial_config={"x": -5.0},
            points_to_evaluate=[{"x": 3.0}, {"x": 2.0}],
            evaluated_rewards=[1.0, 1.0],
            metric_constraints=constraints,
        )
        evaluated = [result[search._ls.metric] for result in search._result.values()]
        configs = []
        for i in range(6):
            config = search.suggest(f"t{i}")
            configs.append(config)
            if config is not None:
                result = {"loss": abs(config["x"]), "m": 0.5, "time_total_s": 1, "config": config}
                search.on_trial_complete(f"t{i}", result)
        return evaluated, configs

    evaluated, configs = run([("m", "<=", 1.0)])
    assert evaluated == [1.0, 1.0]
    assert (evaluated, configs) == run(None)
    assert not _warnings(caplog)


@pytest.mark.parametrize(
    "value, penalized",
    [({"default": 0.5, "m": 0.2}, False), ({"default": 0.5, "m": 2.0}, True), ({"default": 0.5}, True), (0.5, False)],
    ids=["satisfied", "violated", "missing", "reward_only"],
)
def test_nni_results_are_checked_against_the_constraints(monkeypatch, value, penalized):
    # an NNI trial can report other metrics with its reward; from a number, only the reward is known
    from flaml.tune.searcher import blendsearch

    # like the function of nni, which may not be installed
    monkeypatch.setattr(
        blendsearch, "extract_scalar_reward", lambda value: value["default"] if isinstance(value, dict) else value
    )
    tuner = blendsearch.BlendSearchTuner(
        metric="loss",
        mode="min",
        space={"x": tune.uniform(0, 1)},
        low_cost_partial_config={"x": 0.2},
        metric_constraints=[("m", "<=", 1.0)],
    )
    config = tuner.suggest("1")
    tuner.receive_trial_result(1, config, value)
    (result,) = tuner._result.values()
    assert result["loss"] == 0.5
    assert (result["loss_lagrange"] > 0.5) == penalized


def test_intermediate_results_are_penalized():
    # an infeasible intermediate report doesn't reach a local search as a plain loss
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[("m", "<=", 0)])
    searcher.suggest("t0")
    result = {"loss": 0.05, "m": 1.0}
    searcher.on_trial_result("t0", result)
    assert result["loss_lagrange"] > 0.2
    feasible = {"loss": 0.05, "m": 0.0}
    searcher.on_trial_result("t0", feasible)
    assert feasible["loss_lagrange"] == 0.05


@pytest.mark.parametrize("violation", [{"m": 5}, {}], ids=["constant", "missing"])
def test_cfo_leaves_an_infeasible_area_without_a_gradient(violation):
    from flaml.tune.searcher.blendsearch import CFO

    # every point with x < 0.3 gets the same penalty, so a local search that starts there can't find
    # the way out; the search has to try new start points until one is feasible
    for seed in range(5):
        searcher = CFO(
            metric="loss",
            mode="min",
            space={"x": tune.uniform(0, 1)},
            points_to_evaluate=[{"x": 0}],
            metric_constraints=[("m", "<=", 1)],
            seed=seed,
        )
        for i in range(60):
            config = searcher.suggest(f"t{i}")
            if config is not None:
                values = violation if config["x"] < 0.3 else {"m": 0}
                searcher.on_trial_complete(f"t{i}", {"loss": config["x"], "config": config, **values})
        assert searcher._metric_constraint_satisfied, seed


@pytest.mark.parametrize("start_value", [2.0, float(2**60)])
def test_cfo_moves_away_from_an_infeasible_categorical_start(start_value):
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    # a categorical start point that violates the constraint must still start the local search,
    # which is the only way CFO finds the feasible categories
    threshold = 1.0 if start_value == 2.0 else 2**60 - 1
    searcher = CFO(
        metric="loss",
        mode="min",
        space={"c": tune.choice(["a", "b", "c"])},
        low_cost_partial_config={"c": "a"},
        metric_constraints=[("m", "<=", threshold)],
    )
    suggested = []
    for i in range(12):
        config = searcher.suggest(f"t{i}")
        if config is None:
            continue
        suggested.append(config["c"])
        value = start_value if config["c"] == "a" else 0.5
        searcher.on_trial_complete(f"t{i}", {"loss": 1.0, "m": value, "config": config})
    assert suggested[0] == "a"
    assert set(suggested) - {"a"}
    assert searcher._metric_constraint_satisfied


@pytest.mark.parametrize(
    "loss, constraint",
    [(0.0, ("loss", "<=", 0)), (float(2**60), ("loss", "<=", 2**60)), (1, ("loss", "<=", 10**400))],
)
def test_search_satisfied_extreme_threshold(loss, constraint):
    from flaml import tune
    from flaml.tune.searcher.blendsearch import CFO

    searcher = CFO(metric="loss", mode="min", space={"x": tune.uniform(-5, 5)}, metric_constraints=[constraint])
    config = searcher.suggest("t0")
    result = {"loss": loss, "config": config}
    searcher.on_trial_complete("t0", result)
    assert searcher._metric_constraint_satisfied
    assert result["loss_lagrange"] == loss


def test_metric_constraints_on_metrics_to_log():
    # AutoML reports the metrics_to_log of a custom metric under "metric_for_logging"
    from sklearn.datasets import make_classification
    from sklearn.metrics import log_loss

    X, y = make_classification(n_samples=300, n_features=10, random_state=0)
    n_trees = []

    def metric(X_val, y_val, estimator, labels, X_train, y_train, *args):
        n_trees.append(estimator.params["n_estimators"])
        return log_loss(y_val, estimator.predict_proba(X_val), labels=labels), {"n_trees": n_trees[-1]}

    def search(metric_constraints):
        n_trees.clear()
        automl = AutoML()
        automl.fit(
            X,
            y,
            task="classification",
            metric=metric,
            estimator_list=["lgbm"],
            eval_method="holdout",
            max_iter=10,
            n_jobs=1,
            seed=1,
            verbose=0,
            metric_constraints=metric_constraints,
            keep_search_state=True,
        )
        return automl._search_states["lgbm"].search_alg.searcher, list(n_trees)

    _, unconstrained = search([])
    # a constraint that every trial satisfies leaves the search as it was
    assert search([("n_trees", ">=", 1)])[1] == unconstrained
    # the low-cost start has too few trees, later trials have enough
    searcher, trials = search([("n_trees", ">=", 5)])
    assert trials[0] < 5 <= max(trials)
    assert searcher._metric_constraint_satisfied


def test_pred_time_limit_does_not_change_metric_constraints():
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    constraints = [("val_loss", "<=", 1.0)]
    automl = AutoML(pred_time_limit=1e-3, eval_method="holdout", n_jobs=1)
    for pred_time_limit in [1e-3, 1.0]:
        automl.fit(
            X,
            y,
            task="classification",
            estimator_list=["lgbm"],
            max_iter=2,
            verbose=0,
            metric_constraints=constraints,
            pred_time_limit=pred_time_limit,
        )
        # only the limit of this fit applies
        assert automl.metric_constraints == [("val_loss", "<=", 1.0), ("pred_time", "<=", pred_time_limit)]
    assert constraints == [("val_loss", "<=", 1.0)]
    # the same for a limit set in the constructor
    for _ in range(2):
        automl.fit(X, y, task="classification", estimator_list=["lgbm"], max_iter=2, verbose=0)
        assert automl.metric_constraints == [("pred_time", "<=", 1e-3)]


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, object])
def test_one_element_arrays_are_read_as_numbers(dtype):
    # both as the reported value and as the threshold
    from flaml.automl.state import satisfies_metric_constraints

    def satisfied(value, sign, threshold):
        constraint = ("m", sign, np.array([threshold], dtype=dtype))
        return satisfies_metric_constraints({"m": np.array([[value]], dtype=dtype)}, [constraint])

    assert satisfied(0, "<=", 1)
    assert not satisfied(0, ">=", 1)
    assert satisfied(1, ">=", 1)


if __name__ == "__main__":
    test_metric_constraints()
    test_metric_constraints_custom()
