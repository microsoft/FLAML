import copy
from time import sleep

import numpy as np
import pytest

from flaml import tune
from flaml.tune.searcher.blendsearch import CFO, BlendSearch

try:
    from ray import __version__ as ray_version

    assert ray_version >= "1.10.0"
    if ray_version.startswith("1."):
        from ray.tune import sample
    else:
        from ray.tune.search import sample

    use_ray = True
except (ImportError, AssertionError):
    from flaml.tune import sample

    use_ray = False


def define_search_space(trial):
    trial.suggest_float("a", 6, 8)
    trial.suggest_float("b", 1e-4, 1e-2, log=True)


def long_define_search_space(trial):
    sleep(1)
    return 3


def wrong_define_search_space(trial):
    return {1: 1}


def test_searchers():
    from flaml.tune import sample as flamlsample
    from flaml.tune.searcher.blendsearch import CFO, BlendSearch, RandomSearch
    from flaml.tune.searcher.suggestion import (
        ConcurrencyLimiter,
        OptunaSearch,
        Searcher,
    )

    searcher = Searcher()
    try:
        searcher = Searcher(metric=1, mode=1)
    except ValueError:
        # Mode must either be a list or string
        pass
    searcher = Searcher(metric=["m1", "m2"], mode=["max", "min"])
    searcher.set_search_properties(None, None, None)
    searcher.suggest = searcher.on_pause = searcher.on_unpause = lambda _: {}
    searcher.on_trial_complete = lambda trial_id, result, error: None
    searcher = ConcurrencyLimiter(searcher, max_concurrent=2, batch=True)
    searcher.on_trial_complete("t0")
    searcher.suggest("t1")
    searcher.suggest("t2")
    searcher.on_pause("t1")
    searcher.on_unpause("t1")
    searcher.suggest("t3")
    searcher.on_trial_complete("t1", {})
    searcher.on_trial_complete("t2", {})
    searcher.set_state({})
    print(searcher.get_state())
    import optuna

    config = {
        "a": optuna.distributions.UniformDistribution(6, 8),
        "b": optuna.distributions.LogUniformDistribution(1e-4, 1e-2),
    }
    searcher = OptunaSearch(["a", config["a"]], metric="m", mode="max")
    try:
        searcher.suggest("t0")
    except AttributeError:
        # 'list' object has no attribute 'items'
        pass
    searcher = OptunaSearch(
        config,
        points_to_evaluate=[{"a": 6, "b": 1e-3}],
        evaluated_rewards=[{"m": 2}],
        metric="m",
        mode="max",
    )
    try:
        searcher.add_evaluated_point({}, None, error=True)
    except ValueError:
        # nconsistent parameters set() and distributions {'b', 'a'}.
        pass
    try:
        searcher.add_evaluated_point({"a", 1, "b", 0.01}, None, pruned=True)
    except AttributeError:
        # 'set' object has no attribute 'keys'
        pass
    try:
        searcher.add_evaluated_point({"a": 1, "b": 0.01}, None, intermediate_values=[0.1])
    except ValueError:
        # `value` is supposed to be set for a complete trial.
        pass
    try:
        searcher = OptunaSearch(config, points_to_evaluate=1)
    except TypeError:
        # points_to_evaluate expected to be a list, got <class 'int'>
        pass
    try:
        searcher = OptunaSearch(config, points_to_evaluate=[1])
    except TypeError:
        # points_to_evaluate expected to include list or dict
        pass
    try:
        searcher = OptunaSearch(config, points_to_evaluate=[{"a": 1}])
    except ValueError:
        # Dim of point {'a': 1} and parameter_names {'a': UniformDistribution(high=8.0, low=6.0), 'b': LogUniformDistribution(high=0.01, low=0.0001)} do not match.
        pass
    try:
        searcher = OptunaSearch(config, points_to_evaluate=[{"a": 1, "b": 0.01}], evaluated_rewards=1)
    except TypeError:
        # valuated_rewards expected to be a list, got <class 'int'>.
        pass
    try:
        searcher = OptunaSearch(config, points_to_evaluate=[{"a": 1, "b": 0.01}], evaluated_rewards=[1, 2])
    except ValueError:
        # Dim of evaluated_rewards [1, 2] and points_to_evaluate [{'a': 1, 'b': 0.01}] do not match.
        pass
    config = {"a": sample.uniform(6, 8), "b": sample.loguniform(1e-4, 1e-2)}
    OptunaSearch.convert_search_space({"a": 1})
    try:
        OptunaSearch.convert_search_space({"a": {"grid_search": [1, 2]}})
    except ValueError:
        # Grid search parameters cannot be automatically converted to an Optuna search space.
        pass
    OptunaSearch.convert_search_space({"a": flamlsample.quniform(1, 3, 1)})
    try:
        searcher = OptunaSearch(
            config,
            points_to_evaluate=[{"a": 6, "b": 1e-3}],
            evaluated_rewards=[{"m": 2}],
            metric="m",
            mode="max",
        )
    except ValueError:
        # Optuna search does not support parameters of type `Float` with samplers of type `_Uniform`
        pass
    searcher = OptunaSearch(long_define_search_space, metric="m", mode="min")
    try:
        searcher.suggest("t0")
    except TypeError:
        # The return value of the define-by-run function passed in the `space` argument should be either None or a `dict` with `str` keys.
        pass
    searcher = OptunaSearch(wrong_define_search_space, metric="m", mode="min")
    try:
        searcher.suggest("t0")
    except TypeError:
        # At least one of the keys in the dict returned by the define-by-run function passed in the `space` argument was not a `str`.
        pass
    searcher = OptunaSearch(metric="m", mode="min")
    try:
        searcher.suggest("t0")
    except RuntimeError:
        # Trying to sample a configuration from OptunaSearch, but no search space has been defined.
        pass
    try:
        searcher.add_evaluated_point({}, 1)
    except RuntimeError:
        # Trying to sample a configuration from OptunaSearch, but no search space has been defined.
        pass
    searcher = OptunaSearch(define_search_space)
    try:
        searcher.suggest("t0")
    except RuntimeError:
        # Trying to sample a configuration from OptunaSearch, but the `metric` (None) or `mode` (None) parameters have not been set.
        pass
    try:
        searcher.add_evaluated_point({}, 1)
    except RuntimeError:
        # Trying to sample a configuration from OptunaSearch, but the `metric` (None) or `mode` (None) parameters have not been set.
        pass
    searcher = OptunaSearch(
        define_search_space,
        points_to_evaluate=[{"a": 6, "b": 1e-3}],
        # evaluated_rewards=[{'m': 2}], metric='m', mode='max'
        mode="max",
    )
    # searcher = OptunaSearch()
    # searcher.set_search_properties('m', 'min', define_search_space)
    searcher.set_search_properties("m", "min", config)
    searcher.suggest("t1")
    searcher.on_trial_complete("t1", None, False)
    searcher.suggest("t2")
    searcher.on_trial_complete("t2", None, True)
    searcher.suggest("t3")
    searcher.on_trial_complete("t3", {"m": np.nan})
    searcher.save("test/tune/optuna.pkl")
    searcher.restore("test/tune/optuna.pkl")
    with pytest.raises(ValueError, match="must be '<=' or '>='"):
        BlendSearch(metric="m", global_search_alg=searcher, metric_constraints=[("c", "<", 1)])
    searcher = BlendSearch(
        metric="m",
        global_search_alg=searcher,
        metric_constraints=[("c", "<=", 1)],
        points_to_evaluate=[{"a": 1, "b": 0.01}],
    )
    searcher.set_search_properties(
        metric="m2",
        config=config,
        time_budget_s=0,
    )
    c = searcher.suggest("t1")
    print("t1", c)
    c = searcher.suggest("t2")
    print("t2", c)
    c = searcher.suggest("t3")
    print("t3", c)
    searcher.on_trial_complete("t1", {"config": c}, True)
    searcher.on_trial_complete("t2", {"config": c, "m2": 1, "c": 2, "time_total_s": 1})
    config1 = config.copy()
    config1["_choice_"] = 0
    searcher._expand_admissible_region(
        lower={"root": [{"a": 0.5}, {"a": 0.4}]},
        upper={"root": [{"a": 0.9}, {"a": 0.8}]},
        space={"root": config1},
    )
    searcher = OptunaSearch(
        define_search_space,
        points_to_evaluate=[{"a": 6, "b": 1e-3}],
        metric=["a", "b"],
        mode=["max", "max"],
    )
    searcher.set_search_properties("m", "min", config)
    searcher.suggest("t1")
    searcher.on_trial_complete("t1", None, False)
    searcher.suggest("t2")
    searcher.on_trial_complete("t2", None, True)
    searcher.suggest("t3")
    searcher.on_trial_complete("t3", {"m": np.nan})
    searcher.save("test/tune/optuna.pkl")
    searcher.restore("test/tune/optuna.pkl")
    searcher = CFO(
        metric="m",
        mode="min",
        space=config,
        points_to_evaluate=[{"a": 7, "b": 1e-3}, {"a": 6, "b": 3e-4}],
        evaluated_rewards=[1, 1],
    )
    searcher.suggest("t1")
    searcher.suggest("t2")
    searcher.on_trial_result("t3", {})
    c = searcher.generate_parameters(1)
    searcher.receive_trial_result(1, c, {"default": 0})
    searcher.update_search_space(
        {
            "a": {
                "_value": [1, 2],
                "_type": "choice",
            },
            "b": {
                "_value": [1, 3],
                "_type": "randint",
            },
            "c": {
                "_value": [0.1, 3],
                "_type": "uniform",
            },
            "d": {
                "_value": [2, 8, 2],
                "_type": "quniform",
            },
            "e": {
                "_value": [2, 8],
                "_type": "loguniform",
            },
            "f": {
                "_value": [2, 8, 2],
                "_type": "qloguniform",
            },
            "g": {
                "_value": [0, 2],
                "_type": "normal",
            },
            "h": {
                "_value": [0, 2, 2],
                "_type": "qnormal",
            },
        }
    )
    np.random.seed(7654321)
    searcher = RandomSearch(
        space=config,
        points_to_evaluate=[{"a": 7, "b": 1e-3}, {"a": 6, "b": 3e-4}],
    )
    print(searcher.suggest("t1"))
    print(searcher.suggest("t2"))
    print(searcher.suggest("t3"))
    print(searcher.suggest("t4"))
    searcher.on_trial_complete({"t1"}, {})
    searcher.on_trial_result({"t2"}, {})
    np.random.seed(654321)
    searcher = RandomSearch(
        space=config,
        points_to_evaluate=[{"a": 7, "b": 1e-3}, {"a": 6, "b": 3e-4}],
    )
    print(searcher.suggest("t1"))
    print(searcher.suggest("t2"))
    print(searcher.suggest("t3"))
    searcher = RandomSearch(space={})
    print(searcher.suggest("t1"))
    searcher = BlendSearch(space={})
    print(searcher.suggest("t1"))
    from flaml import tune

    tune.run(lambda x: 1, config={}, mode="max", use_ray=use_ray, log_file_name="logs/searcher.log")
    searcher = BlendSearch(space=config, cost_attr="cost", cost_budget=10, metric="m", mode="min")
    analysis = tune.run(lambda x: {"cost": 2, "m": x["b"]}, search_alg=searcher, num_samples=10)
    assert len(analysis.trials) == 5


def test_no_optuna():
    import subprocess
    import sys

    code = """
import sys
sys.modules["optuna"] = None
import flaml.tune.searcher.suggestion as suggestion
assert suggestion.ot is None
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unresolved_search_space(caplog):
    import logging

    from flaml import tune
    from flaml.tune.searcher.blendsearch import BlendSearch

    if caplog is not None:
        caplog.set_level(logging.INFO)

    BlendSearch(metric="loss", mode="min", space={"lr": tune.uniform(0.001, 0.1), "depth": tune.randint(1, 10)})
    try:
        text = caplog.text
    except AttributeError:
        text = ""
    assert (
        "unresolved search space" not in text and text
    ), "BlendSearch should not produce warning about unresolved search space"


def test_flow2_reach_mixed_type_incumbents():
    """Regression test for #903.

    FLOW2.reach() must return False instead of raising TypeError when conditional choice parameters lead to mixed-type incumbents.
    """
    from flaml.tune.searcher.flow2 import FLOW2

    f1 = FLOW2.__new__(FLOW2)
    f1.best_config = {"x": 1.0}
    f1.incumbent = {"x": 1.0}
    f1._resource = None
    f1._unordered_cat_hp = {}
    f1._tunable_keys = ["x"]
    f1.step = 0.5

    f2 = FLOW2.__new__(FLOW2)
    f2.best_config = {"x": "None"}
    f2.incumbent = {"x": "None"}

    assert f1.reach(f2) is False


def test_optuna_convert_search_space_integer_upper_bounds():
    """convert_search_space must keep the same integer upper bounds as define_by_run_func.

    qrandint and qlograndint include their upper bound, randint and lograndint exclude it.
    """
    import optuna

    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch
    from flaml.tune.space import define_by_run_func

    space = {
        "randint": tune.randint(1, 8),
        "lograndint": tune.lograndint(1, 8),
        "qrandint": tune.qrandint(1, 8, 1),
        "qlograndint": tune.qlograndint(1, 8, 1),
    }
    converted = OptunaSearch.convert_search_space(space)
    assert {key: (dist.low, dist.high) for key, dist in converted.items()} == {
        "randint": (1, 7),
        "lograndint": (1, 7),
        "qrandint": (1, 8),
        "qlograndint": (1, 8),
    }

    trial = optuna.create_study().ask()
    define_by_run_func(trial, space)
    for key, dist in converted.items():
        assert (dist.low, dist.high) == (trial.distributions[key].low, trial.distributions[key].high), key


@pytest.mark.parametrize(
    "point",
    [
        {"lr": 2, "node": {"width": 3, "deep": {"k": 4}}},
        {"lr": 2, "node/width": 3, "node/deep/k": 4},
        {"lr": 2, "node/width": 3, "node": {"deep": {"k": 4}}},
    ],
    ids=["nested", "flat", "mixed"],
)
def test_optuna_nested_points_to_evaluate(point):
    """A point for a nested space can be nested like the space, or use the flat parameter names."""
    from flaml import tune
    from flaml.tune.searcher.suggestion import OptunaSearch

    space = {
        "lr": tune.randint(1, 21),
        "node": {"width": tune.randint(1, 21), "deep": {"k": tune.randint(1, 21)}},
    }
    points = [point]
    given = copy.deepcopy(points)
    evaluated = []

    def evaluate(config):
        evaluated.append(config)
        return {"loss": config["lr"]}

    tune.run(
        evaluate,
        config=space,
        search_alg=OptunaSearch(points_to_evaluate=points, seed=0),
        metric="loss",
        mode="min",
        num_samples=1,
        use_ray=False,
    )
    assert evaluated == [{"lr": 2, "node": {"width": 3, "deep": {"k": 4}}}]

    # the space is given to the constructor, with a saved reward
    searcher = OptunaSearch(
        OptunaSearch.convert_search_space(space),
        metric="loss",
        mode="min",
        points_to_evaluate=points,
        evaluated_rewards=[0.5],
    )
    searcher.add_evaluated_point(point, 0.7)
    trials = searcher._ot_study.trials
    assert [trial.params for trial in trials] == [{"lr": 2, "node/width": 3, "node/deep/k": 4}] * 2
    assert [trial.value for trial in trials] == [0.5, 0.7]
    assert points == given


def test_optuna_points_to_evaluate_with_dict_choice():
    """A dict that is the value of a categorical parameter is not flattened."""
    import optuna

    from flaml.tune.searcher.suggestion import OptunaSearch

    choices = [{"units": 1}, {"units": 2}]
    space = {"node": {"layer": optuna.distributions.CategoricalDistribution(choices)}}
    for point in ({"node": {"layer": choices[1]}}, {"node/layer": choices[1]}):
        searcher = OptunaSearch(space, metric="loss", mode="min", points_to_evaluate=[point], evaluated_rewards=[0.5])
        assert searcher._ot_study.trials[0].params == {"node/layer": {"units": 2}}


if __name__ == "__main__":
    test_unresolved_search_space(None)


def _feasible_trials_of_cfo(space, low_cost_partial_config, evaluate, seed):
    np.random.seed(seed)
    searcher = CFO(
        metric="loss",
        mode="min",
        space=space,
        low_cost_partial_config=low_cost_partial_config,
        metric_constraints=[("violation", "<=", 0.5)],
        seed=seed,
    )
    feasible = 0
    for i in range(40):
        config = searcher.suggest(f"trial_{i}")
        if config is not None:
            loss, violation = evaluate(config)
            searcher.on_trial_complete(
                f"trial_{i}",
                {"loss": loss, "violation": violation, "config": config, "time_total_s": 1},
            )
            feasible += violation <= 0.5
    return feasible


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "space,low_cost_partial_config,evaluate",
    [
        (
            {"algo": tune.choice(["a", "b", "c"]), "x": tune.uniform(0, 1)},
            {"algo": "a", "x": 0.0},
            lambda config: (config["x"], float(config["algo"] == "a")),
        ),
        (
            {"algo": tune.choice(["a", "b", "c"]), "x": tune.uniform(0, 1)},
            {"algo": "a", "x": 0.0},
            lambda config: (config["x"], 1 - config["x"]),
        ),
        (
            {"k": "hi", "n": None, "cb": [16], "x": tune.uniform(0, 1)},
            {"k": "hi", "n": None, "cb": [16], "x": 0.0},
            lambda config: (config["x"], 1 - config["x"]),
        ),
        (
            {"model": tune.choice(["none", {"p": tune.uniform(0, 1)}]), "x": tune.uniform(0, 1)},
            {"model": "none", "x": 0.0},
            lambda config: (config["x"], float(config["model"] == "none")),
        ),
    ],
    ids=["choice", "number", "fixed values", "choice with a dictionary"],
)
def test_cfo_leaves_infeasible_low_cost_config(space, low_cost_partial_config, evaluate, seed):
    assert _feasible_trials_of_cfo(space, low_cost_partial_config, evaluate, seed) > 0


def test_cfo_keeps_choice_of_feasible_low_cost_config():
    searcher = CFO(
        metric="loss",
        mode="min",
        space={"algo": tune.choice(["a", "b", "c"]), "x": tune.uniform(0, 1)},
        low_cost_partial_config={"algo": "a", "x": 0.0},
        metric_constraints=[("violation", "<=", 0.5)],
        seed=1,
    )
    config = searcher.suggest("trial_0")
    searcher.on_trial_complete("trial_0", {"loss": 1.0, "violation": 0.0, "config": config, "time_total_s": 1})
    assert not searcher._low_cost_start_infeasible
    assert [searcher._low_cost_start()[0]["algo"] for _ in range(5)] == ["a"] * 5


def test_cfo_low_cost_config_nested_three_levels():
    low_cost = {"a": {"b": {"flag": False, "x": 0.0}}}
    searcher = CFO(
        metric="loss",
        mode="min",
        space={"a": {"b": {"flag": False, "x": tune.uniform(0, 1)}}},
        low_cost_partial_config=low_cost,
        metric_constraints=[("cost", "<=", 0)],
        seed=0,
    )
    feasible = 0
    for i in range(40):
        config = searcher.suggest(str(i))
        if config is None:
            continue
        assert config["a"]["b"]["flag"] is False
        ok = config["a"]["b"]["x"] >= 0.5
        feasible += ok
        searcher.on_trial_complete(str(i), {"config": config, "loss": 1.0, "cost": 0 if ok else 1})
    assert feasible > 0
    # the user's config is not changed
    assert low_cost == {"a": {"b": {"flag": False, "x": 0.0}}}


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("searcher_class", [CFO, BlendSearch])
def test_nested_low_cost_config_per_branch(searcher_class, ordered):
    branches = [{"kind": "a", "p": tune.uniform(0, 1)}, {"kind": "b", "q": tune.uniform(0, 1)}]
    searcher = searcher_class(
        metric="loss",
        mode="min",
        space={"g": {"m": tune.choice(branches, order=ordered)}},
        low_cost_partial_config={"g": {"m": [{"kind": "a", "p": 0.0}, {"kind": "b", "q": 0.0}]}},
        seed=0,
    )
    for i in range(10):
        config = searcher.suggest(str(i))
        if config is not None:
            assert config["g"]["m"]["kind"] in ("a", "b")
            searcher.on_trial_complete(str(i), {"config": config, "loss": float(i % 3)})


@pytest.mark.parametrize("fixed", ["s", (1, 2), None, [16]])
def test_blendsearch_nested_fixed_values_in_global_search(fixed):
    searcher = BlendSearch(
        metric="loss",
        mode="min",
        space={"a": {"b": {"fixed": fixed, "x": tune.uniform(0, 1)}}},
        low_cost_partial_config={"a": {"b": {"fixed": fixed, "x": 0.0}}},
        seed=0,
    )
    for i in range(30):
        config = searcher.suggest(str(i))
        if config is not None:
            assert config["a"]["b"]["fixed"] == fixed
            searcher.on_trial_complete(str(i), {"config": config, "loss": float(i % 3)})


def test_blendsearch_choices_nested_in_a_choice():
    inner = tune.choice([{"kind": "c", "p": tune.uniform(0, 1)}, {"kind": "d", "q": tune.uniform(0, 1)}])
    searcher = BlendSearch(
        metric="loss",
        mode="min",
        space={"m": tune.choice([{"kind": "a", "n": inner}, {"kind": "b", "r": tune.uniform(0, 1)}])},
        low_cost_partial_config={
            "m": [{"kind": "a", "n": [{"kind": "c", "p": 0.0}, {"kind": "d", "q": 0.0}, 0]}, {"kind": "b", "r": 0.0}, 0]
        },
        seed=0,
    )
    for i in range(30):
        config = searcher.suggest(str(i))
        if config is not None:
            assert config["m"]["kind"] in ("a", "b")
            searcher.on_trial_complete(str(i), {"config": config, "loss": float(i % 3)})
