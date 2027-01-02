import numpy as np
import pytest

from flaml import CFO, BlendSearch, tune


def test_define_by_run():
    from flaml.tune.space import (
        complete_config,
        indexof,
        normalize,
        unflatten_hierarchical,
    )

    space = {
        # Sample a float uniformly between -5.0 and -1.0
        "uniform": tune.uniform(-5, -1),
        # Sample a float uniformly between 3.2 and 5.4,
        # rounding to increments of 0.2
        "quniform": tune.quniform(3.2, 5.4, 0.2),
        # Sample a float uniformly between 0.0001 and 0.01, while
        # sampling in log space
        "loguniform": tune.loguniform(1e-4, 1e-2),
        # Sample a float uniformly between 0.0001 and 0.1, while
        # sampling in log space and rounding to increments of 0.00005
        "qloguniform": tune.qloguniform(1e-4, 1e-1, 5e-5),
        # Sample a random float from a normal distribution with
        # mean=10 and sd=2
        "randn": tune.randn(10, 2),
        # Sample a random float from a normal distribution with
        # mean=10 and sd=2, rounding to increments of 0.2
        "qrandn": tune.qrandn(10, 2, 0.2),
        # Sample a integer uniformly between -9 (inclusive) and 15 (exclusive)
        "randint": tune.randint(-9, 15),
        # Sample a random uniformly between -21 (inclusive) and 12 (inclusive (!))
        # rounding to increments of 3 (includes 12)
        "qrandint": tune.qrandint(-21, 12, 3),
        # Sample a integer uniformly between 1 (inclusive) and 10 (exclusive),
        # while sampling in log space
        "lograndint": tune.lograndint(1, 10),
        # Sample a integer uniformly between 2 (inclusive) and 10 (inclusive (!)),
        # while sampling in log space and rounding to increments of 2
        "qlograndint": tune.qlograndint(2, 10, 2),
        # Sample an option uniformly from the specified choices
        "choice": tune.choice(["a", "b", "c"]),
        "const": 5,
    }
    choice = {"nested": space}
    bs = BlendSearch(
        space={"c": tune.choice([choice])},
        low_cost_partial_config={"c": choice},
        metric="metric",
        mode="max",
    )
    print(indexof(bs._gs.space["c"], choice))
    print(indexof(bs._gs.space["c"], {"nested": {"const": 1}}))
    config = bs._gs.suggest("t1")
    print(config)
    config = unflatten_hierarchical(config, bs._gs.space)[0]
    print(config)
    print(normalize({"c": [choice]}, bs._gs.space, config, {}, False))
    space["randn"] = tune.randn(10, 2)
    cfo = CFO(
        space={"c": tune.choice([0, choice])},
        metric="metric",
        mode="max",
    )
    for i in range(5):
        cfo.suggest(f"t{i}")
    # print(normalize(config, bs._gs.space, config, {}, False))
    print(complete_config({}, cfo._ls.space, cfo._ls))
    # test hierarchical space with low_cost_partial_config
    bs = BlendSearch(
        space={"c": tune.choice([0, choice]), "randn": tune.randn(10, 2)},
        low_cost_partial_config={"randn": 10},
        metric="metric",
        mode="max",
    )
    tune.run(lambda config: {"metric": 1}, search_alg=bs)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("searcher", ["string", "instance", "instance with space"])
def test_blendsearch_with_normal_distributions(searcher, nested):
    space = {"x": tune.randn(10, 2), "q": tune.qrandn(-1, 3, 0.5)}
    if nested:
        space = {"c": tune.choice([{"k": 0, **space}, {"k": 1, **space}])}
    kwargs = {"metric": "loss", "mode": "min"}
    search_alg = {
        "string": lambda: "BlendSearch",
        "instance": lambda: BlendSearch(),
        "instance with space": lambda: BlendSearch(space=space, **kwargs),
    }[searcher]()

    def evaluate(config):
        config = config.get("c", config)
        return {"loss": (config["x"] - 12) ** 2 + (config["q"] - 2) ** 2}

    analysis = tune.run(evaluate, config=space, num_samples=60, search_alg=search_alg, use_ray=False, **kwargs)
    configs = [trial.config.get("c", trial.config) for trial in analysis.trials]
    assert len(configs) == 60
    assert all(config["q"] % 0.5 == 0 for config in configs)
    assert analysis.best_result["loss"] < 1


def test_define_by_run_samples_normal_distributions():
    import optuna

    from flaml.tune.space import define_by_run_func, unflatten_hierarchical

    space = {"x": tune.randn(10, 2), "nested": {"q": tune.qrandn(-1, 3, 0.5)}}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    x, q = [], []
    for _ in range(1000):
        trial = study.ask()
        define_by_run_func(trial, space)
        params = {
            "x_quantile_": trial.params["x_quantile_"],
            "nested": {"q_quantile_": trial.params["nested/q_quantile_"]},
        }
        config, _ = unflatten_hierarchical(params, space)
        x.append(config["x"])
        q.append(config["nested"]["q"])
    assert np.mean(x) == pytest.approx(10, abs=0.3) and np.std(x) == pytest.approx(2, abs=0.2)
    assert np.mean(q) == pytest.approx(-1, abs=0.4) and np.std(q) == pytest.approx(3, abs=0.3)
    assert all(value % 0.5 == 0 for value in q)


def test_custom_global_search_suggests_values_of_normal_distributions():
    from flaml.tune.searcher.suggestion import OptunaSearch

    def suggest(trial):
        trial.suggest_float("x", 20, 30)
        trial.suggest_float("y", 0.4, 0.6)

    space = {"x": tune.randn(10, 2), "y": tune.randn(0.5, 2)}
    global_search = OptunaSearch(space=suggest, metric="loss", mode="min")
    global_search.space = space
    searcher = BlendSearch(space=space, metric="loss", mode="min", global_search_alg=global_search)
    thread = searcher._search_thread_pool[0]
    for i in range(5):
        config = thread.suggest(str(i))
        # these are values, not quantiles
        assert 20 <= config["x"] <= 30 and 0.4 <= config["y"] <= 0.6


def test_set_search_properties_with_an_empty_space():
    assert BlendSearch().set_search_properties("loss", "min", {})


def test_grid():
    from flaml.tune import sample
    from flaml.tune.searcher.variant_generator import (
        TuneError,
        generate_variants,
        grid_search,
        has_unresolved_values,
    )

    space = {
        "activation": grid_search(["relu", "tanh"]),
        "learning_rate": grid_search([1e-3, 1e-4, 1e-5]),
        "c": sample.choice([2, 3]),
    }
    for _, generated in generate_variants({"config": space}):
        config = generated["config"]
        print(config)
    for _, generated in generate_variants({"config": space}, True):
        config = generated["config"]
        print(config)
    space = {
        "activation": grid_search([{"c": sample.choice([2, 3])}]),
        "learning_rate": grid_search([1e-3, 1e-4, 1e-5]),
    }
    try:
        for _, generated in generate_variants({"config": space}, True):
            config = generated["config"]
            print(config)
    except ValueError:
        # The variable `('config', 'activation', 'c')` could not be unambiguously resolved to a single value.
        pass
    space = {
        "c": sample.choice([{"c1": sample.choice([1, 2])}]),
        "a": sample.randint(1, 10),
        "b": sample.choice([sample.uniform(10, 20), sample.choice([1, 2])]),
    }
    for _, generated in generate_variants({"config": space}):
        config = generated["config"]
        print(config)
    space = {"a": grid_search(3)}
    try:
        print(has_unresolved_values(space))
    except TuneError:
        # Grid search expected list of values, got: 3
        pass


def test_add_cost_to_space_keys_after_nested_choice():
    from flaml.tune.space import add_cost_to_space

    space = {
        "c": tune.choice([{"a": tune.randint(1, 10)}, {"b": tune.uniform(0, 1)}]),
        "x": tune.randint(1, 100),
        "y": tune.choice([{"p": tune.uniform(0, 1)}, {"q": tune.uniform(0, 1)}]),
        "k": 7,
    }
    # a list low-cost point for "c" must not stop the keys after it from being set up
    const = add_cost_to_space(space, {"c": [{"a": 1}, {"b": 0}], "x": 1}, {})
    assert const == {"k": 7}
    assert space["x"].low_cost_point == 1
    assert space["x"].bounded
    assert len(space["y"].const) == 2

    analysis = tune.run(
        lambda config: {"metric": config["x"]},
        config=space,
        low_cost_partial_config={"c": [{"a": 1}, {"b": 0}], "x": 1},
        metric="metric",
        mode="min",
        num_samples=10,
    )
    assert len(analysis.trials) == 10
