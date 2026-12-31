import pytest

from flaml import CFO, BlendSearch, tune

COST = {"slow": 9, "fast": 1, "mid": 3}


def _space():
    return {
        "algo": tune.choice(["slow", "fast", "mid"]),
        "x": tune.uniform(0, 1),
        "y": tune.uniform(0, 1),
    }


def _nested():
    space = {
        "model": tune.choice(
            [
                {"kind": tune.choice(["slow", "fast", "mid"]), "n": tune.randint(1, 9)},
                {"m": tune.randint(2, 9)},
            ]
        )
    }
    cat_hp_cost = {"model": [{"kind": [9, 1, 3]}, {}, [5, 1]]}
    # one low-cost point for each choice, then the index of the cheapest choice
    low_cost_partial_config = {"model": [{"n": 1}, {"m": 2}, 1]}
    return space, cat_hp_cost, low_cost_partial_config


def _run(space, search_alg="CFO", seed=None, **kwargs):
    def evaluate(config):
        return {"loss": (config["x"] - 0.7) ** 2 + (config["y"] - 0.2) ** 2}

    if seed is not None:
        searcher = {"CFO": CFO, "BlendSearch": BlendSearch}[search_alg]
        kwargs = {"search_alg": searcher(metric="loss", mode="min", space=space, seed=seed, **kwargs)}
    else:
        kwargs.update(search_alg=search_alg, config=space)
    analysis = tune.run(evaluate, metric="loss", mode="min", num_samples=25, verbose=0, use_ray=False, **kwargs)
    return [trial.config for trial in analysis.trials]


@pytest.mark.parametrize("search_alg", ["CFO", "BlendSearch"])
def test_same_trials_when_space_is_reused(search_alg):
    if search_alg == "BlendSearch":
        pytest.importorskip("optuna")
    settings = {"cat_hp_cost": {"algo": [9, 1, 3]}, "low_cost_partial_config": {"algo": "fast"}}
    for seed in (None, 20, 21, 22, 23, 24):
        space = _space()
        runs = [_run(space, search_alg, seed, **settings) for _ in range(3)]
        assert runs[0] == runs[1] == runs[2]


# BlendSearch cannot take a nested space after it has been created
@pytest.mark.parametrize("searcher, set_space_later", [(CFO, False), (CFO, True), (BlendSearch, False)])
def test_choices_are_ordered_by_cost_every_time(searcher, set_space_later):
    if searcher is BlendSearch:
        pytest.importorskip("optuna")
    space, cat_hp_cost, low_cost_partial_config = _nested()
    for _ in range(3):
        kwargs = {"cat_hp_cost": cat_hp_cost, "low_cost_partial_config": low_cost_partial_config}
        if set_space_later:
            alg = searcher(**kwargs)
            alg.set_search_properties(metric="loss", mode="min", config=space)
        else:
            alg = searcher(metric="loss", mode="min", space=space, **kwargs)
        model = alg._ls.space["model"]
        assert list(model.choice_cost) == [1, 5]
        assert ["m" in choice for choice in model.categories] == [True, False]
        assert model.categories[1]["kind"].categories == ["fast", "mid", "slow"]
        assert alg._ls.init_config == {"model": [{"m": 2}, {"n": 1}, 0]}
        assert alg._ls.best_config == {"model": [{"m": 2}, {"n": 1}, 0]}


def test_search_does_not_change_its_inputs():
    space, cat_hp_cost, low_cost_partial_config = _nested()
    model = space["model"]
    choices = list(model.categories)
    CFO(
        metric="loss",
        mode="min",
        space=space,
        cat_hp_cost=cat_hp_cost,
        low_cost_partial_config=low_cost_partial_config,
    )
    assert space["model"] is model
    assert all(now is before for now, before in zip(model.categories, choices))
    assert choices[0]["kind"].categories == ["slow", "fast", "mid"]
    assert low_cost_partial_config == {"model": [{"n": 1}, {"m": 2}, 1]}


def test_choices_that_are_not_nested_spaces_stay_the_same_objects():
    models = [lambda x: x, lambda x: x**2]
    space = {"model": tune.choice(models), "x": tune.uniform(0, 1)}
    tried = []
    tune.run(
        lambda config: tried.append(config["model"]) or {"loss": config["x"]},
        config=space,
        cat_hp_cost={"model": [2, 1]},
        low_cost_partial_config={"model": models[1]},
        metric="loss",
        mode="min",
        search_alg="CFO",
        num_samples=10,
        verbose=0,
        use_ray=False,
    )
    assert tried[0] is models[1]
    assert all(any(model is known for known in models) for model in tried)


def test_search_domain_as_low_cost_choice():
    domain = tune.uniform(0, 1)
    space = {"h": tune.choice([domain, 2])}
    for _ in range(2):
        alg = CFO(metric="loss", mode="min", space=space, low_cost_partial_config={"h": domain})
        assert alg._ls.init_config["h"] is domain
        assert alg._ls.space["h"].categories[0] is domain


@pytest.mark.parametrize("searcher", [CFO, BlendSearch])
@pytest.mark.parametrize("set_space_later", [False, True])
def test_low_cost_points_shared_with_points_to_evaluate(searcher, set_space_later):
    if searcher is BlendSearch:
        pytest.importorskip("optuna")
        if set_space_later:
            pytest.skip("BlendSearch cannot take a nested space after it has been created")
    space, cat_hp_cost, low_cost_partial_config = _nested()
    points_to_evaluate = [low_cost_partial_config]
    for _ in range(2):
        kwargs = {
            "cat_hp_cost": cat_hp_cost,
            "low_cost_partial_config": low_cost_partial_config,
            "points_to_evaluate": points_to_evaluate,
        }
        if set_space_later:
            alg = searcher(**kwargs)
            alg.set_search_properties(metric="loss", mode="min", config=space)
        else:
            alg = searcher(metric="loss", mode="min", space=space, **kwargs)
        assert alg.suggest("t0")["model"]["m"] == 2
        assert points_to_evaluate == [{"model": [{"n": 1}, {"m": 2}, 1]}]


@pytest.mark.parametrize("set_space_later", [False, True])
@pytest.mark.parametrize("define_by_run", [False, True])
def test_custom_global_search_with_read_only_space(define_by_run, set_space_later):
    from functools import partial

    from flaml.tune.searcher.suggestion import Searcher
    from flaml.tune.space import define_by_run_func

    class GlobalSearch(Searcher):
        def __init__(self, space):
            super().__init__(metric="loss", mode="min")
            self._input_space = space
            self._space = partial(define_by_run_func, space=space) if define_by_run else space

        @property
        def space(self):
            return self._input_space

        def suggest(self, trial_id):
            if define_by_run:
                return {"x": 0.51, "rank_choice_": 0, "fixed": 7}
            return {"x": 0.51, "rank": 3}

        def on_trial_complete(self, trial_id, result=None, error=False):
            pass

    space = {"x": tune.uniform(0, 1), "rank": tune.choice([4, 1, 3]), "fixed": 7}
    global_search = GlobalSearch(space)
    alg = BlendSearch(
        metric="loss",
        mode="min",
        space=None if set_space_later else space,
        global_search_alg=global_search,
        low_cost_partial_config={"x": 0.5, "rank": 3},
        cat_hp_cost={"rank": [2, 3, 1]},
    )
    if set_space_later:
        alg.set_search_properties(metric="loss", mode="min", config=space)

    # Request a global suggestion while the initial point is still running.
    assert alg.suggest("initial") == {"x": 0.5, "rank": 3, "fixed": 7}
    assert alg.suggest("global") == {"x": 0.51, "rank": 3, "fixed": 7}
    assert alg._ls.space["rank"].categories == [3, 4, 1]
    if define_by_run:
        assert global_search._space.keywords["space"] is alg._ls.space
    assert global_search.space is space
    assert space["rank"].categories == [4, 1, 3]


def test_update_search_space_replaces_read_only_global_space():
    pytest.importorskip("optuna")
    from flaml.tune.searcher import BlendSearchTuner
    from flaml.tune.searcher.suggestion import Searcher

    class GlobalSearch(Searcher):
        def __init__(self, space):
            super().__init__(metric="loss", mode="min")
            self._space = space
            self._sampler = None

        @property
        def space(self):
            return self._space

    space = {"x": tune.uniform(0, 1), "fixed": 7}
    tuner = BlendSearchTuner(metric="loss", mode="min", space=space, global_search_alg=GlobalSearch(space))
    tuner.update_search_space(
        {
            "x": {"_type": "uniform", "_value": [0, 1]},
            "fixed": {"_type": "uniform", "_value": [9, 10]},
        }
    )
    assert 9 <= tuner.generate_parameters(0)["fixed"] <= 10
    # While the initial trial is still running, the global search proposes the next point.
    assert 9 <= tuner.generate_parameters(1)["fixed"] <= 10


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("define_by_run", [False, True])
def test_custom_global_search_uses_the_same_order(define_by_run, copied):
    pytest.importorskip("optuna")
    from functools import partial

    from flaml.tune.searcher.suggestion import OptunaSearch
    from flaml.tune.space import define_by_run_func

    space = _space()
    runs = []
    for _ in range(2):
        global_search = OptunaSearch(
            space=partial(define_by_run_func, space=space) if define_by_run else space,
            metric="loss",
            mode="min",
            seed=1,
        )
        global_search.space = space.copy() if copied else space
        alg = BlendSearch(
            metric="loss",
            mode="min",
            space=space,
            cat_hp_cost={"algo": [9, 1, 3]},
            low_cost_partial_config={"algo": "fast"},
            global_search_alg=global_search,
        )
        assert global_search.space is alg._ls.space
        if define_by_run:
            assert global_search._space.keywords["space"] is alg._ls.space
        runs.append([])
        for i in range(20):
            config = alg.suggest(f"t{i}")
            runs[-1].append(config)
            if config is not None:
                result = {f"config/{key}": value for key, value in config.items()}
                alg.on_trial_complete(f"t{i}", {"loss": config["x"], "time_total_s": 1, **result})
        assert space["algo"].categories == ["slow", "fast", "mid"]
    assert runs[0] == runs[1]


@pytest.mark.parametrize("keys", [("h", "z"), ("z", "h")])
def test_search_domain_as_choice_and_hyperparameter(keys):
    domain = tune.uniform(0, 1)
    parts = {"h": tune.choice([domain, 2]), "z": domain}
    space = {key: parts[key] for key in keys}
    for _ in range(2):
        alg = CFO(metric="loss", mode="min", space=space, low_cost_partial_config={"h": domain})
        assert alg._ls.init_config["h"] is alg._ls.space["h"].categories[0]
        assert space["h"].categories[0] is domain


def test_copied_dictionary_as_low_cost_choice():
    branch = {"x": tune.uniform(0, 1)}
    space = {"m": tune.choice([branch])}
    for _ in range(2):
        alg = CFO(metric="loss", mode="min", space=space, low_cost_partial_config={"m": branch.copy()})
        assert alg._ls.init_config["m"] in alg._ls.space["m"].categories
        assert space["m"].categories[0] is branch


@pytest.mark.parametrize("function", ["define_by_run", "opaque_partial", "lambda"])
@pytest.mark.parametrize("space_of_search", ["same", "copy", "set_later"])
def test_custom_function_samples_from_the_ordered_choices(function, space_of_search):
    pytest.importorskip("optuna")
    from functools import partial

    from flaml.tune.searcher.suggestion import OptunaSearch
    from flaml.tune.space import define_by_run_func

    space = {"m": tune.choice([{"a": tune.uniform(0, 1)}, {"b": tune.uniform(0, 1)}])}
    sample = {
        "define_by_run": partial(define_by_run_func, space=space),
        "opaque_partial": partial(lambda trial: define_by_run_func(trial, space)),
        "lambda": lambda trial: define_by_run_func(trial, space),
    }[function]
    global_search = OptunaSearch(space=sample, metric="loss", mode="min", seed=1)
    kwargs = {"cat_hp_cost": {"m": [{}, {}, [5, 1]]}, "global_search_alg": global_search}
    if space_of_search == "set_later":
        alg = BlendSearch(**kwargs)
        alg.set_search_properties(metric="loss", mode="min", config=space)
    else:
        global_search.space = space if space_of_search == "same" else space.copy()
        alg = BlendSearch(metric="loss", mode="min", space=space, **kwargs)
    # the search decodes the samples with its space, so the choices have to be in the same order there
    assert ["b" in choice for choice in global_search.space["m"].categories] == [True, False]
    for i in range(20):
        # fails with a KeyError if the function samples from choices in another order
        config = alg.suggest(f"t{i}")
        if config is not None:
            loss = config["m"].get("a", config["m"].get("b"))
            result = {f"config/{key}": value for key, value in config.items()}
            alg.on_trial_complete(f"t{i}", {"loss": loss, "time_total_s": 1, **result})
    # only define_by_run_func can sample from a copy of the caller's space
    assert (alg._ls.space is space) == (function != "define_by_run")
    if function == "define_by_run":
        assert ["a" in choice for choice in space["m"].categories] == [True, False]


@pytest.mark.parametrize("set_space_later", [False, True])
def test_custom_function_over_a_separate_space_keeps_that_space(set_space_later):
    pytest.importorskip("optuna")
    from functools import partial

    from flaml.tune.searcher.suggestion import OptunaSearch
    from flaml.tune.space import define_by_run_func

    def make_space():
        return {
            "m": tune.choice(
                [
                    {"tag": "A", "v": tune.choice(["a"]), "x": tune.uniform(0, 1)},
                    {"tag": "B", "v": tune.choice(["b"]), "y": tune.uniform(0, 1)},
                ]
            )
        }

    space, other = make_space(), make_space()
    global_search = OptunaSearch(space=partial(define_by_run_func, space=other), metric="loss", mode="min", seed=1)
    global_search.space = other
    kwargs = {"cat_hp_cost": {"m": [{}, {}, [2, 1]]}, "global_search_alg": global_search}
    if set_space_later:
        alg = BlendSearch(**kwargs)
        alg.set_search_properties(metric="loss", mode="min", config=space)
    else:
        alg = BlendSearch(metric="loss", mode="min", space=space, **kwargs)
    # the function samples from the other space, so the samples have to be decoded with it
    assert global_search.space is other
    tags = set()
    for i in range(30):
        config = alg.suggest(f"t{i}")
        if config is not None:
            choice = config["m"]
            assert (choice["v"], "x" in choice, "y" in choice) == {
                "A": ("a", True, False),
                "B": ("b", False, True),
            }[choice["tag"]]
            tags.add(choice["tag"])
            result = {f"config/{key}": value for key, value in config.items()}
            alg.on_trial_complete(f"t{i}", {"loss": choice.get("x", choice.get("y")), "time_total_s": 1, **result})
    assert tags == {"A", "B"}
