import os
import pickle
import random
import subprocess
import sys

import numpy as np
import pytest

from flaml import CFO, tune
from flaml.tune.searcher.flow2 import FLOW2
from flaml.tune.space import add_cost_to_space, denormalize

CATEGORIES = [
    [(1, 2), (3, 4), (5, 6)],
    [(16,), (32,), (16, 16)],
    [True, False, "auto"],
    ["sqrt", "log2", 0.5],
]


def _same_choice(value, categories):
    return any(type(value) is type(cat) and value == cat for cat in categories)


@pytest.mark.parametrize("make_rng", [np.random.RandomState, random.Random])
@pytest.mark.parametrize("categories", CATEGORIES)
def test_denormalize_unordered_categorical_keeps_choices(categories, make_rng):
    space = {"h": tune.choice(categories)}
    add_cost_to_space(space, {}, {})
    assert not space["h"].ordered
    reference = categories[0]
    normalized_reference = 0.5 / len(categories)
    seen = []
    for seed in range(20):
        # a normalized value outside the reference bin picks one of the other choices
        config = denormalize(
            {"h": 0.9},
            space,
            {"h": reference},
            {"h": normalized_reference},
            make_rng(seed),
        )
        assert _same_choice(config["h"], categories[1:]), repr(config["h"])
        seen.append(repr(config["h"]))
    # both other choices are still reachable
    assert len(set(seen)) == len(categories) - 1


@pytest.mark.parametrize("categories", CATEGORIES[:2])
def test_cfo_moves_tuple_choice(categories):
    evaluated = []

    def objective(config):
        evaluated.append(config["h"])
        return {"loss": abs(sum(config["h"]) - 100) + config["x"]}

    tune.run(
        objective,
        config={"h": tune.choice(categories), "x": tune.randint(0, 10)},
        search_alg=CFO(low_cost_partial_config={"x": 0}),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    assert all(_same_choice(h, categories) for h in evaluated)
    assert len(set(evaluated)) > 1


@pytest.mark.parametrize("make_rng", [np.random.RandomState, random.Random])
@pytest.mark.parametrize("categories", [["a", "b", "c", "d"], ["gini", "entropy", "log_loss"]])
def test_denormalize_unordered_categorical_keeps_seeded_draws(categories, make_rng):
    # with the same seed, plain choices get the same picks as choice(others) did before
    space = {"h": tune.choice(categories)}
    add_cost_to_space(space, {}, {})
    assert not space["h"].ordered
    reference = categories[0]
    others = categories[1:]
    rng, old_rng = make_rng(0), make_rng(0)
    for _ in range(50):
        config = denormalize({"h": 0.9}, space, {"h": reference}, {"h": 0.5 / len(categories)}, rng)
        assert config["h"] == old_rng.choice(others)


@pytest.mark.parametrize(
    "categories",
    [
        [[64], [64, 32]],
        [([1],), ([1], [2])],
        [[{"a": 1}], [{"a": 1}, {"b": [2]}]],
        [{"a": [1]}, {"a": [2]}],
        [{"f": {"x"}}, {"f": {"y"}}],
        [(16,), {"layers": (16,)}],
        [{"a": tune.choice([[1], [2, 3]])}, {"a": [4]}],
    ],
)
def test_cfo_moves_list_and_dict_choice(categories):
    evaluated = []

    def objective(config):
        evaluated.append(repr(config["h"]))
        return {"loss": len(evaluated)}

    tune.run(
        objective,
        config={"h": tune.choice(categories)},
        search_alg=CFO(),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    assert len(set(evaluated)) == len(evaluated) > 1


def test_cfo_samples_domain_when_switching_to_dict_choice():
    probabilities = []

    def objective(config):
        if config["h"] == "none":
            return {"loss": 1.0}
        p = config["h"]["p"]
        probabilities.append(p)
        return {"loss": p}

    tune.run(
        objective,
        config={"h": tune.choice(["none", {"p": tune.uniform(0, 1)}])},
        search_alg=CFO(low_cost_partial_config={"h": "none"}),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    assert probabilities and all(0 <= p <= 1 for p in probabilities)


def test_cfo_ignores_fixed_callbacks_in_hierarchical_space():
    class Callback:
        pass

    analysis = tune.run(
        lambda config: {"loss": 1.0},
        config={"model": tune.choice([{"name": "a"}, {"name": "b"}]), "callbacks": [Callback()]},
        search_alg=CFO(),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    assert sorted(trial.config["model"]["name"] for trial in analysis.trials) == ["a", "b"]


def test_cfo_does_not_repeat_choice_holding_an_object():
    class Callback:
        def __init__(self, name):
            self.name = name

        def __eq__(self, other):
            return isinstance(other, Callback) and self.name == other.name

    analysis = tune.run(
        lambda config: {"loss": 1.0},
        config={"model": tune.choice([{"callbacks": [Callback("a")]}, {"callbacks": [Callback("b")]}])},
        search_alg=CFO(),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    assert sorted(trial.config["model"]["callbacks"][0].name for trial in analysis.trials) == ["a", "b"]


@pytest.mark.parametrize("cost", [[1, 2], [2, 1]])
def test_cfo_keeps_initial_point_of_ordered_mixed_choice(cost):
    analysis = tune.run(
        lambda config: {"loss": 1.0},
        config={"h": tune.choice(["none", {"p": tune.uniform(0, 1)}])},
        search_alg=CFO(cat_hp_cost={"h": [None, {}, cost]}, points_to_evaluate=[{"h": {"p": 0.8}}]),
        metric="loss",
        mode="min",
        num_samples=1,
        verbose=0,
        mlflow_logging=False,
    )
    assert analysis.trials[0].config == {"h": {"p": 0.8}}


def test_config_signature_of_nested_values():
    flow2 = FLOW2({}, "loss", "min", {"h": tune.choice([[1], [2]])})

    def signature(value):
        return flow2.config_signature({"h": value})

    values = [[], [1], [1, 2], [2, 1], [[1], 2], [[1, 2]], (1, 2), [{"a": 1}], [{"a": 2}], [{"a": [1], "b": 2}], "[1]"]
    assert len({signature(value) for value in values}) == len(values)
    assert signature([{"a": [1], "b": 2}]) == signature([{"b": 2, "a": [1]}])
    assert signature((1, 2)) == ((1, 2),)


def test_config_signature_of_sets_survives_restart():
    code = """if True:
        import pickle, sys
        from flaml import tune
        from flaml.tune.searcher.flow2 import FLOW2

        choices = [{"a", "b", "c", "d"}, [{"e", "f", "g", "h"}]]
        flow2 = FLOW2({}, "loss", "min", {"h": tune.choice(choices)})
        signatures = [flow2.config_signature({"h": value}) for value in choices]
        sys.stdout.write(pickle.dumps(signatures).hex())
    """
    outputs = [
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout
        for seed in range(3)
    ]
    first, *others = (pickle.loads(bytes.fromhex(output)) for output in outputs)
    assert first[0] != first[1]
    assert all(other == first for other in others)
