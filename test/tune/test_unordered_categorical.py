import random

import numpy as np
import pytest

from flaml import CFO, tune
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
