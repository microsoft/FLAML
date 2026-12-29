from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from flaml import CFO, tune
from flaml.tune.space import add_cost_to_space, normalize


@pytest.mark.parametrize(
    "categories",
    [
        ["small", "medium", "large"],
        [None, 3, 10],
        [(8,), (8, 8), (64, 64)],
        ["none", 0.1, 0.5],
    ],
)
def test_ordered_choices_keep_the_given_order(categories):
    space = {"h": tune.choice(categories, order=True)}
    add_cost_to_space(space, {}, {})
    assert space["h"].categories == categories
    normalized = [normalize({"h": cat}, space, {"h": cat}, {})["h"] for cat in categories]
    assert normalized == sorted(normalized)


@pytest.mark.parametrize("order", [None, True])
@pytest.mark.parametrize("categories", [[10, 1, 5], [0.5, 2, 0.1]])
def test_numerical_choices_are_ordered_by_value(categories, order):
    space = {"h": tune.choice(categories, order=order)}
    add_cost_to_space(space, {}, {})
    assert space["h"].categories == sorted(categories)


@pytest.mark.parametrize(
    "categories",
    [
        list(np.array([10, 1, 5])),
        list(np.array([0.5, 2, 0.1], dtype=np.float32)),
        [Fraction(1, 2), Fraction(1, 10), Fraction(1, 3)],
        [Decimal("0.5"), Decimal("0.1"), Decimal("0.25")],
    ],
)
def test_other_ordered_numerical_choices_are_ordered_by_value(categories):
    space = {"h": tune.choice(categories, order=True)}
    add_cost_to_space(space, {}, {})
    assert space["h"].categories == sorted(categories)


def test_ordered_nested_choices_keep_their_low_cost_points():
    first, second = {"b": tune.randint(1, 10)}, {"a": tune.randint(1, 10)}
    space = {"h": tune.choice([first, second], order=True)}
    low_cost_point = {"h": [{"b": 2}, {"a": 3}, 1]}
    add_cost_to_space(space, low_cost_point, {})
    assert space["h"].categories == [first, second]
    assert low_cost_point["h"] == [{"b": 2}, {"a": 3}, 1]
    assert space["h"].low_cost_point == 1


def _cfo_choices(categories, seed):
    """The positions in categories of the choices which CFO evaluates."""
    evaluated = []

    def objective(config):
        evaluated.append(categories.index(config["h"]))
        return {"loss": config["x"] - evaluated[-1]}

    space = {"h": tune.choice(categories, order=True), "x": tune.uniform(0, 1)}
    tune.run(
        objective,
        config=space,
        search_alg=CFO(
            metric="loss",
            mode="min",
            space=space,
            low_cost_partial_config={"h": categories[0]},
            seed=seed,
        ),
        metric="loss",
        mode="min",
        num_samples=30,
        verbose=0,
        mlflow_logging=False,
    )
    return evaluated


@pytest.mark.parametrize("seed", range(3))
def test_cfo_searches_ordered_strings_like_ordered_numbers(seed):
    sizes = ["xs", "s", "m", "l", "xl", "xxl", "3xl", "4xl"]
    assert _cfo_choices(sizes, seed) == _cfo_choices(list(range(1, 9)), seed)
