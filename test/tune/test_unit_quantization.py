import numpy as np
import pytest

from flaml import CFO, tune
from flaml.tune.sample import qloguniform, qrandn, quniform


@pytest.mark.parametrize(
    "factory", [lambda q: quniform(2, 10, q), lambda q: qloguniform(2, 10, q), lambda q: qrandn(0, 2, q)]
)
@pytest.mark.parametrize("size", [1, 100])
@pytest.mark.parametrize("q", [1, 2, 0.5])
def test_unit_quantization_rounds_float_samples(factory, size, q):
    values = np.asarray(factory(q).sample(size=size, random_state=42))
    np.testing.assert_array_equal(values / q, np.round(values / q))
    np.testing.assert_array_equal(values, factory(q).sample(size=size, random_state=42))


@pytest.mark.parametrize("mean, sd, q, target", [(0, 1, 0.5, -2), (10, 2, 2, 14), (0, 1, 2, -2)])
def test_cfo_moves_quantized_normal(mean, sd, q, target):
    space = {"x": qrandn(mean, sd, q)}
    analysis = tune.run(
        lambda config: {"loss": (config["x"] - target) ** 2},
        config=space,
        search_alg=CFO(space=space, metric="loss", mode="min"),
        metric="loss",
        mode="min",
        num_samples=50,
        use_ray=False,
        verbose=0,
    )
    assert len({trial.config["x"] for trial in analysis.trials}) > 1
    assert abs(analysis.best_config["x"] - target) <= q
