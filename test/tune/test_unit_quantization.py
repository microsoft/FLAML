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


@pytest.mark.parametrize(
    "mean, sd, q, target, start",
    [(0, 1, 0.5, -2, {}), (10, 2, 2, 14, {}), (0, 1, 2, -2, {}), (0, 1, 2, -2, {"x": 0})],
)
def test_cfo_moves_quantized_normal(mean, sd, q, target, start):
    space = {"x": tune.qrandn(mean, sd, q)}
    analysis = tune.run(
        lambda config: {"loss": (config["x"] - target) ** 2},
        config=space,
        search_alg=CFO(space=space, metric="loss", mode="min", low_cost_partial_config=start),
        metric="loss",
        mode="min",
        num_samples=50,
        use_ray=False,
        verbose=0,
    )
    assert len({trial.config["x"] for trial in analysis.trials}) > 1
    assert abs(analysis.best_config["x"] - target) <= q


@pytest.mark.parametrize("q, target", [(5, 0), (0.5, -2), (2, 4)])
def test_cfo_converges_with_quantized_normal_in_mixed_space(q, target):
    losses = []
    for seed in range(20, 25):
        space = {"lr": tune.uniform(0, 1), "y": tune.uniform(0, 1), "x": tune.qrandn(0, 1, q)}
        analysis = tune.run(
            lambda c: {"loss": (c["lr"] - 0.7314) ** 2 + (c["y"] - 0.2178) ** 2 + (c["x"] - target) ** 2},
            config=space,
            search_alg=CFO(space=space, metric="loss", mode="min", seed=seed),
            metric="loss",
            mode="min",
            num_samples=300,
            use_ray=False,
            verbose=0,
        )
        assert len({trial.config["x"] for trial in analysis.trials}) > 1
        losses.append(analysis.best_result["loss"])
    assert np.median(losses) < 1e-3
