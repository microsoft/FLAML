import numpy as np
import pytest

from flaml import tune


@pytest.mark.parametrize("sparse", [False, True])
def test_average_counts_reported_metric_values(sparse):
    def evaluate(config):
        for value in [1.0, 3.0, 5.0]:
            tune.report(score=value, secondary=value)
            if sparse:
                tune.report(score=value)

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    stats = analysis.trials[0].metric_analysis
    assert stats["score"]["avg"] == pytest.approx(3.0)
    assert stats["secondary"]["avg"] == pytest.approx(3.0)
    assert analysis.get_best_trial(metric="secondary", mode="min", scope="avg") is analysis.trials[0]


@pytest.mark.parametrize("value", [np.uint8(200), np.int8(100), np.float16(40000)])
def test_average_avoids_numpy_scalar_overflow(value):
    def evaluate(config):
        for _ in range(2):
            tune.report(score=1.0, latency=value)

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    trial = analysis.trials[0]
    stats = trial.metric_analysis["latency"]
    for scope in ("avg", "last-5-avg", "last-10-avg"):
        assert stats[scope] == float(value)
        assert analysis.get_best_trial(metric="latency", mode="min", scope=scope) is trial


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_average_preserves_numpy_timedelta(unit):
    def evaluate(config):
        for latency in (2, 4):
            tune.report(score=1.0, latency=np.timedelta64(latency, unit))

    analysis = tune.run(evaluate, config={}, metric="score", mode="min", num_samples=1, use_ray=False, verbose=0)
    stats = analysis.trials[0].metric_analysis["latency"]
    for scope in ("avg", "last-5-avg", "last-10-avg"):
        assert isinstance(stats[scope], np.timedelta64)
        assert stats[scope] == np.timedelta64(3, unit)
