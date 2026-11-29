import numpy as np
import pytest

from flaml import BlendSearch, tune


def test_metric_constraint_is_checked_when_the_metric_is_zero():
    def evaluate_config(config):
        # recall is exactly 0.0 above x=5, which violates recall >= 0.5
        return {"score": config["x"], "recall": 0.0 if config["x"] > 5 else 1.0}

    analysis = tune.run(
        evaluate_config,
        config={"x": tune.uniform(0, 10)},
        metric="score",
        mode="max",
        metric_constraints=[("recall", ">=", 0.5)],
        # one feasible and one violating point are given explicitly, so no search proposal is needed
        points_to_evaluate=[{"x": 2.0}, {"x": 8.0}],
        num_samples=2,
        use_ray=False,
        verbose=0,
    )
    assert len(analysis.trials) == 2
    penalized = unpenalized = 0
    for trial in analysis.trials:
        result = trial.last_result
        modified = result["score" + BlendSearch.lagrange]
        if result["recall"] == 0.0:
            # the violated constraint must lower the (maximized) objective
            assert modified < result["score"]
            penalized += 1
        else:
            assert modified == result["score"]
            unpenalized += 1
    assert penalized == 1 and unpenalized == 1


def _modified_score(zero, sign, threshold=1):
    def evaluate_config(config):
        return {"score": 5.0, "errors": zero}

    analysis = tune.run(
        evaluate_config,
        config={"x": tune.uniform(0, 10)},
        metric="score",
        mode="min",
        metric_constraints=[("errors", sign, threshold)],
        points_to_evaluate=[{"x": 2.0}],
        num_samples=1,
        use_ray=False,
        verbose=0,
    )
    assert len(analysis.trials) == 1
    result = analysis.trials[0].last_result
    assert result["errors"] == 0 and type(result["errors"]) is type(zero)
    return result["score"], result["score" + BlendSearch.lagrange]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
@pytest.mark.parametrize("sign", ["<=", ">="])
def test_unsigned_zero_metric_constraint(dtype, sign):
    # a zero count held in a fixed-width unsigned integer must not wrap around when compared with the threshold
    score, modified = _modified_score(dtype(0), sign)
    ref_score, ref_modified = _modified_score(0.0, sign)
    assert score == ref_score
    assert modified == ref_modified
    if sign == "<=":
        # 0 <= 1 is feasible
        assert modified == score
    else:
        # 0 >= 1 is violated, so the minimized objective must get worse
        assert modified > score


@pytest.mark.parametrize("zero", [0, np.uint8(0), np.float64(0.0)], ids=["int", "uint8", "float64"])
@pytest.mark.parametrize(
    "threshold",
    [np.uint8(1), np.uint64(1), np.array(1, dtype=np.uint8)],
    ids=["uint8_scalar", "uint64_scalar", "uint8_0d_array"],
)
@pytest.mark.parametrize("sign", ["<=", ">="])
def test_unsigned_threshold_metric_constraint(zero, threshold, sign):
    # an unsigned fixed-width threshold must not wrap around either: 0 - np.uint8(1) is 255 in NumPy 2
    score, modified = _modified_score(zero, sign, threshold)
    ref_score, ref_modified = _modified_score(0.0, sign, 1)
    assert score == ref_score
    assert modified == ref_modified
    if sign == "<=":
        assert modified == score
    else:
        assert modified > score
