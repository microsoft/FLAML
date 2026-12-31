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
        # the searcher decorates the result it is handed (use_ray=False passes it a copy of last_result)
        result = trial._last_callback_result
        modified = result["score" + BlendSearch.lagrange]
        if result["recall"] == 0.0:
            # the violated constraint must lower the (maximized) objective
            assert modified < result["score"]
            penalized += 1
        else:
            assert modified == result["score"]
            unpenalized += 1
    assert penalized == 1 and unpenalized == 1


def _modified_score(zero, sign, threshold=1, score=5.0):
    def evaluate_config(config):
        return {"score": score, "errors": zero}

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
    trial = analysis.trials[0]
    result = trial.last_result
    assert type(result["errors"]) is type(zero)
    # the searcher decorates the result it is handed (use_ray=False passes it a copy of last_result)
    return result["score"], trial._last_callback_result["score" + BlendSearch.lagrange]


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
    [
        np.uint8(1),
        np.uint64(1),
        np.array(1, dtype=np.uint8),
        np.array(np.uint8(1), dtype=object),
        np.array([np.uint8(1)], dtype=object),
    ],
    ids=["uint8_scalar", "uint64_scalar", "uint8_0d_array", "uint8_0d_object_array", "uint8_1d_object_array"],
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


def _same_values(a, b):
    return np.isfinite(a) and np.isfinite(b) and a == b


def _nested_object_array(inner):
    outer = np.empty((), dtype=object)
    outer[()] = inner
    return outer


@pytest.mark.parametrize("sign", ["<=", ">="])
@pytest.mark.parametrize(
    "errors",
    [
        np.array(0, dtype=np.uint8),
        np.array(0, dtype=np.uint64),
        np.array(0.0, dtype=np.float32),
        np.array(0),
        np.array([0], dtype=np.uint8),
        np.array([[0]], dtype=np.uint8),
        np.array(np.uint8(0), dtype=object),
        np.array([np.uint8(0)], dtype=object),
        _nested_object_array(np.array(0, dtype=np.uint8)),
    ],
    ids=[
        "uint8_0d_array",
        "uint64_0d_array",
        "float32_0d_array",
        "int_0d_array",
        "uint8_1d_array",
        "uint8_2d_array",
        "uint8_0d_object_array",
        "uint8_1d_object_array",
        "nested_uint8_object_array",
    ],
)
def test_zero_dimensional_array_metric_constraint(errors, sign):
    # a 0-d array behaves like the number it holds (np.array(0, dtype=np.uint8) wrapped around like a uint8 scalar)
    score, modified = _modified_score(errors, sign, score=5.0)
    ref_score, ref_modified = _modified_score(0.0, sign, score=5.0)
    assert score == ref_score == 5.0
    assert _same_values(modified, ref_modified)
    assert modified == (5.0 if sign == "<=" else ref_modified)


@pytest.mark.parametrize("sign", ["<=", ">="])
@pytest.mark.parametrize(
    "score",
    [np.float16(5), np.float32(5), np.int8(5)],
    ids=["f16", "f32", "i8"],
)
@pytest.mark.parametrize("errors", [np.float64(2), 2.0, np.float64(0)], ids=["f64_two", "float_two", "f64_zero"])
def test_numpy_objective_is_not_promoted_into_infinity(score, errors, sign):
    # np.float16(5) + 1e10 * 1.0 overflows float16: the penalty is added to the Python number, the reported
    # score stays as it was returned
    result_score, modified = _modified_score(errors, sign, 1, score=score)
    ref_score, ref_modified = _modified_score(errors.item() if hasattr(errors, "item") else errors, sign, 1, 5.0)
    assert type(result_score) is type(score)
    assert result_score == 5
    assert _same_values(modified, ref_modified)


def _wrapped_uint8_zero(depth):
    value = np.uint8(0)
    for _ in range(depth):
        value = _nested_object_array(value)
    return value


@pytest.mark.parametrize("depth", [1, 7, 8, 9, 65])
@pytest.mark.parametrize("sign", ["<=", ">="])
def test_unsigned_zero_wrapped_in_many_object_arrays(depth, sign):
    # however deep the wrapping, the NumPy scalar inside must become a Python number,
    # or 0 - np.uint8(1) wraps around to 255 under NumPy 2
    score, modified = _modified_score(_wrapped_uint8_zero(depth), sign, 1, score=5.0)
    ref_score, ref_modified = _modified_score(0.0, sign, 1, score=5.0)
    assert score == ref_score == 5.0
    assert modified == ref_modified


@pytest.mark.parametrize("sign", ["<=", ">="])
@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "in_object_array"])
def test_masked_metric_value_is_not_read_as_zero(sign, wrapped):
    # a masked (missing) measurement is not a 0.0: like an absent one, it violates "<=" and ">="
    masked = _nested_object_array(np.ma.masked) if wrapped else np.ma.masked
    score, modified = _modified_score(masked, sign, 1, score=5.0)
    assert score == 5.0
    assert modified == _modified_score(None, sign, 1, score=5.0)[1] > 5.0


@pytest.mark.parametrize("scalar", [np.longdouble(5), np.clongdouble(5), np.float64(5)])
def test_scalar_without_a_python_equivalent_is_converted_in_one_step(scalar):
    import threading

    from flaml.tune.searcher.blendsearch import _as_python_number

    # np.longdouble.item() hands back a NumPy scalar again: the conversion must stop there, not loop
    out = []
    worker = threading.Thread(target=lambda: out.append(_as_python_number(scalar)), daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive()
    assert out[0] == scalar


def _masked(data, dtype, shape):
    return np.ma.masked_array(np.full(shape, data, dtype=dtype), mask=np.ones(shape, dtype=bool))


@pytest.mark.parametrize("sign", ["<=", ">="])
@pytest.mark.parametrize(
    "missing",
    [
        _masked(2.0, float, (1,)),
        _masked(2.0, float, (1, 1)),
        _masked(None, object, ()),
        _masked(None, object, (1,)),
        np.array([None], dtype=object),
        np.array(None, dtype=object),
    ],
    ids=[
        "float_1d",
        "float_2d",
        "object_0d_none",
        "object_1d_none",
        "unmasked_object_1d_none",
        "unmasked_object_0d_none",
    ],
)
def test_masked_array_metric_value_is_a_violation_not_compared(sign, missing):
    # a still-masked value is a missing measurement: it gets the penalty of an absent one, as a scalar
    score, modified = _modified_score(missing, sign, 1, score=5.0)
    assert score == 5.0
    assert modified == _modified_score(None, sign, 1, score=5.0)[1] > 5.0 and type(modified) is float
