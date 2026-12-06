"""Tests for ``gpu_per_trial`` handling. None of these tests require a GPU."""

import logging

import numpy as np
import pytest

from flaml.automl import gpu
from flaml.automl.model import BaseEstimator, LGBMEstimator, RandomForestEstimator

xgboost = pytest.importorskip("xgboost")
from flaml.automl.model import XGBoostEstimator, XGBoostSklearnEstimator  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_warned():
    gpu._warned.clear()
    yield
    gpu._warned.clear()


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = rng.rand(200, 4)
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


# ---------------------------------------------------------------- gpu.py


@pytest.mark.parametrize(
    "version, expected",
    [("1.6.0", (1, 6)), ("1.10.2", (1, 10)), ("2.0.0rc1", (2, 0)), ("3", (3, 0)), ("0", (0, 0))],
)
def test_version_tuple(version, expected):
    assert gpu.version_tuple(version) == expected


def test_version_tuple_orders_numerically():
    # lexicographic string comparison gets this wrong: "1.10.0" < "1.6.0"
    assert gpu.version_tuple("1.10.0") > gpu.version_tuple("1.6.0")


@pytest.mark.parametrize("value", ["", "-1", "  "])
def test_cuda_unavailable_when_no_visible_devices(monkeypatch, value):
    monkeypatch.setattr(gpu, "_cuda_device_count", lambda: 8)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert gpu.cuda_available() is False


def test_cuda_available_follows_device_count(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu, "_cuda_device_count", lambda: 2)
    assert gpu.cuda_available() is True
    monkeypatch.setattr(gpu, "_cuda_device_count", lambda: 0)
    assert gpu.cuda_available() is False


# ---------------------------------------------------- estimator GPU params


@pytest.mark.parametrize("cls", [XGBoostEstimator, XGBoostSklearnEstimator])
@pytest.mark.parametrize(
    "version, expected",
    [
        ("1.7.6", {"tree_method": "gpu_hist"}),
        ("2.0.0", {"device": "cuda"}),
        ("2.1.3", {"device": "cuda"}),
        ("10.0.0", {"device": "cuda"}),  # would break with string comparison
    ],
)
def test_xgboost_gpu_params_by_version(monkeypatch, cls, version, expected):
    monkeypatch.setattr("flaml.automl.model.xgboost_version", version)
    assert cls.gpu_params(1) == expected


@pytest.mark.parametrize("cls", [BaseEstimator, LGBMEstimator, RandomForestEstimator])
def test_estimators_without_gpu_support_return_no_params(cls):
    assert cls.gpu_params(1) == {}


def test_apply_gpu_params_when_cuda_available(monkeypatch):
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: True)
    monkeypatch.setattr("flaml.automl.model.xgboost_version", "2.0.0")
    est = XGBoostSklearnEstimator(task="binary")
    kwargs = {"gpu_per_trial": 1, "sample_weight": [1]}
    est._apply_gpu_params(kwargs)
    assert est.params["device"] == "cuda"
    assert kwargs == {"sample_weight": [1]}  # consumed, other kwargs untouched


def test_apply_gpu_params_falls_back_to_cpu_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: False)
    est = XGBoostSklearnEstimator(task="binary")
    before = dict(est.params)
    with caplog.at_level(logging.WARNING, logger="flaml.automl.gpu"):
        for _ in range(3):
            est._apply_gpu_params({"gpu_per_trial": 1})
    assert est.params == before
    assert len([r for r in caplog.records if "no usable CUDA GPU" in r.message]) == 1


def test_no_warning_for_estimators_that_ignore_gpu(monkeypatch, caplog):
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: False)
    est = RandomForestEstimator(task="binary")
    with caplog.at_level(logging.WARNING, logger="flaml.automl.gpu"):
        est._apply_gpu_params({"gpu_per_trial": 1})
    assert not caplog.records


@pytest.mark.parametrize("gpu_per_trial", [None, 0, 0.0])
def test_falsy_gpu_per_trial_is_a_noop(monkeypatch, gpu_per_trial):
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: True)
    est = XGBoostSklearnEstimator(task="binary")
    before = dict(est.params)
    kwargs = {"gpu_per_trial": gpu_per_trial}
    est._apply_gpu_params(kwargs)
    assert est.params == before
    assert "gpu_per_trial" not in kwargs


def test_custom_learner_can_opt_in(monkeypatch):
    class MyEstimator(BaseEstimator):
        @classmethod
        def gpu_params(cls, gpu_per_trial):
            return {"my_device": "gpu"}

    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: True)
    est = MyEstimator(task="binary")
    est._apply_gpu_params({"gpu_per_trial": 1})
    assert est.params["my_device"] == "gpu"


# ------------------------------------------- gpu_per_trial must not leak


@pytest.mark.parametrize("gpu_per_trial", [0, 1])
@pytest.mark.parametrize("cls", [LGBMEstimator, RandomForestEstimator, XGBoostSklearnEstimator, XGBoostEstimator])
def test_gpu_per_trial_does_not_reach_the_library(monkeypatch, data, cls, gpu_per_trial):
    """Regression test: ``gpu_per_trial`` used to be forwarded to ``model.fit`` and raise a TypeError."""
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: False)  # CPU-only CI
    X, y = data
    task = "regression" if cls is XGBoostEstimator else "binary"
    est = cls(task=task, n_estimators=3)
    est.fit(X, y.astype(float) if task == "regression" else y, gpu_per_trial=gpu_per_trial)
    assert est._model is not None


def test_automl_end_to_end_with_gpu_per_trial(data):
    from flaml import AutoML

    X, y = data
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=3,
        estimator_list=["lgbm", "xgboost", "rf"],
        gpu_per_trial=1,
        n_jobs=1,
        verbose=0,
    )
    assert automl.model is not None
