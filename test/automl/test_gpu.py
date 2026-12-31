"""Tests for ``gpu_per_trial`` handling. None of these tests require a GPU or CUDA."""

import functools
import logging
import os
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone

from flaml import AutoML
from flaml.automl import gpu
from flaml.automl import model as flaml_model
from flaml.automl.logger import logger as flaml_logger
from flaml.automl.model import (
    BaseEstimator,
    CatBoostEstimator,
    LGBMEstimator,
    RandomForestEstimator,
    TransformersEstimator,
)

xgboost = pytest.importorskip("xgboost")
from flaml.automl.model import XGBoostEstimator, XGBoostSklearnEstimator  # noqa: E402

SMI_OUTPUT = "GPU 0: NVIDIA A100 (UUID: GPU-aaaa1111-2222)\n" "GPU 1: NVIDIA A100 (UUID: GPU-bbbb3333-4444)\n"


REAL_XGBOOST_BUILT_WITH_CUDA = flaml_model._xgboost_built_with_cuda
REAL_DRIVER_DEVICE_COUNT = gpu._driver_device_count


class XGBoostError(Exception):
    """Stands in for xgboost.core.XGBoostError (the recovery logic goes by the exception's name)."""


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # whatever the host's xgboost was built with: tests that care about the build check set it themselves
    monkeypatch.setattr("flaml.automl.model._xgboost_built_with_cuda", lambda: True)
    # the real CUDA driver probe (a subprocess) is bypassed: tests exercise the heuristics unless they set it
    REAL_DRIVER_DEVICE_COUNT.cache_clear()
    monkeypatch.setattr(gpu, "_driver_device_count", lambda visible: None)
    gpu._warned.clear()
    gpu._unusable.clear()
    gpu._nvidia_smi_devices.cache_clear()
    gpu._torch_device_count.cache_clear()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    yield
    gpu._warned.clear()
    gpu._unusable.clear()
    gpu._nvidia_smi_devices.cache_clear()
    gpu._torch_device_count.cache_clear()
    REAL_DRIVER_DEVICE_COUNT.cache_clear()


@pytest.fixture
def flaml_log():
    """Collect records of the logger that ``AutoML.fit(verbose=...)`` controls."""
    records = []

    class _Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler, old_level = _Handler(), flaml_logger.level
    flaml_logger.addHandler(handler)
    flaml_logger.setLevel(logging.WARNING)
    yield records
    flaml_logger.removeHandler(handler)
    flaml_logger.setLevel(old_level)


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = rng.rand(200, 4)
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


def _cuda(monkeypatch, available):
    monkeypatch.setattr("flaml.automl.model.cuda_available", lambda: available)


def _fake_torch(monkeypatch, count):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: count)
    monkeypatch.setitem(sys.modules, "torch", torch)


def _fake_nvidia_smi(monkeypatch, output=SMI_OUTPUT, returncode=0):
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if output is not None else None)
    monkeypatch.setattr(
        gpu.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=output or "", returncode=returncode)
    )


# ------------------------------------------------------------------ gpu.py: versions


@pytest.mark.parametrize(
    "version, expected",
    [("1.6.0", (1, 6)), ("1.10.2", (1, 10)), ("2.0.0rc1", (2, 0)), ("3", (3, 0)), ("0", (0, 0))],
)
def test_version_tuple(version, expected):
    assert gpu.version_tuple(version) == expected


def test_version_tuple_orders_numerically():
    # lexicographic string comparison gets this wrong: "1.10.0" < "1.6.0"
    assert gpu.version_tuple("1.10.0") > gpu.version_tuple("1.6.0")


# ------------------------------------------------------------------ gpu.py: discovery


def test_cpu_only_torch_does_not_hide_gpus_found_by_nvidia_smi(monkeypatch):
    """A CPU-only PyTorch reports 0 devices; XGBoost can still use the GPUs nvidia-smi sees."""
    _fake_torch(monkeypatch, 0)
    _fake_nvidia_smi(monkeypatch)
    assert gpu.cuda_available() is True


@pytest.mark.parametrize("torch_count, expected", [(2, True), (0, False)])
def test_torch_is_the_fallback_when_nvidia_smi_is_missing(monkeypatch, torch_count, expected):
    _fake_nvidia_smi(monkeypatch, output=None)
    _fake_torch(monkeypatch, torch_count)
    assert gpu.cuda_available() is expected


def test_no_gpu_without_nvidia_smi_and_torch(monkeypatch):
    _fake_nvidia_smi(monkeypatch, output=None)
    monkeypatch.setitem(sys.modules, "torch", None)  # makes ``import torch`` raise ImportError
    assert gpu.cuda_available() is False


@pytest.mark.parametrize(
    "visible, expected",
    [
        (None, True),
        ("0", True),
        ("1", True),
        ("2", False),  # only devices 0 and 1 exist
        ("0,5", True),  # like CUDA: stops at the first invalid entry, device 0 stays visible
        ("5,0", False),
        ("", False),
        ("-1", False),
        ("GPU-aaaa", True),  # UUID prefix
        ("GPU-zzzz", False),
        ("GPU-bbbb3333,0", True),
        ("GPU-", False),  # ambiguous prefix: matches both GPUs, so it identifies none
        ("GPU-,0", False),
        ("0,GPU-", True),  # stops at the first invalid entry; device 0 stays visible
    ],
)
def test_cuda_visible_devices_is_honored_with_nvidia_smi(monkeypatch, visible, expected):
    _fake_nvidia_smi(monkeypatch)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert gpu.cuda_available() is expected


@pytest.mark.parametrize("visible, expected", [("", False), ("-1", False), ("3", True)])
def test_cuda_visible_devices_with_torch_fallback(monkeypatch, visible, expected):
    # torch already applies CUDA_VISIBLE_DEVICES to its own count, so only "no devices" values matter here
    _fake_nvidia_smi(monkeypatch, output=None)
    _fake_torch(monkeypatch, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert gpu.cuda_available() is expected


def test_abbreviated_uuid_must_identify_exactly_one_device(monkeypatch):
    """NVIDIA requires an abbreviated UUID to be unique; a shared prefix must not count as available."""
    _fake_nvidia_smi(
        monkeypatch,
        output="GPU 0: A100 (UUID: GPU-aaaa1111-2222)\nGPU 1: A100 (UUID: GPU-aaaa9999-8888)\n",
    )
    for visible, expected in (("GPU-aaaa", False), ("GPU-aaaa1", True), ("GPU-aaaa9", True), ("GPU-", False)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert gpu.cuda_available() is expected, visible


def test_torch_fallback_is_probed_again_when_visibility_changes(monkeypatch):
    """A count that torch filtered by an empty CUDA_VISIBLE_DEVICES must not stick once it is changed."""
    _fake_nvidia_smi(monkeypatch, output=None)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 0 if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else 1)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu.cuda_available() is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert gpu.cuda_available() is True
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu.cuda_available() is False
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert gpu.cuda_available() is True


@pytest.mark.parametrize(
    "output, returncode, torch_count, expected",
    [
        ("GPU 0: GPU is lost\n", 1, 0, False),  # error text that merely looks like a GPU line
        ("GPU 0: GPU is lost\n", 0, 0, False),  # no UUID: not a usable device even with exit code 0
        ("GPU 0: A100 (UUID: GPU-aaaa1111-2222)\n", 1, 0, False),  # failed run: output is not trusted
        ("Unable to determine the device handle for GPU 0\n", 9, 2, True),  # failed smi: torch decides
        ("GPU 0: A100 (UUID: GPU-aaaa1111-2222)\n", 0, 0, True),  # healthy smi beats a CPU-only torch
    ],
)
def test_failed_nvidia_smi_is_not_trusted(monkeypatch, output, returncode, torch_count, expected):
    _fake_nvidia_smi(monkeypatch, output=output, returncode=returncode)
    _fake_torch(monkeypatch, torch_count)
    assert gpu.cuda_available() is expected


LEGACY_MIG_OUTPUT = (
    "GPU 0: A100 (UUID: GPU-aaaa1111-2222)\n"
    "  MIG 1g.5gb     Device  0: (UUID: MIG-GPU-aaaa1111-2222/1/0)\n"
    "  MIG 1g.5gb     Device  1: (UUID: MIG-GPU-aaaa1111-2222/2/0)\n"
)
MODERN_MIG_OUTPUT = (
    "GPU 0: A100 (UUID: GPU-aaaa1111-2222)\n"
    "  MIG 1g.5gb     Device  0: (UUID: MIG-8f2a1b3c-1111-2222-3333-444455556666)\n"
)


@pytest.mark.parametrize(
    "output, visible, expected",
    [
        (LEGACY_MIG_OUTPUT, "MIG-GPU-aaaa1111-2222/1/0", True),  # legacy MIG-GPU-<uuid>/<gi>/<ci>
        (LEGACY_MIG_OUTPUT, "MIG-GPU-aaaa1111-2222/2/0", True),
        (LEGACY_MIG_OUTPUT, "MIG-GPU-aaaa1111-2222/9/0", False),  # no such instance
        (LEGACY_MIG_OUTPUT, "MIG-GPU-aaaa1111-2222", False),  # prefix of both instances: ambiguous
        (LEGACY_MIG_OUTPUT, "MIG-GPU-aaaa1111-2222/1", True),  # unique prefix
        (LEGACY_MIG_OUTPUT, "GPU-aaaa1111-2222", True),
        (MODERN_MIG_OUTPUT, "MIG-8f2a1b3c-1111-2222-3333-444455556666", True),
        (MODERN_MIG_OUTPUT, "MIG-8f2a", True),
        (MODERN_MIG_OUTPUT, "MIG-ffff", False),
    ],
)
def test_mig_identifiers_in_cuda_visible_devices(monkeypatch, output, visible, expected):
    """Legacy MIG ids contain non-hex characters and slashes; they must be parsed as a whole."""
    _fake_nvidia_smi(monkeypatch, output=output)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert gpu.cuda_available() is expected


UUIDS = ("GPU-aaaa1111-2222", "GPU-bbbb3333-4444")


@pytest.mark.parametrize(
    "visible, expected",
    [
        ("0", 1),
        ("0,1", 2),
        ("0, 1", 2),
        (" 0", 1),
        ("0,2", 1),  # stops at the first invalid entry
        ("2,0", 0),
        ("", 0),
        ("-1", 0),
        ("0,0", 0),  # a device listed twice invalidates the whole list (falls back to CPU)
        ("0,1,0", 0),
        ("GPU-aaaa", 1),
        (" GPU-aaaa", 1),  # leading whitespace must not change how the value is read
        ("GPU-aaaa, GPU-bbbb", 2),
        ("GPU-aaaa,GPU-aaaa", 0),
        ("GPU-aaaa,GPU-aaaa1111", 0),  # two different prefixes naming the same device
        ("GPU-", 0),  # ambiguous prefix
        ("GPU-zzzz", 0),
        ("0,GPU-aaaa", 1),  # lists that mix indices and UUIDs stop at the first mismatch
        ("GPU-aaaa,0", 1),
    ],
)
def test_visible_count_parsing(visible, expected):
    assert gpu._visible_count(2, UUIDS, visible) == expected


def _torch_build(monkeypatch, count, hip):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: count)
    torch.version = types.SimpleNamespace(hip=hip)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize("hip, expected", [(None, True), ("6.2.41134", False)])
def test_rocm_builds_of_torch_do_not_count_as_cuda(monkeypatch, hip, expected):
    """On AMD (ROCm) builds torch.cuda.device_count() counts AMD GPUs, which XGBoost's CUDA mode cannot use."""
    _fake_nvidia_smi(monkeypatch, output=None)
    _torch_build(monkeypatch, 2, hip)
    assert gpu.cuda_available() is expected


def test_healthy_nvidia_smi_wins_over_a_rocm_torch(monkeypatch):
    _fake_nvidia_smi(monkeypatch)
    _torch_build(monkeypatch, 2, "6.2.41134")
    assert gpu.cuda_available() is True


@pytest.mark.parametrize("visible, expected", [("0", True), ("0,0", False), ("0,1", True), (" GPU-aaaa", True)])
def test_cuda_available_with_duplicate_and_padded_masks(monkeypatch, visible, expected):
    _fake_nvidia_smi(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert gpu.cuda_available() is expected


def test_torch_fallback_follows_consecutive_visibility_masks(monkeypatch):
    """A count filtered by one mask must never be reused for another, in either direction."""
    _fake_nvidia_smi(monkeypatch, output=None)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        device_count=lambda: 1 if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "0") else 0
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    for visible, expected in (("", False), ("0", True), ("5", False), ("0", True), (None, True), ("5", False)):
        if visible is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert gpu.cuda_available() is expected, visible


# ------------------------------------------------------------------ warning behaviour


def test_fallback_warns_once_per_estimator_class(monkeypatch, flaml_log):
    _cuda(monkeypatch, False)
    est = XGBoostSklearnEstimator(task="binary")
    for _ in range(3):
        est._apply_gpu_params({"gpu_per_trial": 1})
    assert [r.getMessage() for r in flaml_log if "no usable CUDA GPU" in r.getMessage()] == [
        "gpu_per_trial was set but no usable CUDA GPU was found; XGBoostSklearnEstimator will be trained on CPU."
    ]


def test_no_warning_for_estimators_that_ignore_gpu(monkeypatch, flaml_log):
    _cuda(monkeypatch, False)
    RandomForestEstimator(task="binary")._apply_gpu_params({"gpu_per_trial": 1})
    assert not flaml_log


@pytest.mark.parametrize("verbose, expect_warning", [(0, False), (3, True)])
def test_warning_respects_automl_verbosity(monkeypatch, flaml_log, data, verbose, expect_warning):
    from flaml import AutoML

    _cuda(monkeypatch, False)
    X, y = data
    AutoML().fit(
        X,
        y,
        task="classification",
        time_budget=3,
        estimator_list=["xgboost"],
        gpu_per_trial=1,
        n_jobs=1,
        verbose=verbose,
    )
    assert any("no usable CUDA GPU" in r.getMessage() for r in flaml_log) is expect_warning


# ------------------------------------------------------------------ the hook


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


@pytest.mark.parametrize("cls", [BaseEstimator, LGBMEstimator, RandomForestEstimator, CatBoostEstimator])
def test_estimators_without_gpu_support_return_no_params(cls):
    assert cls.gpu_params(1) == {}


@pytest.mark.parametrize("gpu_per_trial", [None, 0, 0.0])
def test_falsy_gpu_per_trial_is_a_noop(monkeypatch, gpu_per_trial):
    _cuda(monkeypatch, True)
    est = XGBoostSklearnEstimator(task="binary")
    before = dict(est.params)
    kwargs = {"gpu_per_trial": gpu_per_trial}
    est._apply_gpu_params(kwargs)
    assert est.params == before
    assert "gpu_per_trial" not in kwargs


# ------------------------------------------------------------------ backend harness


class _Booster:
    best_iteration = 0


class Harness:
    """Fits an XGBoost estimator against a recording stand-in for the real backend."""

    def __init__(self, monkeypatch, stack, version="2.1.0", sparse=False, fail=None, **config):
        """``config`` is passed to the estimator's constructor, i.e. it is what the caller supplied.
        ``fail`` is an exception that the backend raises whenever it is asked to train on the GPU."""
        self.stack, self.sparse, self.backend_params, self.rounds = stack, sparse, [], []
        monkeypatch.setattr("flaml.automl.model.xgboost_version", version)
        rng = np.random.RandomState(0)
        self.X = rng.rand(100, 4)
        if sparse:
            self.X = csr_matrix(self.X)
        self.y = (rng.rand(100) > 0.5).astype(int)

        def wants_gpu(params):
            return str(params.get("device", "")).startswith("cuda") or params.get("tree_method") == "gpu_hist"

        if stack == "sklearn":
            self.est = XGBoostSklearnEstimator(task="binary", n_estimators=3, **config)
            self.est._xgb_version = version
            backend_params = self.backend_params

            class Backend:
                def __init__(self, **params):
                    self.params = dict(params)
                    backend_params.append(dict(params))

                def fit(self, X, y, **kwargs):
                    if fail is not None and wants_gpu(self.params):
                        raise fail
                    return self

                def set_params(self, **kwargs):
                    return self

                def get_booster(self):
                    return types.SimpleNamespace(best_iteration=0)

            self.backend = self.est.estimator_class = Backend
        else:
            self.est = XGBoostEstimator(task="regression", n_estimators=3, **config)
            self.y = self.y.astype(float)
            monkeypatch.setattr(xgboost, "__version__", version)

            def train(params, dtrain, num_boost_round, **kwargs):
                self.backend_params.append(dict(params))
                self.rounds.append(num_boost_round)
                if fail is not None and wants_gpu(params):
                    raise fail
                return _Booster()

            monkeypatch.setattr(xgboost, "train", train)

    def fit(self, monkeypatch, gpu_per_trial=1, cuda=True):
        _cuda(monkeypatch, cuda)
        self.est.params.setdefault("n_estimators", 3)  # the native fit consumes it
        kwargs = {} if gpu_per_trial is None else {"gpu_per_trial": gpu_per_trial}
        self.est.fit(self.X, self.y, **kwargs)
        return self.backend_params[-1]


@pytest.fixture(params=["sklearn", "native"])
def stack(request):
    return request.param


def test_gpu_params_reach_the_backend_only_while_fitting(monkeypatch, stack):
    h = Harness(monkeypatch, stack)
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == "cuda"
    assert "device" not in h.est.params  # not kept on the estimator afterwards


def test_refit_does_not_keep_an_earlier_gpu_choice(monkeypatch, stack):
    """Review finding: refits after gpu_per_trial=0 / unavailable CUDA reused the earlier device=cuda."""
    h = Harness(monkeypatch, stack)
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == "cuda"
    assert "device" not in h.fit(monkeypatch, 0, cuda=True)
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == "cuda"
    assert "device" not in h.fit(monkeypatch, None, cuda=True)
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == "cuda"
    assert "device" not in h.fit(monkeypatch, 1, cuda=False)
    assert "device" not in h.est.params


def test_a_failing_fit_still_restores_the_parameters(monkeypatch):
    h = Harness(monkeypatch, "native")
    monkeypatch.setattr(xgboost, "train", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    _cuda(monkeypatch, True)
    with pytest.raises(RuntimeError):
        h.est.fit(h.X, h.y, gpu_per_trial=1)
    assert "device" not in h.est.params
    assert h.est.__dict__["_gpu_fit_active"] is False


def test_explicit_device_is_never_overwritten(monkeypatch, stack):
    h = Harness(monkeypatch, stack)
    h.est.params["device"] = "cuda:1"
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == "cuda:1"
    assert h.est.params["device"] == "cuda:1"  # and it is not removed afterwards either


@pytest.mark.parametrize("explicit, backend, after", [("exact", "exact", "exact")])
def test_old_xgboost_only_replaces_flaml_default_tree_method(monkeypatch, stack, explicit, backend, after):
    h = Harness(monkeypatch, stack, version="1.7.6")
    h.est.params["tree_method"] = explicit
    assert h.fit(monkeypatch, 1, cuda=True)["tree_method"] == backend
    assert h.est.params["tree_method"] == after


def test_explicit_exact_tree_method_stays_on_cpu(monkeypatch, stack):
    """Review finding: XGBoost >= 2 got device=cuda even with an explicit, CPU-only tree_method=exact."""
    h = Harness(monkeypatch, stack, version="2.1.0")
    h.est.params["tree_method"] = "exact"
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert "device" not in backend
    assert backend["tree_method"] == "exact"
    assert h.est.params["tree_method"] == "exact"


@pytest.mark.parametrize("method", ["hist", "approx"])
def test_gpu_compatible_explicit_tree_methods_still_use_the_gpu(monkeypatch, stack, method):
    h = Harness(monkeypatch, stack, version="2.1.0")
    h.est.params["tree_method"] = method
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert backend["device"] == "cuda"
    assert backend["tree_method"] == method
    assert h.est.params["tree_method"] == method and "device" not in h.est.params


def test_sparse_input_keeps_gpu_hist_on_old_xgboost(monkeypatch, stack):
    """Review finding: on xgboost < 1.6 the sparse-input fallback overwrote gpu_hist with auto."""
    h = Harness(monkeypatch, stack, version="1.5.2", sparse=True)
    assert h.fit(monkeypatch, 1, cuda=True)["tree_method"] == "gpu_hist"
    assert h.fit(monkeypatch, 1, cuda=False)["tree_method"] == "auto"  # CPU behaviour is unchanged


# ------------------------------------------------------------------ custom learners and coverage


class _Recorder(BaseEstimator):
    @classmethod
    def gpu_params(cls, gpu_per_trial):
        return {"my_device": "gpu"}

    def _record(self, kwargs):
        self.seen = {"kwargs": dict(kwargs), "params": dict(self.params)}
        return 0.0


class _OverridesFit(_Recorder):
    def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
        return self._record(kwargs)


class _OverridesUnderscoreFit(_Recorder):
    def _fit(self, X_train, y_train, **kwargs):
        return self._record(kwargs)


class _NestedFit(_OverridesFit):
    def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
        return super().fit(X_train, y_train, budget, free_mem_ratio, **kwargs)


class _CallsBaseFit(_OverridesUnderscoreFit):
    """Overrides fit but delegates to BaseEstimator.fit, like many custom learners do."""

    def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kwargs):
        return super().fit(X_train, y_train, budget, free_mem_ratio, **kwargs)


class _Passthrough(_OverridesUnderscoreFit):
    GPU_PER_TRIAL_PASSTHROUGH = True


@pytest.mark.parametrize("cls", [_OverridesFit, _NestedFit])
def test_a_custom_fit_override_receives_gpu_per_trial_unchanged(monkeypatch, cls):
    """Review finding: existing custom learners that read gpu_per_trial in their own fit keep getting it."""
    _cuda(monkeypatch, True)
    est = cls(task="binary")
    est.fit(np.zeros((3, 2)), np.zeros(3), gpu_per_trial=2)
    assert est.seen["kwargs"] == {"gpu_per_trial": 2}
    assert "my_device" not in est.seen["params"]  # it owns its fit, so FLAML does not configure the GPU for it


@pytest.mark.parametrize("cls", [_OverridesUnderscoreFit, _CallsBaseFit])
def test_custom_learner_opts_in_with_the_hook_alone(monkeypatch, cls):
    """Overriding gpu_params is enough for learners that use BaseEstimator.fit, directly or through super()."""
    _cuda(monkeypatch, True)
    est = cls(task="binary")
    est.fit(np.zeros((3, 2)), np.zeros(3), gpu_per_trial=1)
    assert est.seen["params"]["my_device"] == "gpu"
    assert "gpu_per_trial" not in est.seen["kwargs"]
    assert "my_device" not in est.params


def test_custom_learner_without_gpu_available_falls_back(monkeypatch):
    _cuda(monkeypatch, False)
    est = _OverridesUnderscoreFit(task="binary")
    est.fit(np.zeros((3, 2)), np.zeros(3), gpu_per_trial=1)
    assert "my_device" not in est.seen["params"]
    assert "gpu_per_trial" not in est.seen["kwargs"]


def test_passthrough_learner_receives_gpu_per_trial_untouched(monkeypatch):
    _cuda(monkeypatch, True)
    est = _Passthrough(task="binary")
    est.fit(np.zeros((3, 2)), np.zeros(3), gpu_per_trial=2)
    assert est.seen["kwargs"] == {"gpu_per_trial": 2}
    assert "my_device" not in est.seen["params"]


def _all_subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _all_subclasses(sub)


def test_every_estimator_overriding_fit_is_covered():
    """Covers CatBoost, the Spark estimators and the time series estimators as well."""
    try:  # these modules may need optional dependencies
        import flaml.automl.time_series.tft  # noqa: F401
    except Exception:
        pass
    try:
        import flaml.automl.time_series.ts_model  # noqa: F401
    except Exception:
        pass
    checked = 0
    for cls in _all_subclasses(BaseEstimator):
        if cls.__module__.startswith("flaml") and "fit" in cls.__dict__:
            checked += 1
            assert cls.GPU_PER_TRIAL_PASSTHROUGH or getattr(cls.fit, "_gpu_wrapped", False), cls
    assert checked >= 10


def test_estimators_that_read_gpu_per_trial_themselves_get_it_passed_through():
    assert TransformersEstimator.GPU_PER_TRIAL_PASSTHROUGH is True
    try:
        from flaml.automl.time_series.tft import TemporalFusionTransformerEstimator
    except Exception:
        pytest.skip("time series dependencies are not installed")
    assert TemporalFusionTransformerEstimator.GPU_PER_TRIAL_PASSTHROUGH is True


@pytest.mark.parametrize("gpu_per_trial", [0, 1])
@pytest.mark.parametrize("cls", [LGBMEstimator, RandomForestEstimator, XGBoostSklearnEstimator, XGBoostEstimator])
def test_gpu_per_trial_does_not_reach_the_library(monkeypatch, data, cls, gpu_per_trial):
    """Regression test: ``gpu_per_trial`` used to be forwarded to ``model.fit`` and raise a TypeError."""
    _cuda(monkeypatch, False)  # CPU-only CI
    X, y = data
    task = "regression" if cls is XGBoostEstimator else "binary"
    est = cls(task=task, n_estimators=3)
    est.fit(X, y.astype(float) if task == "regression" else y, gpu_per_trial=gpu_per_trial)
    assert est._model is not None


@pytest.mark.parametrize("gpu_per_trial", [0, 1])
def test_catboost_does_not_receive_gpu_per_trial(monkeypatch, tmp_path, data, gpu_per_trial):
    """Review finding: CatBoost's fit bypasses BaseEstimator._fit and forwarded the keyword to the library."""
    pytest.importorskip("catboost")
    monkeypatch.chdir(tmp_path)
    X, y = data
    est = CatBoostEstimator(task="binary", n_estimators=5, learning_rate=0.1, early_stopping_rounds=3)
    est.fit(X, y, gpu_per_trial=gpu_per_trial)
    assert est._model is not None


def test_automl_end_to_end_with_gpu_per_trial(monkeypatch, data):
    from flaml import AutoML

    _cuda(monkeypatch, False)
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


# ------------------------------------------------------------------ xgboost build, TFT, Ray


def test_xgboost_built_with_cuda_reads_build_info(monkeypatch):
    monkeypatch.setattr(xgboost, "build_info", lambda: {"USE_CUDA": True}, raising=False)
    assert REAL_XGBOOST_BUILT_WITH_CUDA() is True
    monkeypatch.setattr(xgboost, "build_info", lambda: {"USE_CUDA": False}, raising=False)
    assert REAL_XGBOOST_BUILT_WITH_CUDA() is False


def test_xgboost_without_build_info_is_assumed_capable(monkeypatch):
    def broken():
        raise AttributeError("old xgboost")

    monkeypatch.setattr(xgboost, "build_info", broken, raising=False)
    assert REAL_XGBOOST_BUILT_WITH_CUDA() is True


def test_cpu_only_xgboost_build_stays_on_cpu_with_one_warning(monkeypatch, stack, flaml_log):
    """A GPU may exist while the installed xgboost cannot use it; requesting CUDA would only crash."""
    monkeypatch.setattr("flaml.automl.model._xgboost_built_with_cuda", lambda: False)
    h = Harness(monkeypatch, stack)
    for _ in range(2):
        assert "device" not in h.fit(monkeypatch, 1, cuda=True)
    assert [r.getMessage() for r in flaml_log if "built without CUDA" in r.getMessage()] == [
        "gpu_per_trial was set but the installed xgboost was built without CUDA support; "
        "the XGBoost estimators will be trained on CPU."
    ]


@pytest.mark.parametrize(
    "gpu_per_trial, params, cuda, expected",
    [
        (1, {"gpus", "max_epochs"}, True, {"gpus": 1}),
        (2, {"gpus", "devices"}, True, {"gpus": 2}),  # the old argument wins where both exist, as before
        (1, {"devices", "accelerator"}, True, {"accelerator": "gpu", "devices": 1}),
        (-1, {"devices"}, True, {"accelerator": "gpu", "devices": "auto"}),
        (1, {"devices"}, False, {}),  # no CUDA: stay on the CPU
        (0, {"devices"}, True, {"accelerator": "cpu", "devices": 1}),  # Lightning >= 2 would pick CUDA by itself
        (0, {"devices"}, False, {"accelerator": "cpu", "devices": 1}),
        (0, {"gpus"}, True, {"gpus": 0}),
        (0.0, {"devices"}, True, {"accelerator": "cpu", "devices": 1}),
        (None, {"devices"}, True, {}),  # not requested: Lightning's own default
        (None, {"gpus"}, True, {}),
        (1, {"max_epochs"}, True, {}),
        (0, {"max_epochs"}, True, {}),
        (0.5, {"devices"}, True, {"accelerator": "gpu", "devices": 1}),  # device counts must be whole numbers
        (1.0, {"gpus"}, True, {"gpus": 1}),
        (1.5, {"devices"}, True, {"accelerator": "gpu", "devices": 2}),
        (2.0, {"devices"}, True, {"accelerator": "gpu", "devices": 2}),
        (-1, {"gpus"}, True, {"gpus": -1}),  # all devices stay all devices
    ],
)
def test_trainer_gpu_kwargs(gpu_per_trial, params, cuda, expected):
    assert gpu.trainer_gpu_kwargs(gpu_per_trial, params, cuda) == expected


def test_tft_reads_gpu_per_trial_from_fit_kwargs():
    """Review finding: TFT read self._kwargs, which only TransformersEstimator ever sets (AttributeError on CUDA)."""
    import pathlib

    source = (pathlib.Path(gpu.__file__).parent / "time_series" / "tft.py").read_text()
    assert "self._kwargs.get" not in source
    assert 'trainer_gpu_kwargs(kwargs.get("gpu_per_trial")' in source


def _fake_ray(initialized, gpus=None, local=True):
    """``local``: this process started the cluster (so it cannot grow); otherwise it connected to an existing one."""
    resources = {"CPU": 8.0} if gpus is None else {"CPU": 8.0, "GPU": gpus}
    worker = types.SimpleNamespace(_global_node=types.SimpleNamespace(head=local))
    return types.SimpleNamespace(
        is_initialized=lambda: initialized,
        cluster_resources=lambda: resources,
        _private=types.SimpleNamespace(worker=worker),
    )


@pytest.mark.parametrize("cluster_gpus, expected", [(None, 0), (0.0, 0), (1.0, 1), (4.0, 1)])
def test_ray_gpu_reservation_follows_the_cluster(cluster_gpus, expected):
    """Review finding: reserving a GPU that no node has makes Ray wait forever and blocks the CPU fallback."""
    assert gpu.effective_gpu_reservation(1, _fake_ray(True, cluster_gpus)) == expected


@pytest.mark.parametrize(
    "request_, local_gpus, expected",
    [(0.5, 1, 0.5), (0.5, 0, 0), (1, 1, 1), (2, 1, 0), (2, 2, 2), (3, 2, 0)],
)
def test_reservation_without_a_running_ray_uses_this_machine(monkeypatch, request_, local_gpus, expected):
    monkeypatch.setattr(gpu, "cuda_device_count", lambda: local_gpus)
    assert gpu.effective_gpu_reservation(request_, _fake_ray(False, gpus=8.0)) == expected
    assert gpu.effective_gpu_reservation(request_, None) == expected


@pytest.mark.parametrize("request_", [0, None])
def test_a_falsy_gpu_request_is_returned_unchanged(request_):
    assert gpu.effective_gpu_reservation(request_, _fake_ray(True, None)) == request_


def test_a_dropped_reservation_warns_once(flaml_log):
    for _ in range(3):
        assert gpu.effective_gpu_reservation(1, _fake_ray(True, None)) == 0
    assert [r.getMessage() for r in flaml_log] == [
        "gpu_per_trial was set but no GPU is available to reserve; the trials will be trained on CPU."
    ]


@pytest.mark.parametrize(
    "request_, cluster_gpus, expected",
    [
        (2, 1.0, 0),  # review finding: two GPUs per trial on a one-GPU cluster can never be scheduled
        (1.5, 1.0, 0),
        (3, 2.0, 0),
        (1, 1.0, 1),  # exactly the capacity is fine
        (2, 2.0, 2),
        (0.5, 1.0, 0.5),  # valid fractional requests are preserved
        (0.25, 1.0, 0.25),
        (-1, 2.0, 2),  # "all GPUs" style requests are left to the estimator when there are GPUs
        (-1, None, 0),
    ],
)
def test_ray_reservation_never_exceeds_cluster_capacity(request_, cluster_gpus, expected):
    assert gpu.effective_gpu_reservation(request_, _fake_ray(True, cluster_gpus)) == expected


def _node(gpus, alive=True):
    resources = {"CPU": 4.0}
    if gpus:
        resources["GPU"] = gpus
    return {"Alive": alive, "Resources": resources}


@pytest.mark.parametrize(
    "nodes, request_, expected",
    [
        ([_node(1.0), _node(1.0)], 2, 0),  # two GPUs in total, but no single node has two
        ([_node(1.0), _node(1.0)], 1, 1),
        ([_node(0), _node(4.0)], 4, 4),
        ([_node(1.0), _node(8.0, alive=False)], 2, 0),  # a dead node does not count
    ],
)
def test_ray_reservation_must_fit_on_a_single_node(nodes, request_, expected):
    ray = _fake_ray(True, gpus=sum(n["Resources"].get("GPU", 0) for n in nodes))
    ray.nodes = lambda: nodes
    assert gpu.effective_gpu_reservation(request_, ray) == expected


def test_ray_reservation_falls_back_to_the_cluster_total_without_node_information():
    ray = _fake_ray(True, gpus=2.0)

    def broken():
        raise RuntimeError("no node information")

    ray.nodes = broken
    assert gpu.effective_gpu_reservation(2, ray) == 2


def test_an_impossible_request_warns_with_the_numbers(flaml_log):
    assert gpu.effective_gpu_reservation(2, _fake_ray(True, 1.0)) == 0
    assert [r.getMessage() for r in flaml_log] == [
        "gpu_per_trial was set but the request for 2 GPUs per trial exceeds the 1 GPU available on a single node "
        "of the Ray cluster (lower gpu_per_trial or add GPUs); the trials will be trained on CPU."
    ]


def test_an_impossible_local_request_names_this_machine(monkeypatch, flaml_log):
    monkeypatch.setattr(gpu, "cuda_device_count", lambda: 1)
    assert gpu.effective_gpu_reservation(3, None) == 0
    assert "exceeds the 1 GPU available on this machine" in flaml_log[0].getMessage()


def test_cuda_device_count_applies_the_visibility_mask(monkeypatch):
    _fake_nvidia_smi(monkeypatch)  # two GPUs
    assert gpu.cuda_device_count() == 2
    for visible, expected in (("0", 1), ("0,1", 2), ("1", 1), ("2", 0), ("", 0)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert gpu.cuda_device_count() == expected, visible


def test_cuda_device_count_uses_torch_when_nvidia_smi_is_missing(monkeypatch):
    _fake_nvidia_smi(monkeypatch, output=None)
    _fake_torch(monkeypatch, 3)
    assert gpu.cuda_device_count() == 3


def test_automl_drops_the_gpu_request_for_the_trials_too():
    """If the reservation is dropped, estimators must not keep a GPU request that nothing reserved."""
    import pathlib

    source = (pathlib.Path(gpu.__file__).parent / "automl.py").read_text()
    assert "gpu_per_trial = effective_gpu_reservation(gpu_per_trial, ray)" in source
    assert 'fit_kwargs["gpu_per_trial"] = gpu_per_trial' in source


# ------------------------------------------------------------------ CUDA driver probe


def test_the_real_driver_probe_runs_and_returns_a_count():
    """0 without an NVIDIA driver, the number of visible devices with one; never a crash or None."""
    count = REAL_DRIVER_DEVICE_COUNT(None)
    assert isinstance(count, int) and count >= 0


@pytest.mark.parametrize(
    "stdout, returncode, expected",
    [("2\n", 0, 2), ("0\n", 0, 0), ("noise\n3\n", 0, 3), ("", 0, None), ("x\n", 0, None), ("2\n", 1, None)],
)
def test_driver_probe_output_parsing(monkeypatch, stdout, returncode, expected):
    monkeypatch.setattr(
        gpu.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=stdout, returncode=returncode)
    )
    assert REAL_DRIVER_DEVICE_COUNT(None) == expected


def test_driver_probe_that_cannot_run_is_inconclusive(monkeypatch):
    def broken(*a, **k):
        raise OSError("cannot start a process")

    monkeypatch.setattr(gpu.subprocess, "run", broken)
    assert REAL_DRIVER_DEVICE_COUNT(None) is None


def test_driver_probe_gets_the_visibility_mask_in_its_environment(monkeypatch):
    seen = []

    def run(*args, **kwargs):
        seen.append(kwargs["env"].get("CUDA_VISIBLE_DEVICES", "<unset>"))
        return types.SimpleNamespace(stdout="1\n", returncode=0)

    monkeypatch.setattr(gpu.subprocess, "run", run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")  # the process's own value must not leak into a probe for another
    REAL_DRIVER_DEVICE_COUNT("0,1")
    REAL_DRIVER_DEVICE_COUNT(None)
    REAL_DRIVER_DEVICE_COUNT("0,1")  # cached
    assert seen == ["0,1", "<unset>"]


def test_a_compute_only_container_without_nvidia_smi_or_torch_is_usable(monkeypatch):
    """Review finding: only the compute capability is exposed, so there is no nvidia-smi and maybe no PyTorch."""
    monkeypatch.setattr(gpu, "_driver_device_count", lambda visible: 2)
    _fake_nvidia_smi(monkeypatch, output=None)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert gpu.cuda_available() is True
    assert gpu.cuda_device_count() == 2


def test_a_utility_only_container_with_nvidia_smi_but_no_cuda_driver_is_not_usable(monkeypatch):
    """Review finding: nvidia-smi lists GPUs, yet CUDA cannot be initialised there."""
    monkeypatch.setattr(gpu, "_driver_device_count", lambda visible: 0)
    _fake_nvidia_smi(monkeypatch)  # lists two GPUs
    _fake_torch(monkeypatch, 2)
    assert gpu.cuda_available() is False


def test_the_driver_decides_and_sees_the_current_mask(monkeypatch):
    monkeypatch.setattr(gpu, "_driver_device_count", lambda visible: 0 if visible == "" else 2)
    assert gpu.cuda_device_count() == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu.cuda_device_count() == 0
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert gpu.cuda_device_count() == 2


# ------------------------------------------------------------------ Ray: only drop what is certainly impossible


@pytest.mark.parametrize(
    "request_, cluster_gpus, local, expected",
    [
        (2, 1.0, True, 0),  # a request no GPU node can host is dropped, however the cluster came to be
        (2, 1.0, False, 2),  # a connected cluster may autoscale bigger GPU nodes
        (3, 2.0, False, 3),
        (1, None, True, 0),  # no GPU at all on a cluster this process started: it cannot grow
        (1, None, False, 1),  # no GPU at all on a cluster we only connected to: it may autoscale GPU workers from zero
        (4, 0.0, False, 4),
        (0.5, 1.0, False, 0.5),  # valid requests are never touched
        (1, 1.0, False, 1),
        (2, 2.0, False, 2),
    ],
)
def test_ray_demand_is_only_kept_when_the_cluster_may_still_grow_gpus(request_, cluster_gpus, local, expected):
    assert gpu.effective_gpu_reservation(request_, _fake_ray(True, cluster_gpus, local)) == expected


def test_a_kept_request_warns_and_says_what_to_do(flaml_log):
    assert gpu.effective_gpu_reservation(1, _fake_ray(True, None, local=False)) == 1
    assert [r.getMessage() for r in flaml_log] == [
        "gpu_per_trial=1 cannot be satisfied by a single node of the Ray cluster right now. "
        "The request is kept in case the cluster can provision suitable GPU nodes (for example by autoscaling); "
        "if it cannot, the trials wait forever (set gpu_per_trial=0 to train on CPU)."
    ]


def test_a_request_bigger_than_the_live_nodes_is_kept_on_a_connected_cluster():
    ray = _fake_ray(True, gpus=2.0, local=False)
    ray.nodes = lambda: [_node(1.0), _node(1.0)]
    assert gpu.effective_gpu_reservation(2, ray) == 2
    assert gpu.effective_gpu_reservation(1, ray) == 1


def test_a_driver_without_a_gpu_keeps_the_request_for_a_remote_cluster(monkeypatch, flaml_log):
    """Review finding: a CPU-only driver that has not connected via RAY_ADDRESS yet must not drop the demand."""
    monkeypatch.setenv("RAY_ADDRESS", "ray://head:10001")
    monkeypatch.setattr(gpu, "cuda_device_count", lambda: 0)
    assert gpu.effective_gpu_reservation(1, _fake_ray(False, gpus=8.0)) == 1
    assert not flaml_log  # nothing is known about the remote cluster yet, so there is nothing to warn about
    monkeypatch.delenv("RAY_ADDRESS")
    assert gpu.effective_gpu_reservation(1, _fake_ray(False, gpus=8.0)) == 0  # a local cluster: certainly no GPU


@pytest.mark.parametrize(
    "ray, expected",
    [
        (types.SimpleNamespace(_private=types.SimpleNamespace(worker=types.SimpleNamespace(_global_node=None))), False),
        (types.SimpleNamespace(_private=types.SimpleNamespace(worker=types.SimpleNamespace())), False),
        (
            types.SimpleNamespace(
                _private=types.SimpleNamespace(
                    worker=types.SimpleNamespace(_global_node=types.SimpleNamespace(head=True))
                )
            ),
            True,
        ),
        (
            types.SimpleNamespace(
                _private=types.SimpleNamespace(
                    worker=types.SimpleNamespace(_global_node=types.SimpleNamespace(head=False))
                )
            ),
            False,
        ),
        (
            types.SimpleNamespace(worker=types.SimpleNamespace(_global_node=types.SimpleNamespace(head=True))),
            True,
        ),  # older Ray
        (types.SimpleNamespace(), False),  # cannot tell: assume it may be remote
    ],
)
def test_ray_started_here(ray, expected):
    assert gpu._ray_started_here(ray) is expected


# ------------------------------------------------------------------ explicitly supplied settings are never replaced


@pytest.mark.parametrize("method", ["hist", "auto", "approx"])
def test_old_xgboost_keeps_a_tree_method_the_caller_supplied(monkeypatch, stack, method):
    """Review finding: tracking what was supplied, not guessing from the value ('hist' is also FLAML's default)."""
    h = Harness(monkeypatch, stack, version="1.7.6", tree_method=method)
    assert h.fit(monkeypatch, 1, cuda=True)["tree_method"] == method
    assert h.est.params["tree_method"] == method


def test_old_xgboost_replaces_the_default_tree_method_only(monkeypatch, stack):
    h = Harness(monkeypatch, stack, version="1.7.6")  # nothing supplied: "hist" is FLAML's own default
    assert h.fit(monkeypatch, 1, cuda=True)["tree_method"] == "gpu_hist"
    assert h.est.params["tree_method"] == "hist"


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_a_supplied_device_is_kept(monkeypatch, stack, device):
    h = Harness(monkeypatch, stack, version="2.1.0", device=device)
    assert h.fit(monkeypatch, 1, cuda=True)["device"] == device


# ------------------------------------------------------------------ legacy gpu_id


@pytest.mark.parametrize("gpu_id, device", [(0, "cuda:0"), (1, "cuda:1"), ("2", "cuda:2")])
def test_a_legacy_gpu_id_becomes_the_device_on_xgboost_2(monkeypatch, stack, gpu_id, device):
    """Review finding: XGBoost 2.1 rejects 'Both device and gpu_id are specified'."""
    h = Harness(monkeypatch, stack, version="2.1.0", gpu_id=gpu_id)
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert backend["device"] == device and "gpu_id" not in backend
    assert h.est.params["gpu_id"] == gpu_id and "device" not in h.est.params  # back as the caller supplied it


def test_gpu_id_is_untouched_without_a_gpu_request_or_on_xgboost_1(monkeypatch, stack):
    h = Harness(monkeypatch, stack, version="2.1.0", gpu_id=1)
    assert h.fit(monkeypatch, 0, cuda=True)["gpu_id"] == 1
    assert "device" not in h.backend_params[-1]
    h = Harness(monkeypatch, stack, version="1.7.6", gpu_id=1)
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert backend["gpu_id"] == 1 and backend["tree_method"] == "gpu_hist"


def test_a_supplied_device_wins_over_gpu_id(monkeypatch, stack):
    h = Harness(monkeypatch, stack, version="2.1.0", gpu_id=1, device="cuda:0")
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert backend["device"] == "cuda:0" and backend["gpu_id"] == 1  # the caller's own conflict, not ours


def test_an_unusable_gpu_id_is_left_for_xgboost_to_judge(monkeypatch, stack):
    h = Harness(monkeypatch, stack, version="2.1.0", gpu_id="first")
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert backend["device"] == "cuda" and backend["gpu_id"] == "first"


# ------------------------------------------------------------------ unusable GPUs fall back to the CPU


def test_a_gpu_failure_is_retried_once_on_the_cpu(monkeypatch, stack, flaml_log):
    """Review finding: a build that cannot report CUDA support, or a driver that cannot be used, must not fail."""
    h = Harness(monkeypatch, stack, fail=XGBoostError("XGBoost is not compiled with CUDA support."))
    backend = h.fit(monkeypatch, 1, cuda=True)
    assert "device" not in backend  # the retry ran on the CPU
    assert len(h.backend_params) == 2 and h.backend_params[0]["device"] == "cuda"
    assert "device" not in h.est.params and h.est.__dict__["_gpu_fit_active"] is False
    assert [r.getMessage() for r in flaml_log if "could not train" in r.getMessage()] == [
        "gpu_per_trial was set but XGBoost could not train on the GPU; "
        f"{type(h.est).__name__} will be trained on CPU."
    ]


def test_the_retry_undoes_what_the_failed_attempt_changed(monkeypatch):
    """The native fit pops n_estimators before training; the retry must still get all its boosting rounds."""
    h = Harness(monkeypatch, "native", fail=XGBoostError("CUDA error: no device"))
    h.fit(monkeypatch, 1, cuda=True)
    assert h.rounds == [3, 3]


def test_after_a_gpu_failure_later_fits_do_not_try_the_gpu_again(monkeypatch, stack, flaml_log):
    h = Harness(monkeypatch, stack, fail=XGBoostError("XGBoost is not compiled with CUDA support."))
    h.fit(monkeypatch, 1, cuda=True)
    attempts = len(h.backend_params)
    for _ in range(2):
        assert "device" not in h.fit(monkeypatch, 1, cuda=True)
    assert len(h.backend_params) == attempts + 2  # one CPU attempt each, no failing GPU attempts
    assert len([r for r in flaml_log if "could not train" in r.getMessage()]) == 1


@pytest.mark.parametrize(
    "error",
    [
        ValueError("boom"),
        XGBoostError("Invalid label values"),
        RuntimeError("CUDA out of memory"),
    ],  # not XGBoost's CUDA/GPU
)
def test_unrelated_errors_are_not_swallowed(monkeypatch, stack, error):
    h = Harness(monkeypatch, stack, fail=error)
    with pytest.raises(type(error)):
        h.fit(monkeypatch, 1, cuda=True)
    assert len(h.backend_params) == 1  # no retry
    assert "device" not in h.est.params and h.est.__dict__["_gpu_fit_active"] is False


def test_a_cpu_failure_after_the_retry_is_reported(monkeypatch):
    """If the CPU attempt fails too, that error is the one the caller sees."""
    h = Harness(monkeypatch, "sklearn", fail=XGBoostError("XGBoost is not compiled with CUDA support."))

    attempts = []

    class Broken(h.backend):
        def fit(self, X, y, **kwargs):
            attempts.append(None)
            if len(attempts) == 1:
                raise XGBoostError("XGBoost is not compiled with CUDA support.")
            raise ValueError("the data are bad")

    h.est.estimator_class = Broken
    with pytest.raises(ValueError, match="the data are bad"):
        h.fit(monkeypatch, 1, cuda=True)
    assert len(attempts) == 2


@pytest.mark.skipif(
    gpu.version_tuple(xgboost.__version__) < (3, 0), reason="relies on xgboost 3 rejecting the old gpu_hist method"
)
def test_a_real_xgboost_error_is_recovered_from(monkeypatch, data):
    """Not a stand-in: with the xgboost 1.x parameters, the real library raises its real XGBoostError."""
    monkeypatch.setattr("flaml.automl.model.xgboost_version", "1.7.6")
    _cuda(monkeypatch, True)
    X, y = data
    est = XGBoostSklearnEstimator(task="binary", n_estimators=3)
    est.fit(X, y, gpu_per_trial=1)
    assert est._model is not None and est._model.get_params()["tree_method"] != "gpu_hist"
    assert gpu.gpu_marked_unusable("xgboost")


# ------------------------------------------------------------------ ensemble members keep the GPU request


def test_a_clone_keeps_the_gpu_request(monkeypatch):
    """Review finding: sklearn's stacking clones its members and fits them without fit kwargs."""
    from sklearn.base import clone

    h = Harness(monkeypatch, "sklearn", version="2.1.0")
    member = h.est._with_gpu_request(1)
    assert member.get_params()["gpu_per_trial"] == 1
    assert (
        "gpu_per_trial" not in h.est.get_params() and h.est._gpu_per_trial_default is None
    )  # the original is untouched
    twin = clone(member)
    assert twin._gpu_per_trial_default == 1 and "gpu_per_trial" not in twin.params
    twin.estimator_class = h.backend
    _cuda(monkeypatch, True)
    twin.fit(h.X, h.y)  # no fit kwargs, like the stacker
    assert h.backend_params[-1]["device"] == "cuda"
    assert "device" not in twin.params  # per-fit cleanup is kept


def test_a_clone_without_a_request_behaves_as_before(monkeypatch):
    from sklearn.base import clone

    h = Harness(monkeypatch, "sklearn", version="2.1.0")
    twin = clone(h.est)
    twin.estimator_class = h.backend
    _cuda(monkeypatch, True)
    twin.fit(h.X, h.y)
    assert "device" not in h.backend_params[-1]


def test_a_fit_without_gpu_per_trial_uses_the_remembered_request_but_an_explicit_one_wins(monkeypatch):
    h = Harness(monkeypatch, "sklearn", version="2.1.0")
    member = h.est._with_gpu_request(1)
    _cuda(monkeypatch, True)
    member.fit(h.X, h.y, gpu_per_trial=0)
    assert "device" not in h.backend_params[-1]


def test_the_ensemble_members_are_cloned_with_the_gpu_request(monkeypatch, data):
    """End to end: AutoML(ensemble=True) fits its stacker's members with the request the search had."""
    from flaml import AutoML

    _cuda(monkeypatch, True)
    X, y = data
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=8,
        estimator_list=["lgbm", "xgboost"],
        ensemble=True,
        gpu_per_trial=1,
        n_jobs=1,
        verbose=0,
    )
    members = [m for m in getattr(automl.model, "estimators_", []) if hasattr(m, "_gpu_per_trial_default")]
    assert members and all(m._gpu_per_trial_default == 1 for m in members)


def test_automl_carries_the_request_into_the_ensemble():
    import pathlib

    source = (pathlib.Path(gpu.__file__).parent / "automl.py").read_text()
    assert "with_gpu_request(" in source


def test_custom_learner_registered_with_add_learner_accepts_gpu_per_trial(monkeypatch, data):
    """A plain sklearn-backed custom learner used to crash with a TypeError when gpu_per_trial was set."""
    from sklearn.ensemble import ExtraTreesClassifier

    from flaml import AutoML, tune
    from flaml.automl.model import SKLearnEstimator

    class MyExtraTrees(SKLearnEstimator):
        def __init__(self, task="binary", **config):
            super().__init__(task, **config)
            self.estimator_class = ExtraTreesClassifier

        @classmethod
        def search_space(cls, data_size, task):
            return {"n_estimators": {"domain": tune.lograndint(4, 32), "init_value": 4, "low_cost_init_value": 4}}

    _cuda(monkeypatch, False)
    X, y = data
    automl = AutoML()
    automl.add_learner(learner_name="my_extra_trees", learner_class=MyExtraTrees)
    automl.fit(
        X,
        y,
        task="classification",
        time_budget=3,
        estimator_list=["my_extra_trees"],
        gpu_per_trial=1,
        n_jobs=1,
        verbose=0,
    )
    assert automl.best_estimator == "my_extra_trees"


@pytest.mark.parametrize("cls", [XGBoostEstimator, XGBoostSklearnEstimator])
def test_clone_keeps_defaults_replaceable(monkeypatch, cls):
    monkeypatch.setattr(flaml_model, "xgboost_version", "1.7.6")
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    cloned = clone(cls(task="binary", n_estimators=4)._with_gpu_request(1))
    cloned = clone(cloned)
    kwargs = {"gpu_per_trial": cloned._gpu_per_trial_default}
    cloned._apply_gpu_params(kwargs)
    assert cloned.params["tree_method"] == "gpu_hist"


@pytest.mark.parametrize("cls", [XGBoostEstimator, XGBoostSklearnEstimator])
def test_xgboost_subclass_gpu_params_override(monkeypatch, cls):
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)

    class SecondGpu(cls):
        @classmethod
        def gpu_params(cls, gpu_per_trial):
            return {"device": "cuda:1"}

    estimator = SecondGpu(task="binary", n_estimators=4)
    estimator._apply_gpu_params({"gpu_per_trial": 1})
    assert estimator.params["device"] == "cuda:1"


@pytest.mark.parametrize(
    "message, cached",
    [("CUDA error: out of memory", False), ("XGBoost is not compiled with CUDA support.", True)],
)
def test_only_permanent_gpu_failures_are_cached(message, cached):
    estimator = XGBoostSklearnEstimator(task="binary", n_estimators=4)
    assert estimator._recover_from_gpu_failure(XGBoostError(message))
    assert gpu.gpu_marked_unusable("xgboost") is cached


def test_ensemble_members_keep_their_own_gpu_request(data):
    """The stacking path reads each learner's own request."""
    X, y = data
    automl = AutoML()
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["xgboost", "lgbm"],
        max_iter=6,
        ensemble=True,
        fit_kwargs_by_estimator={"xgboost": {"gpu_per_trial": 1}},
        verbose=0,
    )
    members = dict(automl.model.estimators)
    assert members["xgboost"]._gpu_per_trial_default == 1
    assert members["lgbm"]._gpu_per_trial_default is None


@pytest.mark.parametrize(
    "cluster_gpus, local, expected",
    [(2, True, 2), (1.0, False, 1), (0, True, 0), (0, False, 1)],
)
def test_all_gpus_sentinel_is_never_passed_to_ray(monkeypatch, cluster_gpus, local, expected):
    monkeypatch.setattr(gpu, "_gpu_capacity", lambda ray: (cluster_gpus, local, "the Ray cluster"))
    assert gpu.effective_gpu_reservation(-1, object()) == expected


def test_all_gpus_sentinel_with_unknown_capacity_reserves_one(monkeypatch):
    monkeypatch.setattr(gpu, "_gpu_capacity", lambda ray: (None, False, "the Ray cluster"))
    assert gpu.effective_gpu_reservation(-1, object()) == 1


@pytest.mark.parametrize("version, device", [("2.1.0", "cpu"), ("1.7.6", None)])
def test_gpu_id_minus_one_means_cpu(monkeypatch, version, device):
    monkeypatch.setattr(flaml_model, "xgboost_version", version)
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    estimator = XGBoostSklearnEstimator(task="binary", n_estimators=4, gpu_id=-1)
    estimator._apply_gpu_params({"gpu_per_trial": 1})
    assert estimator.params.get("device") == device
    assert estimator.params.get("tree_method") != "gpu_hist"


def test_clone_before_the_gpu_request_keeps_defaults_replaceable(monkeypatch):
    monkeypatch.setattr(flaml_model, "xgboost_version", "1.7.6")
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    estimator = clone(XGBoostSklearnEstimator(task="binary", n_estimators=4))._with_gpu_request(1)
    estimator._apply_gpu_params({"gpu_per_trial": 1})
    assert estimator.params["tree_method"] == "gpu_hist"


def test_passthrough_learner_receives_the_remembered_request():
    seen = []

    class Passthrough(flaml_model.BaseEstimator):
        __module__ = "flaml.test_only"  # wrapped like the built-in learners

        GPU_PER_TRIAL_PASSTHROUGH = True

        def fit(self, X_train, y_train, budget=None, **kwargs):
            seen.append(kwargs.get("gpu_per_trial"))
            return 0.0

    Passthrough(task="binary")._with_gpu_request(1).fit(None, None)
    assert seen == [1]


def test_cpu_retry_gets_the_remaining_budget(monkeypatch):
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    budgets = []

    class Flaky(flaml_model.BaseEstimator):
        __module__ = "flaml.test_only"  # wrapped like the built-in learners

        @classmethod
        def gpu_params(cls, gpu_per_trial):
            return {"use_gpu": True}

        def _recover_from_gpu_failure(self, exc):
            return True

        def fit(self, X_train, y_train, budget=None, **kwargs):
            budgets.append(budget)
            if len(budgets) == 1:
                time.sleep(0.2)
                raise RuntimeError("gpu")
            return 1.0

    train_time = Flaky(task="binary").fit(None, None, budget=10, gpu_per_trial=1)
    assert budgets[1] <= 9.8
    assert train_time >= 1.2


def test_ray_address_local_is_judged_by_this_machine(monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "local")
    monkeypatch.setattr(gpu, "cuda_device_count", lambda: 0)
    ray = SimpleNamespace(is_initialized=lambda: False)
    assert gpu.effective_gpu_reservation(1, ray) == 0


@pytest.mark.parametrize("global_gpu, own", [(1, 0), (0, 1)])
def test_a_learners_own_gpu_request_wins(monkeypatch, data, global_gpu, own):
    X, y = data
    requests = []
    original = flaml_model.BaseEstimator._apply_gpu_params

    def spy(self, kwargs):
        requests.append(kwargs.get("gpu_per_trial"))
        return original(self, kwargs)

    monkeypatch.setattr(flaml_model.BaseEstimator, "_apply_gpu_params", spy)
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: False)
    automl = AutoML()
    settings = {"xgboost": {"gpu_per_trial": own}}
    automl.fit(
        X,
        y,
        task="classification",
        estimator_list=["xgboost"],
        max_iter=2,
        verbose=0,
        gpu_per_trial=global_gpu,
        fit_kwargs_by_estimator=settings,
    )
    assert requests and set(requests) == {own}
    assert settings == {"xgboost": {"gpu_per_trial": own}}


@pytest.mark.parametrize("version", ["1.7.6", "2.1.4"])
def test_cpu_retry_ignores_the_callers_gpu_id(monkeypatch, version):
    monkeypatch.setattr(flaml_model, "xgboost_version", version)
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    seen = []

    class Flaky(XGBoostSklearnEstimator):
        __module__ = "flaml.test_only"

        def fit(self, X_train, y_train, budget=None, **kwargs):
            seen.append(dict(self.params))
            if len(seen) == 1:
                raise XGBoostError("CUDA error: out of memory")
            return 0.0

    estimator = Flaky(task="binary", n_estimators=4, gpu_id=0)
    estimator.fit(None, None, gpu_per_trial=1)
    assert "gpu_id" not in seen[1] and seen[1].get("device") in (None, "cpu")
    assert seen[1]["tree_method"] != "gpu_hist"
    assert estimator.params["gpu_id"] == 0  # the caller's setting is back afterwards


def test_custom_learner_gets_the_remembered_request():
    seen = []

    class Custom(flaml_model.BaseEstimator):
        def fit(self, X_train, y_train, **kwargs):
            seen.append(kwargs.get("gpu_per_trial"))
            return 0.0

    clone(Custom(task="binary")._with_gpu_request(1)).fit(None, None)
    Custom(task="binary").fit(None, None)
    assert seen == [1, None]


@pytest.mark.parametrize("learner", ["xgboost", "xgb_limitdepth"])
def test_forecasting_passes_the_request_on(monkeypatch, learner):
    requests = []
    original = flaml_model.BaseEstimator._apply_gpu_params

    def spy(self, kwargs):
        requests.append((type(self).__name__, kwargs.get("gpu_per_trial")))
        return original(self, kwargs)

    monkeypatch.setattr(flaml_model.BaseEstimator, "_apply_gpu_params", spy)
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: False)
    frame = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=80), "y": np.arange(80.0)})
    AutoML().fit(
        dataframe=frame,
        label="y",
        period=3,
        task="ts_forecast",
        estimator_list=[learner],
        max_iter=2,
        gpu_per_trial=1,
        verbose=0,
    )
    assert any(name.startswith("XGBoost") and gpu_request == 1 for name, gpu_request in requests)


def test_cpu_retry_keeps_what_the_successful_fit_recorded(monkeypatch):
    monkeypatch.setattr(flaml_model, "xgboost_version", "2.1.4")
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    attempts = []

    class EarlyStopped(XGBoostSklearnEstimator):
        __module__ = "flaml.test_only"

        def fit(self, X_train, y_train, budget=None, **kwargs):
            attempts.append(None)
            if len(attempts) == 1:
                raise XGBoostError("CUDA error: out of memory")
            self.params["n_estimators"] = 3  # like XGBoostEstimator.fit after stopping early
            return 0.0

    estimator = EarlyStopped(task="binary", n_estimators=50, gpu_id=0)
    estimator.fit(None, None, gpu_per_trial=1)
    assert estimator.params["n_estimators"] == 3
    assert estimator.params["gpu_id"] == 0 and "device" not in estimator.params


def test_cpu_retry_does_not_compare_array_parameters(monkeypatch):
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: True)
    weights = np.arange(3)
    attempts = []

    class ArrayParams(flaml_model.BaseEstimator):
        __module__ = "flaml.test_only"

        @classmethod
        def gpu_params(cls, gpu_per_trial):
            return {"use_gpu": True}

        def _recover_from_gpu_failure(self, exc):
            return True

        def fit(self, X_train, y_train, budget=None, **kwargs):
            attempts.append(None)
            if len(attempts) == 1:
                raise RuntimeError("gpu")
            return 0.0

    estimator = ArrayParams(task="binary", weights=weights)
    estimator.fit(None, None, gpu_per_trial=1)
    assert len(attempts) == 2 and estimator.params["weights"] is weights


def test_repeated_retraining_does_not_remember_the_first_request(monkeypatch, data, tmp_path):
    X, y = data
    log_file = str(tmp_path / "retrain.log")
    AutoML().fit(X, y, task="classification", estimator_list=["xgboost"], max_iter=2, verbose=0, log_file_name=log_file)
    requests = []
    original = flaml_model.BaseEstimator._apply_gpu_params

    def spy(self, kwargs):
        requests.append(kwargs.get("gpu_per_trial"))
        return original(self, kwargs)

    monkeypatch.setattr(flaml_model.BaseEstimator, "_apply_gpu_params", spy)
    monkeypatch.setattr(flaml_model, "cuda_available", lambda: False)
    settings = {"xgboost": {}}
    automl = AutoML()
    for request in (1, 0):
        requests.clear()
        automl.retrain_from_log(
            log_file,
            X_train=X,
            y_train=y,
            task="classification",
            gpu_per_trial=request,
            fit_kwargs_by_estimator=settings,
            verbose=0,
        )
        assert requests and set(requests) == {request}
    assert settings == {"xgboost": {}}


def test_custom_learner_with_partialmethod_fit_can_be_defined():
    def train(self, X_train, y_train, offset, **kwargs):
        return offset

    class Partial(flaml_model.BaseEstimator):
        fit = functools.partialmethod(train, offset=2.0)

    assert Partial(task="binary").fit(None, None) == 2.0
