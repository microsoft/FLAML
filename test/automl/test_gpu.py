"""Tests for ``gpu_per_trial`` handling. None of these tests require a GPU or CUDA."""

import logging
import os
import sys
import types

import numpy as np
import pytest
from scipy.sparse import csr_matrix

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


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # whatever the host's xgboost was built with: tests that care about the build check set it themselves
    monkeypatch.setattr("flaml.automl.model._xgboost_built_with_cuda", lambda: True)
    gpu._warned.clear()
    gpu._nvidia_smi_devices.cache_clear()
    gpu._torch_device_count.cache_clear()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    yield
    gpu._warned.clear()
    gpu._nvidia_smi_devices.cache_clear()
    gpu._torch_device_count.cache_clear()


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

    def __init__(self, monkeypatch, stack, version="2.1.0", sparse=False):
        self.stack, self.sparse, self.backend_params = stack, sparse, []
        monkeypatch.setattr("flaml.automl.model.xgboost_version", version)
        rng = np.random.RandomState(0)
        self.X = rng.rand(100, 4)
        if sparse:
            self.X = csr_matrix(self.X)
        self.y = (rng.rand(100) > 0.5).astype(int)
        if stack == "sklearn":
            self.est = XGBoostSklearnEstimator(task="binary", n_estimators=3)
            self.est._xgb_version = version
            backend_params = self.backend_params

            class Backend:
                def __init__(self, **params):
                    backend_params.append(dict(params))

                def fit(self, X, y, **kwargs):
                    return self

                def set_params(self, **kwargs):
                    return self

                def get_booster(self):
                    return types.SimpleNamespace(best_iteration=0)

            self.est.estimator_class = Backend
        else:
            self.est = XGBoostEstimator(task="regression", n_estimators=3)
            self.y = self.y.astype(float)
            monkeypatch.setattr(xgboost, "__version__", version)

            def train(params, dtrain, num_boost_round, **kwargs):
                self.backend_params.append(dict(params))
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


@pytest.mark.parametrize("explicit, backend, after", [("exact", "exact", "exact"), ("hist", "gpu_hist", "hist")])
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
        (0, {"devices"}, True, {}),
        (None, {"devices"}, True, {}),
        (1, {"max_epochs"}, True, {}),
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


def _fake_ray(initialized, gpus=None):
    resources = {"CPU": 8.0} if gpus is None else {"CPU": 8.0, "GPU": gpus}
    return types.SimpleNamespace(is_initialized=lambda: initialized, cluster_resources=lambda: resources)


@pytest.mark.parametrize("cluster_gpus, expected", [(None, 0), (0.0, 0), (1.0, 1), (4.0, 1)])
def test_ray_gpu_reservation_follows_the_cluster(cluster_gpus, expected):
    """Review finding: reserving a GPU that no node has makes Ray wait forever and blocks the CPU fallback."""
    assert gpu.effective_gpu_reservation(1, _fake_ray(True, cluster_gpus)) == expected


@pytest.mark.parametrize("cuda, expected", [(True, 0.5), (False, 0)])
def test_reservation_without_a_running_ray_uses_this_machine(monkeypatch, cuda, expected):
    monkeypatch.setattr(gpu, "cuda_available", lambda: cuda)
    assert gpu.effective_gpu_reservation(0.5, _fake_ray(False, gpus=8.0)) == expected
    assert gpu.effective_gpu_reservation(0.5, None) == expected


@pytest.mark.parametrize("request_", [0, None])
def test_a_falsy_gpu_request_is_returned_unchanged(request_):
    assert gpu.effective_gpu_reservation(request_, _fake_ray(True, None)) == request_


def test_a_dropped_reservation_warns_once(flaml_log):
    for _ in range(3):
        assert gpu.effective_gpu_reservation(1, _fake_ray(True, None)) == 0
    assert [r.getMessage() for r in flaml_log] == [
        "gpu_per_trial was set but no GPU is available to reserve; the trials will be trained on CPU."
    ]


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
