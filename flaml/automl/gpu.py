"""Small helpers for GPU-aware training in AutoML estimators."""

import functools
import logging
import math
import os
import re
import shutil
import subprocess
import sys

# The logger whose level ``AutoML.fit(verbose=...)`` controls, so these messages respect ``verbose``.
from flaml.automl.logger import logger

_warned = set()
_unusable = set()

# ``nvidia-smi -L`` prints e.g. ``GPU 0: NVIDIA A100 (UUID: GPU-8f2a...)``. A line only counts as a device
# if it carries a UUID, so error text such as ``GPU 0: GPU is lost`` is never mistaken for a usable GPU.
_GPU_LINE = re.compile(r"^GPU \d+:.*\(UUID: GPU-[0-9a-fA-F-]+\)", re.MULTILINE)
# The whole token is captured: legacy MIG ids look like ``MIG-GPU-<uuid>/<gi>/<ci>``, which contains
# non-hex characters and a slash.
_UUID = re.compile(r"UUID: ((?:GPU|MIG)-[^)\s]+)")


def version_tuple(version: str, n: int = 2) -> tuple:
    """Parse the leading numeric components of a version string into a tuple of ints.

    Unlike comparing version strings lexicographically (``"1.10" < "1.6"`` is True),
    tuples compare correctly: ``version_tuple("1.10.0") > version_tuple("1.6.0")``.
    Pre-release suffixes such as ``"2.0.0rc1"`` are tolerated.
    """
    parts = [int(x) for x in re.findall(r"\d+", str(version))[:n]]
    return tuple(parts + [0] * (n - len(parts)))


@functools.lru_cache(maxsize=1)
def _nvidia_smi_devices():
    """Physical CUDA devices according to ``nvidia-smi -L``, as ``(count, uuids)``.

    Returns ``None`` when ``nvidia-smi`` is missing, times out, exits with an error or lists no devices, so
    the caller falls back to another source instead of trusting its output. ``nvidia-smi`` ignores
    ``CUDA_VISIBLE_DEVICES``, so the result is a hardware fact and is cached. Use
    ``_nvidia_smi_devices.cache_clear()`` after changing the hardware setup.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        result = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10, check=False)
    except Exception:
        return None
    if result.returncode != 0:
        return None
    count = len(_GPU_LINE.findall(result.stdout))
    if count == 0:
        return None
    return count, tuple(_UUID.findall(result.stdout))


@functools.lru_cache(maxsize=16)
def _torch_device_count(visible) -> int:
    """Device count according to PyTorch, which applies ``CUDA_VISIBLE_DEVICES`` itself.

    The count depends on that variable, so ``visible`` (its value) is part of the cache key: a changed
    value is probed again instead of reusing a count that was filtered by an earlier value.
    """
    del visible  # only part of the cache key
    try:
        import torch

        if getattr(getattr(torch, "version", None), "hip", None):
            return 0
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def _visible_count(total: int, uuids: tuple, visible: str) -> int:
    """Number of devices left usable by ``CUDA_VISIBLE_DEVICES=visible``.

    Like CUDA, this stops at the first entry that is not valid: an index must be below ``total`` and an
    abbreviated UUID must identify exactly one device (an ambiguous prefix such as ``GPU-`` is invalid).
    """
    visible = visible.strip()
    seen = set()
    uuid_prefix = next((p for p in ("GPU-", "MIG-") if visible.startswith(p)), None)
    for token in (t.strip() for t in visible.split(",")):
        if uuid_prefix is None:
            if not token.isdigit():
                break
            device = int(token)
            valid = device < total
        else:
            if not token.startswith(uuid_prefix):
                break
            matches = [u for u in uuids if u.startswith(token)]
            valid = len(matches) == 1
            device = matches[0] if valid else None
        if not valid:
            break
        if device in seen:
            return 0
        seen.add(device)
    return len(seen)


# Run in a separate process: initialising the CUDA driver here would pin CUDA_VISIBLE_DEVICES for the rest of
# this process, and a CUDA context created before a fork breaks the forked workers (e.g. Ray's).
_DRIVER_PROBE = """
import ctypes, sys
for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll", "libcuda.dylib"):
    try:
        lib = ctypes.CDLL(name)
        break
    except OSError:
        continue
else:
    print(0)
    sys.exit(0)
count = ctypes.c_int(0)
if lib.cuInit(0) != 0 or lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
    print(0)
else:
    print(count.value)
"""


@functools.lru_cache(maxsize=16)
def _driver_device_count(visible):
    """Number of devices the CUDA *driver* can initialise under ``CUDA_VISIBLE_DEVICES=visible``.

    This asks the component that XGBoost, PyTorch and friends really rely on (``libcuda``), so it is right in
    containers that expose only the compute capability (no ``nvidia-smi``, maybe no PyTorch) as well as in ones
    that expose only the utility capability (``nvidia-smi`` works but CUDA cannot be initialised). The driver
    applies ``CUDA_VISIBLE_DEVICES`` (indices, UUIDs, MIG ids) itself.

    Returns ``None`` if the probe could not run; callers then fall back to heuristics. ``visible`` is part of
    the cache key, so a changed mask is probed again.
    """
    if not sys.executable:
        return None
    env = dict(os.environ)
    if visible is None:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = visible
    try:
        result = subprocess.run(
            [sys.executable, "-c", _DRIVER_PROBE], capture_output=True, text=True, timeout=30, check=False, env=env
        )
        if result.returncode != 0:
            return None
        return int(result.stdout.strip().splitlines()[-1])
    except Exception:
        return None


def cuda_device_count() -> int:
    """Number of CUDA GPUs this process may use.

    ``CUDA_VISIBLE_DEVICES`` is evaluated on every call (Ray and FLAML set it per worker/trial). The CUDA driver
    is asked first (see :func:`_driver_device_count`); ``nvidia-smi`` and PyTorch are only heuristics for when
    that probe cannot run.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    driver = _driver_device_count(visible)
    if driver is not None:
        return driver
    devices = _nvidia_smi_devices()
    if devices is not None:
        total, uuids = devices
        return total if visible is None else _visible_count(total, uuids, visible)
    if visible is not None and visible.strip() in ("", "-1"):
        return 0  # nothing is visible: no need to import torch
    return _torch_device_count(visible)


def cuda_available() -> bool:
    """Whether at least one CUDA GPU is usable by this process (see :func:`cuda_device_count`)."""
    return cuda_device_count() > 0


def _warn_once(key, message, *args) -> None:
    """Log ``message`` once per ``key``. Nothing is logged, and ``key`` is not consumed, while ``verbose``
    suppresses warnings."""
    if key in _warned or not logger.isEnabledFor(logging.WARNING):
        return
    _warned.add(key)
    logger.warning(message, *args)


def warn_gpu_unavailable(estimator_name: str, reason: str = "no usable CUDA GPU was found") -> None:
    """Log (once per estimator class and reason) that a GPU was requested but cannot be used."""
    _warn_once(
        (estimator_name, reason), "gpu_per_trial was set but %s; %s will be trained on CPU.", reason, estimator_name
    )


def mark_gpu_unusable(library: str) -> None:
    """Remember that ``library`` failed to train on the GPU, so later fits in this process skip the attempt."""
    _unusable.add(library)


def gpu_marked_unusable(library: str) -> bool:
    return library in _unusable


def trainer_gpu_kwargs(gpu_per_trial, trainer_params, cuda: bool) -> dict:
    """PyTorch Lightning ``Trainer`` arguments that train on ``gpu_per_trial`` GPUs.

    Lightning < 2.0 takes ``gpus``; newer versions take ``accelerator`` and ``devices``. Both want whole device
    counts, so a fractional request (``gpu_per_trial`` is documented as a float, and Ray accepts ``0.5``) is
    rounded up to one device; ``-1`` keeps meaning "all devices". An explicit ``0`` selects the CPU explicitly,
    because Lightning >= 2 would otherwise pick CUDA by itself (``accelerator="auto"``). ``None`` means "not
    requested" and leaves Lightning's own default alone.

    Args:
        gpu_per_trial: The number of GPUs requested, as passed to ``fit``.
        trainer_params: The parameter names of ``Trainer.__init__``.
        cuda: Whether CUDA is available.
    """
    if gpu_per_trial is None:
        return {}
    if not gpu_per_trial:
        if "gpus" in trainer_params:
            return {"gpus": 0}
        return {"accelerator": "cpu", "devices": 1} if "devices" in trainer_params else {}
    if not cuda:
        return {}
    count = -1 if gpu_per_trial == -1 else max(1, math.ceil(gpu_per_trial))
    if "gpus" in trainer_params:
        return {"gpus": count}
    if "devices" in trainer_params:
        return {"accelerator": "gpu", "devices": "auto" if count == -1 else count}
    return {}


def _gpus(n) -> str:
    return f"{n:g} GPU" + ("" if n == 1 else "s")


def _ray_gpus_per_node(ray) -> float:
    """The most GPUs any single live node of the running Ray cluster has (a trial cannot span nodes)."""
    total = ray.cluster_resources().get("GPU", 0)
    try:
        per_node = max((n.get("Resources", {}).get("GPU", 0) for n in ray.nodes() if n.get("Alive", True)), default=0)
    except Exception:  # no per-node information available: the cluster total is the best bound we have
        return total
    return per_node if per_node > 0 else total


def _ray_started_here(ray) -> bool:
    """Whether this process started the running Ray cluster, i.e. it is a local one that cannot grow.

    The alternative is that we connected to an existing cluster, which may be remote or autoscaling and then
    can provision GPUs later. Only Ray's internals say which; if they cannot be read this is ``False`` ("not
    sure"), which keeps the GPU request.
    """
    for path in (("_private", "worker"), ("worker",)):
        module = ray
        for part in path:
            module = getattr(module, part, None)
            if module is None:
                break
        node = getattr(module, "_global_node", None) if module is not None else None
        if node is not None:
            return bool(getattr(node, "head", False))
    return False


def _gpu_capacity(ray):
    """``(gpus a single trial can get, whether that is certain, where)``; the first is ``None`` if unknown."""
    if ray is not None and ray.is_initialized():
        return _ray_gpus_per_node(ray), _ray_started_here(ray), "a single node of the Ray cluster"
    if ray is not None and os.environ.get("RAY_ADDRESS") not in (None, "", "local"):  # "local": a new cluster
        return None, False, "the Ray cluster"  # we will connect to a remote cluster whose GPUs we cannot see yet
    return cuda_device_count(), True, "this machine"  # Ray will start a local cluster here


def effective_gpu_reservation(gpu_per_trial, ray=None):
    """The ``gpu_per_trial`` to reserve for trials, so that a CPU fallback can actually run.

    A trial needs all of its GPUs on one node. On this machine or on a local Ray cluster that this process
    started, a request larger than that can never be satisfied: Ray would wait forever and the estimators' CPU
    fallback would never start. The request is then dropped, with a warning, and the trials run on CPUs.
    Valid requests, including fractional ones such as 0.5, are returned unchanged.

    On a cluster that this process only connected to, the live nodes are not necessarily its limit: an
    autoscaler may add GPU nodes, or bigger ones. The request is then kept, with a warning that says what to do
    if the cluster cannot provide it.

    Args:
        gpu_per_trial: The requested number of GPUs per trial.
        ray: The ``ray`` module when Ray runs the trials. Ray that is already initialized is judged by its live
            nodes; otherwise this machine decides, because Ray will start a local cluster, unless ``RAY_ADDRESS``
            points at a cluster we cannot see yet (the request is kept). A local cluster started separately with
            ``ray start`` and found automatically is not detected.
    """
    if not gpu_per_trial:
        return gpu_per_trial
    capacity, certain, where = _gpu_capacity(ray)
    if gpu_per_trial == -1:
        if capacity is not None and capacity > 0:
            return int(capacity) if capacity == int(capacity) else capacity
        if capacity is None or not certain:
            _warn_once(
                ("all", where),
                "gpu_per_trial=-1 (all GPUs) cannot be counted on %s yet; reserving 1 GPU per trial.",
                where,
            )
        gpu_per_trial = 1
    if capacity is None:
        return gpu_per_trial
    if capacity > 0 and gpu_per_trial <= capacity:
        return gpu_per_trial
    if not certain:
        _warn_once(
            ("kept", gpu_per_trial),
            "gpu_per_trial=%s cannot be satisfied by %s right now. The request is kept in case the "
            "cluster can provision suitable GPU nodes (for example by autoscaling); if it cannot, the trials wait "
            "forever (set gpu_per_trial=0 to train on CPU).",
            f"{gpu_per_trial:g}",
            where,
        )
        return gpu_per_trial
    if capacity <= 0:
        reason = "no GPU is available to reserve"
    else:
        reason = (
            f"the request for {_gpus(gpu_per_trial)} per trial exceeds the {_gpus(capacity)} available on {where} "
            "(lower gpu_per_trial or add GPUs)"
        )
    warn_gpu_unavailable("the trials", reason)
    return 0


def with_gpu_request(estimator, gpu_per_trial):
    """``estimator`` remembering a GPU request that its clones keep, so that members of sklearn's stacking
    ensemble (cloned and fitted without fit kwargs) train on the GPU like the search did. Anything that is not
    a FLAML estimator is returned unchanged."""
    with_request = getattr(estimator, "_with_gpu_request", None)
    return with_request(gpu_per_trial) if with_request is not None else estimator
