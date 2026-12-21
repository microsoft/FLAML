"""Small helpers for GPU-aware training in AutoML estimators."""

import functools
import logging
import os
import re
import shutil
import subprocess

# The logger whose level ``AutoML.fit(verbose=...)`` controls, so these messages respect ``verbose``.
from flaml.automl.logger import logger

_warned = set()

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


def cuda_device_count() -> int:
    """Number of CUDA GPUs this process may use.

    ``CUDA_VISIBLE_DEVICES`` is evaluated on every call (Ray and FLAML set it per worker/trial).
    ``nvidia-smi`` is tried first because it is cheap and sees GPUs that libraries such as XGBoost can use
    even when a CPU-only PyTorch is installed; PyTorch is only the fallback.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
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


def warn_gpu_unavailable(estimator_name: str, reason: str = "no usable CUDA GPU was found") -> None:
    """Log (once per estimator class and reason) that a GPU was requested but cannot be used.

    Nothing is logged, and the warning is not consumed, while ``verbose`` suppresses warnings.
    """
    key = (estimator_name, reason)
    if key in _warned or not logger.isEnabledFor(logging.WARNING):
        return
    _warned.add(key)
    logger.warning("gpu_per_trial was set but %s; %s will be trained on CPU.", reason, estimator_name)


def trainer_gpu_kwargs(gpu_per_trial, trainer_params, cuda: bool) -> dict:
    """PyTorch Lightning ``Trainer`` arguments that train on ``gpu_per_trial`` GPUs.

    Lightning < 2.0 takes ``gpus``; newer versions take ``accelerator`` and ``devices`` (``-1`` means all).
    A falsy request, or a machine without CUDA, leaves the trainer on the CPU.

    Args:
        gpu_per_trial: The number of GPUs requested, as passed to ``fit``.
        trainer_params: The parameter names of ``Trainer.__init__``.
        cuda: Whether CUDA is available.
    """
    if not cuda or not gpu_per_trial:
        return {}
    if "gpus" in trainer_params:
        return {"gpus": gpu_per_trial}
    if "devices" in trainer_params:
        return {"accelerator": "gpu", "devices": "auto" if gpu_per_trial == -1 else gpu_per_trial}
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


def effective_gpu_reservation(gpu_per_trial, ray=None):
    """The ``gpu_per_trial`` that can really be reserved, so that a CPU fallback can actually run.

    A trial needs all of its GPUs on one node. If the request is larger than what any single node offers
    (including the case where there is no GPU at all), Ray would wait for it forever and the estimators'
    CPU fallback would never start. Such a request is therefore dropped, with a warning that says why, and
    the trials run on CPUs. Valid requests, including fractional ones such as 0.5, are returned unchanged.

    Capacity is what the cluster has right now: GPU nodes that an autoscaler could add later are not counted.

    Args:
        gpu_per_trial: The requested number of GPUs per trial.
        ray: The ``ray`` module when Ray runs the trials. If Ray is already initialized its per-node GPU
            counts decide (workers may have GPUs that this machine lacks); otherwise this machine does,
            because Ray will start a local cluster.
    """
    if not gpu_per_trial:
        return gpu_per_trial
    if ray is not None and ray.is_initialized():
        capacity, where = _ray_gpus_per_node(ray), "a single node of the Ray cluster"
    else:
        capacity, where = cuda_device_count(), "this machine"
    if capacity > 0 and gpu_per_trial <= capacity:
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
