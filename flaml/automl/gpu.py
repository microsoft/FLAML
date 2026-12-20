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


def cuda_available() -> bool:
    """Whether at least one CUDA GPU is usable by this process.

    ``CUDA_VISIBLE_DEVICES`` is evaluated on every call (Ray and FLAML set it per worker/trial).
    ``nvidia-smi`` is tried first because it is cheap and sees GPUs that libraries such as XGBoost can use
    even when a CPU-only PyTorch is installed; PyTorch is only the fallback.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = _nvidia_smi_devices()
    if devices is not None:
        total, uuids = devices
        return True if visible is None else _visible_count(total, uuids, visible) > 0
    if visible is not None and visible.strip() in ("", "-1"):
        return False  # nothing is visible: no need to import torch
    return _torch_device_count(visible) > 0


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


def effective_gpu_reservation(gpu_per_trial, ray=None):
    """The ``gpu_per_trial`` worth reserving for trials, so that a CPU fallback can actually run.

    Reserving a GPU that does not exist makes Ray wait for it forever, which would stop the estimators'
    CPU fallback from ever starting. A request that cannot be met at all is therefore dropped (with a
    warning) and the trials are scheduled on CPUs.

    Args:
        gpu_per_trial: The requested number of GPUs per trial.
        ray: The ``ray`` module when Ray runs the trials. If Ray is already initialized its cluster-wide
            GPU count decides (workers may have GPUs that this machine lacks); otherwise this machine does.
    """
    if not gpu_per_trial:
        return gpu_per_trial
    if ray is not None and ray.is_initialized():
        available = ray.cluster_resources().get("GPU", 0)
    else:
        available = 1 if cuda_available() else 0
    if available > 0:
        return gpu_per_trial
    warn_gpu_unavailable("the trials", "no GPU is available to reserve")
    return 0
