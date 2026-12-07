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


def version_tuple(version: str, n: int = 2) -> tuple:
    """Parse the leading numeric components of a version string into a tuple of ints.

    Unlike comparing version strings lexicographically (``"1.10" < "1.6"`` is True),
    tuples compare correctly: ``version_tuple("1.10.0") > version_tuple("1.6.0")``.
    Pre-release suffixes such as ``"2.0.0rc1"`` are tolerated.
    """
    parts = [int(x) for x in re.findall(r"\d+", str(version))[:n]]
    return tuple(parts + [0] * (n - len(parts)))


@functools.lru_cache(maxsize=1)
def _probe_cuda() -> tuple:
    """Probe the machine once for CUDA GPUs.

    Returns:
        ``(count, uuids, honours_visible_devices)``. ``nvidia-smi`` is tried first (cheap, and it
        works for GPUs that are usable by libraries such as XGBoost even when a CPU-only PyTorch is
        installed). PyTorch is only a fallback; its count already reflects ``CUDA_VISIBLE_DEVICES``
        at the time of the probe, which is what ``honours_visible_devices`` records.
        The result is cached; call ``_probe_cuda.cache_clear()`` after changing the hardware setup.
    """
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10, check=False).stdout
        except Exception:
            out = ""
        count = sum(1 for line in out.splitlines() if line.startswith("GPU "))
        if count:
            return count, tuple(re.findall(r"UUID: ((?:GPU|MIG)-[0-9a-fA-F-]+)", out)), False
    try:
        import torch

        return int(torch.cuda.device_count()), (), True
    except Exception:
        return 0, (), False


def _visible_count(total: int, uuids: tuple, visible: str) -> int:
    """Number of devices left usable by ``CUDA_VISIBLE_DEVICES=visible``.

    Like CUDA, this stops at the first entry that is not a valid device index or UUID (prefix).
    """
    count = 0
    for token in (t.strip() for t in visible.split(",")):
        if token.isdigit():
            valid = int(token) < total
        else:
            valid = bool(token) and any(u.startswith(token) for u in uuids)
        if not valid:
            break
        count += 1
    return count


def cuda_available() -> bool:
    """Whether at least one CUDA GPU is usable by this process.

    ``CUDA_VISIBLE_DEVICES`` is evaluated on every call (Ray and FLAML set it per worker/trial),
    while the hardware probe is cached.
    """
    total, uuids, honours_visible = _probe_cuda()
    if total <= 0:
        return False
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return True
    if honours_visible:
        return visible.strip() not in ("", "-1")
    return _visible_count(total, uuids, visible) > 0


def warn_gpu_unavailable(estimator_name: str) -> None:
    """Log (once per estimator class) that a GPU was requested but is not available.

    Nothing is logged, and the warning is not consumed, while ``verbose`` suppresses warnings.
    """
    if estimator_name in _warned or not logger.isEnabledFor(logging.WARNING):
        return
    _warned.add(estimator_name)
    logger.warning(
        "gpu_per_trial was set but no usable CUDA GPU was found; %s will be trained on CPU.",
        estimator_name,
    )
