import functools
import logging
import os
import re
import shutil
import subprocess

logger = logging.getLogger(__name__)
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
def _cuda_device_count() -> int:
    """number of CUDA devices found on this machine (cached; hardware does not change)."""
    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        pass
    if shutil.which("nvidia-smi") is None:
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=False).stdout
    except Exception:
        return 0
    return sum(1 for line in out.splitlines() if line.startswith("GPU"))


def cuda_available() -> bool:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return False
    return _cuda_device_count() > 0


def warn_gpu_unavailable(estimator_name: str) -> None:
    if estimator_name in _warned:
        return
    _warned.add(estimator_name)
    logger.warning(
        "gpu_per_trial was set but no usable CUDA GPU was found; %s will be trained on CPU.",
        estimator_name,
    )
