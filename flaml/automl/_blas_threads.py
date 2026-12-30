import functools
import glob
import os
import platform
import sys
import threading

IS_WINDOWS_ARM64 = sys.platform == "win32" and platform.machine().upper() in ("ARM64", "AARCH64")

_SET_NAMES = ("scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_", "openblas_set_num_threads")
_GET_NAMES = ("scipy_openblas_get_num_threads", "scipy_openblas_get_num_threads64_", "openblas_get_num_threads")
_DLL_PATTERNS = ("scipy_openblas*.dll", "libscipy_openblas*.dll", "libopenblas*.dll", "openblas*.dll")

_lock = threading.Lock()
_depth = 0
_saved = []
_handles = {}
_scanned_pkgs = frozenset()


def _target_threads():
    try:
        return int(os.environ.get("FLAML_ARM64_BLAS_THREADS", "1"))
    except ValueError:
        return 1


def _discover():
    """Locate OpenBLAS DLLs shipped by numpy/scipy packages that are already imported."""
    global _scanned_pkgs
    pkgs = frozenset(p for p in ("numpy", "scipy") if p in sys.modules)
    if pkgs == _scanned_pkgs:
        return
    import ctypes

    for pkg in pkgs - _scanned_pkgs:
        mod_file = getattr(sys.modules[pkg], "__file__", None)
        if not mod_file:
            continue
        libs_dir = os.path.join(os.path.dirname(os.path.dirname(mod_file)), pkg + ".libs")
        for pattern in _DLL_PATTERNS:
            for path in glob.glob(os.path.join(libs_dir, pattern)):
                if path in _handles:
                    continue
                entry = None
                try:
                    dll = ctypes.CDLL(path)
                    get_fn = next((getattr(dll, n) for n in _GET_NAMES if hasattr(dll, n)), None)
                    set_fn = next((getattr(dll, n) for n in _SET_NAMES if hasattr(dll, n)), None)
                    if get_fn is not None and set_fn is not None:
                        get_fn.restype = ctypes.c_int
                        get_fn.argtypes = []
                        set_fn.restype = None
                        set_fn.argtypes = [ctypes.c_int]
                        entry = (get_fn, set_fn)
                except OSError:
                    entry = None
                _handles[path] = entry
    _scanned_pkgs = pkgs


def _enter():
    global _depth
    n = _target_threads()
    if n <= 0:
        return False
    with _lock:
        if _depth == 0:
            _discover()
            _saved.clear()
            for entry in _handles.values():
                if entry is None:
                    continue
                get_fn, set_fn = entry
                prev = get_fn()
                if prev != n:
                    set_fn(n)
                    _saved.append((set_fn, prev))
        _depth += 1
    return True


def _exit():
    global _depth
    with _lock:
        _depth -= 1
        if _depth == 0:
            for set_fn, prev in _saved:
                set_fn(prev)
            _saved.clear()


def blas_thread_limited(func):
    """Decorator: run ``func`` with OpenBLAS limited to ``FLAML_ARM64_BLAS_THREADS`` threads.

    Identity on every platform except Windows ARM64.
    """
    if not IS_WINDOWS_ARM64:
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        entered = _enter()
        try:
            return func(*args, **kwargs)
        finally:
            if entered:
                _exit()

    return wrapper
