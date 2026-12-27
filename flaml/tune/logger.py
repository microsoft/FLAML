import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock


@dataclass
class _LogState:
    handlers: list | None = None
    level: int | None = None
    finished: bool = False


_log_lock = Lock()
_log_scopes = {}
_current_scope = ContextVar("flaml_logging_scope")


@contextmanager
def _configure_logging():
    """Save and apply settings together, once the call is ready to configure its logger."""
    target, state = _current_scope.get()
    with _log_lock:
        state.handlers, state.level = target.handlers, target.level
        _log_scopes.setdefault(target, []).append(state)
        yield


def _detach_run_handler(target, handler):
    """Remove a finished run's handler from the logger and any restorable snapshots."""
    with _log_lock:
        target.removeHandler(handler)
        for state in _log_scopes.get(target, ()):
            if handler in state.handlers:
                state.handlers.remove(handler)


@contextmanager
def _logging_scope(target):
    """Restore the last active configuration, even if overlapping calls finish out of order."""
    state = _LogState()
    token = _current_scope.set((target, state))
    try:
        yield
    finally:
        _current_scope.reset(token)
        if state.handlers is not None:
            with _log_lock:
                states = _log_scopes[target]
                state.finished = True
                if states[-1] is state:
                    previous = states.pop()
                    while states and states[-1].finished:
                        previous = states.pop()
                    target.handlers = previous.handlers
                    target.setLevel(previous.level)


class ColoredFormatter(logging.Formatter):
    # ANSI escape codes for colors
    COLORS = {
        # logging.DEBUG: "\033[36m",  # Cyan
        # logging.INFO: "\033[32m",   # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[1;31m",  # Bright Red
    }
    RESET = "\033[0m"  # Reset to default

    def __init__(self, fmt, datefmt, use_color=True):
        super().__init__(fmt, datefmt)
        self.use_color = use_color

    def format(self, record):
        formatted = super().format(record)
        if self.use_color:
            color = self.COLORS.get(record.levelno, "")
            if color:
                return f"{color}{formatted}{self.RESET}"
        return formatted


logger = logging.getLogger(__package__)
use_color = True
if os.getenv("FLAML_LOG_NO_COLOR"):
    use_color = False

logger_formatter = ColoredFormatter(
    "[%(name)s: %(asctime)s] {%(lineno)d} %(levelname)s - %(message)s", "%m-%d %H:%M:%S", use_color
)
