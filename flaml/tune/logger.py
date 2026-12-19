import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock


@dataclass
class _LogState:
    handlers: list
    level: int
    finished: bool = False


_log_lock = Lock()
_log_scopes = {}


@contextmanager
def _logging_scope(target):
    """Restore shared package logging even when overlapping calls exit out of order."""
    with _log_lock:
        states = _log_scopes.setdefault(target, [])
        state = _LogState(target.handlers, target.level)
        states.append(state)
    try:
        yield
    finally:
        with _log_lock:
            state.finished = True
            # A later call still owns the logger until it finishes.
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
