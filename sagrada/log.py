"""Logging set-up shared by every process."""
from __future__ import annotations

import faulthandler
import logging
import os
import signal
import sys
import traceback

_FORMAT = "%(asctime)s %(levelname)s [%(process_tag)s] %(name)s: %(message)s"


class _Tag(logging.Filter):

    def __init__(self, tag: str):
        super().__init__()
        self.tag = tag

    def filter(self, record: logging.LogRecord) -> bool:
        record.process_tag = self.tag
        return True


def setup_logging(tag: str, level: str | None = None) -> None:
    level = (level or os.environ.get("SAGRADA_LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    handler.addFilter(_Tag(tag))
    root = logging.getLogger("sagrada")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False


def dump_stacks_on_signal() -> None:
    """SIGUSR1 makes this process print what each of its threads is doing, even while it hangs in a driver call."""
    faulthandler.enable(file=sys.stderr)
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)


def failure_text(error: BaseException) -> str:
    """The message alone for problems the operator can fix, the full traceback for everything else."""
    if getattr(error, "operator_error", False):
        return str(error)
    return "".join(traceback.format_exception(error)).rstrip()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("sagrada") else f"sagrada.{name}")
