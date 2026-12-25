"""Device management of the simulated card."""
import contextlib
import sys

from . import metrics  # noqa: F401

_initialized = False
FREE_BYTES = 256 * 2**20


def _native():
    return sys.modules["torch_openreg._C"]


def _is_in_bad_fork():
    return False


def _lazy_init():
    global _initialized
    if not _initialized:
        _initialized = True
        _native()._init()


def is_initialized():
    return _initialized


def is_available():
    return True


def device_count():
    return _native()._get_device_count()


def current_device():
    return _native()._get_device()


def set_device(index):
    _native()._set_device(int(index))


def get_device_name(device=None):
    return "GAUDI3-SIM"


def mem_get_info(device=None):
    return FREE_BYTES, 2 * FREE_BYTES


def synchronize(device=None):
    return None


class Event:
    def __init__(self):
        self._recorded = False

    def record(self, stream=None):
        self._recorded = True

    def synchronize(self):
        assert self._recorded, "waiting for an event that was never recorded"


class Stream:
    def wait_stream(self, other):
        assert isinstance(other, Stream)


_default = Stream()


def current_stream(device=None):
    return _default


@contextlib.contextmanager
def stream(target):
    yield
