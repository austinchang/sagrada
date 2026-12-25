"""Device runtime: everything that differs between a Gaudi card and the CPU used for development."""
from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import types
from typing import Callable

import numpy as np
import torch

from sagrada.backend.kernels import Kernels
from sagrada.config import ConfigError, EngineConfig
from sagrada.log import get_logger

logger = get_logger(__name__)


def hpu_available() -> bool:
    if importlib.util.find_spec("habana_frameworks") is None:
        return False
    try:
        import habana_frameworks.torch.hpu as hthpu
        return bool(hthpu.is_available()) and hthpu.device_count() > 0
    except Exception:  # noqa: BLE001 - a broken driver install must not look like a missing one
        logger.exception("habana_frameworks is installed but the driver could not be queried")
        return False


class HostCopy:
    """A device tensor on its way to the host."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def numpy(self) -> np.ndarray:
        return self._tensor.cpu().numpy()


class Runtime:
    """CPU runtime, and the interface the HPU runtime implements."""

    device_type = "cpu"
    collective_backend = "gloo"
    default_backend = "aot_eager"

    def __init__(self, config: EngineConfig):
        self.config = config
        self.device = torch.device("cpu")
        self.exec_mode = config.exec_mode
        self.kernels: Kernels = Kernels(config.fp32_softmax)

    # --- graphs ------------------------------------------------------------------------------------------------

    def compile(self, fn: Callable, name: str | None = None) -> Callable:
        """A program of its own, even if the same function is compiled again.

        ``torch.compile`` keeps the compiled variants on the function's code object, searches them on every call and
        gives up after a handful. A copy of the code object starts with an empty list.
        """
        if self.exec_mode == "eager":
            return fn
        return torch.compile(_clone(fn, name or fn.__name__), backend=self.config.compile_backend or
                             self.default_backend, dynamic=False, fullgraph=True)

    def compile_only(self):
        """Context in which graphs are compiled without being executed, where the device supports that."""
        return contextlib.nullcontext()

    def graph_compilations(self) -> int | None:
        """Number of graphs compiled by the device so far, or None if the device does not count them."""
        return None

    # --- memory and transfers ----------------------------------------------------------------------------------

    def memory(self) -> tuple[int, int]:
        """(free, total) bytes available to the KV cache."""
        total = available = 0
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
        limit = int(float(os.environ.get("SAGRADA_CPU_KV_GB", "2")) * 2**30)
        return min(available, limit), total

    def to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device, non_blocking=True)

    def host_copy(self, tensor: torch.Tensor) -> HostCopy:
        return HostCopy(tensor)

    def fence(self) -> Callable[[], None]:
        """Marks this point of the device's work; calling the result waits until the device has reached it."""
        return lambda: None

    def synchronize(self) -> None:
        return None

    def describe(self) -> dict:
        return {"device": "cpu", "torch": torch.__version__, "exec_mode": self.exec_mode, "kernels": self.kernels.name}


class _HpuHostCopy(HostCopy):

    def __init__(self, hthpu, stream, tensor: torch.Tensor):
        super().__init__(tensor)
        self._event = hthpu.Event()
        compute = hthpu.current_stream()
        with hthpu.stream(stream):
            stream.wait_stream(compute)
            self._host = tensor.to("cpu", non_blocking=True)
            self._event.record()

    def numpy(self) -> np.ndarray:
        self._event.synchronize()
        self._tensor = None
        return self._host.numpy()


class HpuRuntime(Runtime):
    device_type = "hpu"
    collective_backend = "hccl"
    default_backend = "hpu_backend"

    def __init__(self, config: EngineConfig):
        super().__init__(config)
        if importlib.util.find_spec("habana_frameworks") is None:
            raise ConfigError("device 'hpu' was requested but habana_frameworks is not installed; "
                              "run inside an Intel Gaudi PyTorch image")
        import habana_frameworks.torch as ht
        import habana_frameworks.torch.core  # noqa: F401 - registers the device
        import habana_frameworks.torch.hpu as hthpu

        if ht.utils.internal.is_lazy():
            raise ConfigError("the Habana bridge started in lazy mode; set PT_HPU_LAZY_MODE=0")
        self._hthpu = hthpu
        # The device name only differs in the test-suite, which registers a simulated card under its own name.
        self.device_type = getattr(ht, "SAGRADA_DEVICE_TYPE", "hpu")
        self.device = torch.device(self.device_type)
        self._copy_stream = None
        dynamo = torch._dynamo.config
        if hasattr(dynamo, "fail_on_recompile_limit_hit"):
            # Falling back to op-by-op execution would be a silent, order-of-magnitude slowdown.
            dynamo.fail_on_recompile_limit_hit = True

    def compile_only(self):
        try:
            import habana_frameworks.torch.internal.bridge_config as bridge
            with bridge.env_setting("PT_COMPILE_ONLY_MODE", True):
                pass
            return bridge.env_setting("PT_COMPILE_ONLY_MODE", True)
        except (ImportError, AttributeError, KeyError):
            logger.warning("PT_COMPILE_ONLY_MODE is not available; warm-up will execute every graph and take longer")
            return contextlib.nullcontext()

    def graph_compilations(self) -> int | None:
        try:
            from habana_frameworks.torch.hpu.metrics import metric_global
            return int(metric_global("graph_compilation").stats()[0][1])
        except Exception:  # noqa: BLE001 - diagnostics only
            return None

    def memory(self) -> tuple[int, int]:
        free, total = self._hthpu.mem_get_info()
        return int(free), int(total)

    def host_copy(self, tensor: torch.Tensor) -> HostCopy:
        if self._copy_stream is None:
            self._copy_stream = self._hthpu.Stream()
        return _HpuHostCopy(self._hthpu, self._copy_stream, tensor)

    def fence(self) -> Callable[[], None]:
        event = self._hthpu.Event()
        event.record()
        return event.synchronize

    def synchronize(self) -> None:
        self._hthpu.synchronize()

    def describe(self) -> dict:
        import importlib.metadata as metadata

        def version(package: str) -> str:
            try:
                return metadata.version(package)
            except metadata.PackageNotFoundError:
                return "unknown"

        info = super().describe()
        info.update(device=self.device_type, bridge=version("habana-torch-plugin"))
        with contextlib.suppress(Exception):
            info["card"] = self._hthpu.get_device_name()
        return info


def create_runtime(config: EngineConfig) -> Runtime:
    device = config.device
    if device == "auto":
        device = "hpu" if hpu_available() else "cpu"
        logger.info("device auto-detection picked %s", device)
    return HpuRuntime(config) if device == "hpu" else Runtime(config)


class ProgramCache:
    """Compiled functions, one per bucket.

    A bucket owns exactly the graphs it needs, and a shape that was never warmed up shows up as a new entry instead of
    an unexplained pause.
    """

    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self._programs: dict[tuple, Callable] = {}
        self.sealed = False
        self.late_compiles = 0

    def __len__(self) -> int:
        return len(self._programs)

    def get(self, fn: Callable, *key) -> Callable:
        if self.runtime.exec_mode == "eager":
            return fn
        full_key = (fn.__qualname__, *key)
        program = self._programs.get(full_key)
        if program is None:
            if self.sealed:
                self.late_compiles += 1
                logger.warning("graph %s was not covered by warm-up and is compiled now; expect one slow step",
                               full_key)
            program = self.runtime.compile(fn, "_".join(map(str, full_key)))
            self._programs[full_key] = program
        return program


def _clone(fn: Callable, name: str) -> Callable:
    name = re.sub(r"\W+", "_", name).strip("_")
    clone = types.FunctionType(fn.__code__.replace(co_name=name), fn.__globals__, name, fn.__defaults__,
                               fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone
