import glob
import importlib.util
import os
import sys
import types

import torch

SAGRADA_DEVICE_TYPE = "hpusim"
# The real bridge decides which card to use when it is loaded.
LOADED_AS_LOCAL_RANK = os.environ.get("LOCAL_RANK")
_BUILD = os.environ.get("SAGRADA_SIM_BUILD") or os.path.join(os.path.dirname(__file__), "..", "..", "_build")


def library_path() -> str | None:
    found = glob.glob(os.path.join(_BUILD, "_C.*.so"))
    return found[0] if found else None


def _load():
    path = library_path()
    if path is None:
        raise ImportError("the simulated device is not built; run tests/sim/build.sh")
    package = types.ModuleType("torch_openreg")
    package.__path__ = []
    sys.modules["torch_openreg"] = package
    spec = importlib.util.spec_from_file_location("torch_openreg._C", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["torch_openreg._C"] = module
    spec.loader.exec_module(module)
    package._C = module
    return module


_C = _load()

from . import hpu  # noqa: E402

torch.utils.rename_privateuse1_backend(SAGRADA_DEVICE_TYPE)
torch._register_device_module(SAGRADA_DEVICE_TYPE, hpu)
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)

from . import core, internal, ops, utils  # noqa: E402,F401
from .internal import backend  # noqa: E402,F401
