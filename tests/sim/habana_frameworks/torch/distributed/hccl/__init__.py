"""HCCL of the simulated card: every collective takes a detour over the host and gloo."""
import os

import habana_frameworks.torch as bridge
import torch
import torch.distributed as dist


class _Done(dist.Work):
    def __init__(self, tensors):
        super().__init__()
        self._future = torch.futures.Future()
        self._future.set_result(tensors)

    def wait(self, timeout=None):
        return True

    def get_future(self):
        return self._future


class _HostGroup(dist.ProcessGroup):
    def __init__(self, store, rank, size, timeout):
        super().__init__(rank, size)
        self._gloo = dist.ProcessGroupGloo(store, rank, size, timeout)

    group_name = "hccl-sim"

    def getBackendName(self):
        return "hccl"

    def _over_host(self, operation, tensors, options):
        for tensor in tensors:
            assert tensor.device.type == bridge.SAGRADA_DEVICE_TYPE, "HCCL works on card memory only"
            host = tensor.cpu()
            operation([host], *options).wait()
            tensor.copy_(host)
        return _Done(tensors)

    def allreduce(self, tensors, opts=None):
        return self._over_host(self._gloo.allreduce, tensors, () if opts is None else (opts,))

    def broadcast(self, tensors, opts):
        return self._over_host(self._gloo.broadcast, tensors, (opts,))


def _create(store, rank, size, timeout):
    assert bridge.LOADED_AS_LOCAL_RANK == os.environ["LOCAL_RANK"], "the bridge was loaded before its card was chosen"
    group = _HostGroup(store, rank, size, timeout)
    # Compiled graphs find the group by its name. PyTorch does this itself for groups written in C++.
    dist.distributed_c10d._register_process_group(group.group_name, group)
    return group


dist.Backend.register_backend("hccl", _create, devices=[bridge.SAGRADA_DEVICE_TYPE])


def initialize_distributed_hpu():
    return tuple(int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
