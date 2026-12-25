"""Tensor parallelism: one process per card, HCCL between them."""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from sagrada.config import rank_environment


class TensorParallel:
    """The collective operations a sharded model needs. With one card every method is a no-op."""

    def __init__(self, rank: int = 0, size: int = 1):
        self.rank = rank
        self.size = size
        self.group_name = ""

    def connect(self, backend: str, port: int, timeout_s: float = 1800.0) -> None:
        if self.size == 1:
            return
        os.environ.update(rank_environment(self.rank, self.size, port))
        if backend == "hccl":
            import habana_frameworks.torch.distributed.hccl  # noqa: F401 - registers the backend
        dist.init_process_group(backend=backend, rank=self.rank, world_size=self.size,
                                timeout=timedelta(seconds=timeout_s))
        self.group_name = dist.distributed_c10d._get_default_group().group_name

    def verify(self, device: torch.device) -> None:
        """A collective that returns a wrong sum would silently corrupt every answer, so check one up front."""
        if self.size == 1:
            return
        probe = torch.full((8,), float(self.rank + 1), device=device)
        dist.all_reduce(probe)
        expected = self.size * (self.size + 1) / 2
        if not torch.allclose(probe.cpu(), torch.full((8,), expected)):
            raise RuntimeError(f"all-reduce returned {probe.cpu().tolist()}, expected {expected}")

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if torch.compiler.is_compiling():
            # The functional form keeps the collective inside the captured graph.
            reduced = torch.ops._c10d_functional.all_reduce(x, "sum", self.group_name)
            return torch.ops._c10d_functional.wait_tensor(reduced)
        dist.all_reduce(x)
        return x

    def broadcast(self, x: torch.Tensor) -> torch.Tensor:
        if self.size > 1:
            dist.broadcast(x, src=0)
        return x

    def close(self) -> None:
        if self.size > 1 and dist.is_initialized():
            dist.destroy_process_group()
