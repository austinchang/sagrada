"""Reads safetensors checkpoints tensor by tensor, and only the slice a card needs."""
from __future__ import annotations

import json
import os
from collections import OrderedDict

import torch
from safetensors import safe_open

from sagrada.log import get_logger

logger = get_logger(__name__)


class CheckpointError(RuntimeError):
    """The checkpoint is incomplete or does not match its config."""
    operator_error = True


class Checkpoint:
    """Name-to-tensor view over one or many safetensors files.

    Files are memory-mapped and kept open in a small LRU, so host memory stays flat while hundreds of gigabytes
    stream through to the cards.
    """

    MAX_OPEN_FILES = 8

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._files: OrderedDict[str, object] = OrderedDict()
        self._where = self._index()
        self._used: set[str] = set()

    def _index(self) -> dict[str, str]:
        index_path = os.path.join(self.model_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as handle:
                weight_map = json.load(handle)["weight_map"]
            missing = sorted({f for f in weight_map.values() if not os.path.isfile(os.path.join(self.model_dir, f))})
            if missing:
                raise CheckpointError(f"{len(missing)} weight file(s) listed in the index are missing, e.g. {missing[0]}")
            return weight_map
        shards = sorted(f for f in os.listdir(self.model_dir) if f.endswith(".safetensors"))
        if not shards:
            raise CheckpointError(f"no .safetensors files in {self.model_dir}")
        where: dict[str, str] = {}
        for shard in shards:
            with safe_open(os.path.join(self.model_dir, shard), framework="pt") as handle:
                for name in handle.keys():
                    where[name] = shard
        return where

    def _open(self, shard: str):
        handle = self._files.pop(shard, None)
        if handle is None:
            handle = safe_open(os.path.join(self.model_dir, shard), framework="pt")
        self._files[shard] = handle
        while len(self._files) > self.MAX_OPEN_FILES:
            self._files.popitem(last=False)
        return handle

    def names(self) -> list[str]:
        return list(self._where)

    def has(self, name: str) -> bool:
        return name in self._where

    def shape(self, name: str) -> tuple[int, ...]:
        self._require(name)
        return tuple(self._open(self._where[name]).get_slice(name).get_shape())

    def in_fp8(self, name: str) -> bool:
        self._require(name)
        return self._open(self._where[name]).get_slice(name).get_dtype().startswith("F8")

    def _require(self, name: str) -> None:
        if name not in self._where:
            raise CheckpointError(f"tensor {name!r} is missing from {self.model_dir}")

    def get(self, name: str, dim: int | None = None, start: int = 0, stop: int | None = None) -> torch.Tensor:
        """Reads a tensor, or the range [start, stop) along ``dim``."""
        self._require(name)
        self._used.add(name)
        handle = self._open(self._where[name])
        if dim is None:
            return handle.get_tensor(name)
        view = handle.get_slice(name)
        size = view.get_shape()[dim]
        stop = size if stop is None else stop
        if not 0 <= start < stop <= size:
            raise CheckpointError(f"slice [{start}, {stop}) is outside dimension {dim} of {name!r} (size {size})")
        index = tuple(slice(start, stop) if d == dim else slice(None) for d in range(len(view.get_shape())))
        return view[index]

    def unused(self) -> list[str]:
        return [name for name in self._where if name not in self._used]

    def close(self) -> None:
        self._files.clear()
