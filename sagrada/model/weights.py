"""Maps checkpoint tensors to the slice, dtype and precision each card holds."""
from __future__ import annotations

import math
import re

import torch

from sagrada.backend.kernels import fp8_quantize
from sagrada.model.checkpoint import Checkpoint, CheckpointError
from sagrada.model.spec import ModelSpec, UnsupportedModelError

_PREFIXES = ("model.language_model.", "language_model.model.", "model.", "")
_VISION = "visual."  # the image encoder
_DRAFTS = "mtp."  # multi-token prediction
_NOT_USED = ("vision_",)  # parts of a checkpoint this engine has no use for: other encoders
# Matrices of which every card has a full copy.
_COPIED = (".q_a_", ".kv_a_", ".indexer.", ".mlp.gate.", ".mlp.router.", "norm.weight", "hyper_connection", ".ple.norm",
           ".ple.conv1d")
_FP8_DTYPES = (torch.float8_e4m3fn,)


def is_extra(name: str, spec: ModelSpec, images: bool = False) -> bool:
    """Whether the engine leaves the tensor ``name`` alone on purpose. Some checkpoints number the layer for multi-token
    prediction as if it came after the last one."""
    if _VISION in name:
        return not images
    if _DRAFTS in name:
        return not spec.mtp
    layer = re.search(r"\blayers\.(\d+)\.", name)
    return any(part in name for part in _NOT_USED) or (layer is not None and int(layer[1]) >= spec.num_layers)


def split_range(size: int, rank: int, parts: int) -> tuple[int, int]:
    if size % parts:
        raise UnsupportedModelError(f"dimension {size} cannot be split over {parts} cards")
    step = size // parts
    return rank * step, (rank + 1) * step


def split_groups(size: int, group: int, rank: int, parts: int) -> tuple[int, int]:
    """Like split_range, for data that can only be cut at multiples of ``group``. Shares may differ by one group."""
    groups = -(-size // group)
    if groups < parts:
        raise UnsupportedModelError(f"dimension {size} (in groups of {group}) cannot be split over {parts} cards")
    return rank * groups // parts * group, min((rank + 1) * groups // parts * group, size)


def weight_bytes(checkpoint: Checkpoint, spec: ModelSpec, tp_size: int, dtype: torch.dtype, quantization: str,
                 images: bool = False) -> int:
    """How much of each card's memory the weights are going to take, from the names and shapes alone."""
    precision, plain = spec.precision(quantization), torch.empty(0, dtype=dtype).element_size()
    split = whole = 0
    for name in checkpoint.names():
        if is_extra(name, spec, images):
            continue
        shape = checkpoint.shape(name)
        count = math.prod(shape)
        if _VISION in name:
            whole += count * plain
        elif name.endswith("embed_tokens.weight"):  # every card has all of it, and of the output head in fp32
            whole += count * (plain + (4 if spec.tie_embeddings else 0))
        elif name == "lm_head.weight":
            whole += 0 if spec.tie_embeddings else count * 4
        elif name.endswith("_blocks"):  # MXFP4: two values per byte
            split += count if precision == "mxfp4" else count * 2 * plain
        elif name.endswith("_scales"):
            split += count if precision == "mxfp4" else 0
        elif ".ngram_embedding." in name:
            split += count * (1 if precision == "fp8" or checkpoint.in_fp8(name) else plain)
        elif "weight_scale" not in name:
            matrix = len(shape) > 1 and re.search(r"proj|\.wq_b|\.wk\.", name) and not name.endswith(
                (".kv_b_proj.weight", ".weights_proj.weight"))
            fp8 = matrix and (quantization == "fp8" or (precision == "fp8" and checkpoint.in_fp8(name)))
            size = count * (1 if fp8 else plain)
            if any(part in name for part in _COPIED):
                whole += size
            else:
                split += size
    return whole + split // tp_size


class WeightLoader:

    def __init__(self, checkpoint: Checkpoint, spec: ModelSpec, rank: int, tp_size: int, device: torch.device,
                 dtype: torch.dtype, quantization: str):
        self.checkpoint = checkpoint
        self.spec = spec
        self.rank = rank
        self.tp_size = tp_size
        self.device = device
        self.dtype = dtype
        self.quantization = quantization
        self.prefix = next((p for p in _PREFIXES if checkpoint.has(f"{p}embed_tokens.weight")), None)
        if self.prefix is None:
            raise CheckpointError("no embed_tokens.weight found in the checkpoint")
        self.fp8_checkpoint = spec.stored_as == "fp8"
        self.precision = spec.precision(quantization)

    def runs_in_fp8(self, name: str) -> bool:
        """Whether the matrix ``name`` (full name, without ".weight") is to be multiplied in FP8."""
        if self.quantization == "auto":
            return self.fp8_checkpoint and self.checkpoint.in_fp8(f"{name}.weight")
        return self.quantization == "fp8"

    # --- raw access --------------------------------------------------------------------------------------------

    def place(self, tensor: torch.Tensor, dtype: torch.dtype | None = None) -> torch.nn.Parameter:
        tensor = tensor.to(dtype=dtype or self.dtype).contiguous()
        return torch.nn.Parameter(tensor.to(self.device), requires_grad=False)

    def full(self, name: str, dtype: torch.dtype | None = None) -> torch.nn.Parameter:
        return self.place(self.checkpoint.get(self.prefix + name), dtype)

    def matrix(self, name: str, dim: int | None = None, start: int = 0, stop: int | None = None) -> torch.Tensor:
        """Reads (a slice of) a weight matrix on the host, undoing FP8 storage if the checkpoint uses it."""
        weight = self.checkpoint.get(f"{name}.weight", dim, start, stop)
        if weight.dtype not in _FP8_DTYPES:
            return weight
        rows, cols = self.checkpoint.shape(f"{name}.weight")
        row_range = (start, stop if stop is not None else rows) if dim == 0 else (0, rows)
        col_range = (start, stop if stop is not None else cols) if dim == 1 else (0, cols)
        if self.checkpoint.has(f"{name}.weight_scale"):
            scale = self.checkpoint.get(f"{name}.weight_scale").float().reshape(-1)
            if scale.numel() == rows:
                scale = scale[row_range[0]:row_range[1]].unsqueeze(-1)
            elif scale.numel() != 1:
                raise CheckpointError(f"unexpected scale shape for {name!r}")
        elif self.checkpoint.has(f"{name}.weight_scale_inv"):
            # Despite its name this is the multiplier, one per 128 x 128 tile.
            tiles = self.checkpoint.get(f"{name}.weight_scale_inv").float()
            tile = self.spec.quantization_config.get("weight_block_size") or (128, 128)
            row_index = torch.arange(*row_range) // int(tile[0])
            col_index = torch.arange(*col_range) // int(tile[1])
            scale = tiles.index_select(0, row_index).index_select(1, col_index)
        else:
            raise CheckpointError(f"FP8 weight {name!r} has no scale")
        return (weight.float() * scale).to(torch.bfloat16 if self.dtype == torch.bfloat16 else torch.float32)

    # --- sharded views -----------------------------------------------------------------------------------------

    def shard(self, size: int) -> tuple[int, int]:
        return split_range(size, self.rank, self.tp_size)

    def linear_parts(self, name: str, ranges: list[tuple[int, int]], dim: int) -> torch.Tensor:
        parts = [self.matrix(self.prefix + name, dim, start, stop) for start, stop in ranges]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)

    def bias_parts(self, name: str, ranges: list[tuple[int, int]]) -> torch.nn.Parameter:
        full = f"{self.prefix}{name}.bias"
        return self.place(torch.cat([self.checkpoint.get(full, 0, start, stop) for start, stop in ranges]))

    def quantized(self, matrix: torch.Tensor) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
        """FP8 weight with one scale per output channel."""
        weight, scale = fp8_quantize(matrix)
        return self.place(weight, torch.float8_e4m3fn), self.place(scale.squeeze(-1), torch.float32)
