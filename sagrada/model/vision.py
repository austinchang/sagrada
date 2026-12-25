"""The image encoder and the way its results get into the decoder.

A picture is encoded once, by itself. The results stay on the card in a table with one row per image token, and a
prefill step picks up the rows it needs. That way a picture can be spread over several prefill chunks, and a picture
that turns up again, as in every further turn of a conversation, does not have to be encoded again.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sagrada.backend.kernels import ACTIVATIONS, ATTENTION_SCORE_BYTES, Kernels, swap
from sagrada.images import ImageInput, ImageProcessor, grid_corners, patch_coordinates
from sagrada.model.spec import ModelSpec, VisionSpec
from sagrada.model.weights import WeightLoader


class _Affine(nn.Module):
    """A matrix with a bias. Stays in the plain precision: the encoder is small next to the decoder."""

    def __init__(self, loader: WeightLoader, name: str):
        super().__init__()
        self.weight = loader.place(loader.matrix(name))
        self.bias = loader.place(loader.checkpoint.get(f"{name}.bias"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class _LayerNorm(nn.Module):
    EPS = 1e-6

    def __init__(self, loader: WeightLoader, name: str):
        super().__init__()
        self.weight = loader.place(loader.checkpoint.get(f"{name}.weight"), torch.float32)
        self.bias = loader.place(loader.checkpoint.get(f"{name}.bias"), torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.float()
        wide = wide - wide.mean(dim=-1, keepdim=True)
        wide = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.EPS)
        return (wide * self.weight + self.bias).to(x.dtype)


class VisionBlock(nn.Module):

    def __init__(self, loader: WeightLoader, kernels: Kernels, spec: VisionSpec, name: str):
        super().__init__()
        self.kernels, self.heads = kernels, spec.num_heads
        self.norm1, self.norm2 = _LayerNorm(loader, f"{name}.norm1"), _LayerNorm(loader, f"{name}.norm2")
        self.qkv, self.proj = _Affine(loader, f"{name}.attn.qkv"), _Affine(loader, f"{name}.attn.proj")
        self.fc1, self.fc2 = _Affine(loader, f"{name}.mlp.linear_fc1"), _Affine(loader, f"{name}.mlp.linear_fc2")
        self.activation = ACTIVATIONS[spec.activation]

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """h is [patches, hidden]; ``bias`` ([1, 1, 1, patches]) hides the padding. Every patch sees all others."""
        patches, width = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(patches, 3 * self.heads, width // self.heads).split(self.heads, dim=1)
        q, k = self.kernels.rotary(q, cos, sin), self.kernels.rotary(k, cos, sin)
        q, k, v = (swap(x, 0, 1).unsqueeze(0) for x in (q, k, v))
        # The scores of a large picture with itself would take gigabytes, so it looks at itself bit by bit.
        rows = max(1, min(patches, ATTENTION_SCORE_BYTES // (4 * self.heads * patches)))
        parts = []
        for start in range(0, patches, rows):
            stop = min(start + rows, patches)
            parts.append(self.kernels.prompt_attention(q[:, :, start:stop], k, v,
                                                       bias.expand(1, 1, stop - start, patches), None))
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        h = h + self.proj(swap(out.squeeze(0), 0, 1).reshape(patches, width))
        return h + self.fc2(self.activation(self.fc1(self.norm2(h))))


class Merger(nn.Module):
    """Turns the patches of one token into a vector the decoder understands."""

    def __init__(self, loader: WeightLoader, spec: VisionSpec, name: str, norm_after: bool):
        super().__init__()
        self.width, self.norm_after = spec.hidden_size * spec.patches_per_token, norm_after
        self.norm = _LayerNorm(loader, f"{name}.norm")
        self.fc1, self.fc2 = _Affine(loader, f"{name}.linear_fc1"), _Affine(loader, f"{name}.linear_fc2")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.norm(h.view(-1, self.width)) if self.norm_after else self.norm(h).view(-1, self.width)
        return self.fc2(F.gelu(self.fc1(h)))


class VisionModel(nn.Module):

    def __init__(self, spec: ModelSpec, loader: WeightLoader, kernels: Kernels, processor: ImageProcessor):
        super().__init__()
        self.spec: VisionSpec = spec.vision
        self.processor = processor
        checkpoint, vision = loader.checkpoint, self.spec
        base = next((p for p in ("model.visual.", "visual.") if checkpoint.has(f"{p}pos_embed.weight")), "model.visual.")
        # The encoder is made for films and takes frames in pairs. Both frames of a still picture are the same, so the
        # two halves of the first matrix can be added up in advance.
        first = checkpoint.get(f"{base}patch_embed.proj.weight").float().sum(dim=2)
        self.patch_weight = loader.place(first.reshape(vision.hidden_size, -1))
        self.patch_bias = loader.place(checkpoint.get(f"{base}patch_embed.proj.bias"))
        self.positions = loader.place(checkpoint.get(f"{base}pos_embed.weight"))
        self.blocks = nn.ModuleList(VisionBlock(loader, kernels, vision, f"{base}blocks.{index}")
                                    for index in range(vision.depth))
        self.merger = Merger(loader, vision, f"{base}merger", norm_after=False)
        # By the block behind which they stand, in the order of the decoder layers that take their results.
        self.deep_mergers = {block: Merger(loader, vision, f"{base}deepstack_merger_list.{index}", norm_after=True)
                             for index, block in enumerate(vision.deep_blocks)}
        self.dtype = loader.dtype
        quarter = vision.hidden_size // vision.num_heads // 4
        self._frequencies = vision.rope_theta**(-np.arange(quarter, dtype=np.float32) / quarter)

    def host_inputs(self, image: ImageInput | None, patches: int) -> tuple[np.ndarray, ...]:
        """The inputs of vision_inputs for a picture, padded to ``patches``. None: padding only."""
        vision, merge = self.spec, self.spec.merge_size
        half = 2 * len(self._frequencies)
        pixels = np.zeros((patches, vision.channels * vision.patch_size**2), dtype=np.float32)
        corners, weights = np.zeros((patches, 4), dtype=np.int32), np.zeros((patches, 4), dtype=np.float32)
        cos, sin = np.ones((patches, half), dtype=np.float32), np.zeros((patches, half), dtype=np.float32)
        count = np.ones(1, dtype=np.int32)
        if image is not None:
            count[0] = size = image.patches
            pixels[:size] = self.processor.patches(image)
            corners[:size], weights[:size] = grid_corners(image.rows, image.cols, merge, vision.position_grid)
            angles = np.concatenate([place[:, None].astype(np.float32) * self._frequencies
                                     for place in patch_coordinates(image.rows, image.cols, merge)], axis=1)
            np.cos(angles, out=cos[:size])
            np.sin(angles, out=sin[:size])
        return pixels, corners, weights, cos, sin, count


# --- graph functions, one per number of patches ------------------------------------------------------------------------


def vision_inputs(model: VisionModel, pixels: torch.Tensor, corners: torch.Tensor, weights: torch.Tensor,
                  cos: torch.Tensor, sin: torch.Tensor, count: torch.Tensor, patches: int):
    dtype = model.dtype
    h = F.linear(pixels.to(dtype), model.patch_weight, model.patch_bias)
    near = model.positions.index_select(0, corners.flatten()).view(patches, 4, -1).float()
    h = h + (near * weights.unsqueeze(-1)).sum(dim=1).to(dtype)
    padding = torch.arange(patches, dtype=torch.int32, device=h.device) >= count
    bias = torch.zeros_like(padding, dtype=dtype).masked_fill(padding, float("-inf")).view(1, 1, 1, patches)
    cos, sin = (torch.cat((x, x), dim=-1).unsqueeze(1).to(dtype) for x in (cos, sin))
    return h, cos, sin, bias


def vision_block(block: VisionBlock, h, cos, sin, bias):
    return block(h, cos, sin, bias)


def store_features(merger: Merger, h: torch.Tensor, table: torch.Tensor, rows: torch.Tensor) -> None:
    table.index_copy_(0, rows.to(torch.int64), merger(h))
