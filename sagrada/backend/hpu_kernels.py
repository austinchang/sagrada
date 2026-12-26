"""Fused kernels for Gaudi.

Call forms follow Intel Gaudi software 1.24. Two shapes the fused attention kernel is known to mishandle are
avoided here rather than left to the caller:

* an attention bias whose [queries, keys] plane reaches 2**31 bytes makes the kernel return NaN, because it indexes
  the plane with a signed 32-bit byte offset. The query dimension is tiled so no plane gets that large.
* a key length that is an exact power of two from 65536 up returns wrong rows for some head layouts. One fully
  masked block is appended to move the length off the power of two.
"""
from __future__ import annotations

import torch

from sagrada.backend.kernels import ACTIVATIONS, FP8_MAX, Kernels, swap
from sagrada.model.spec import MXFP4_GROUP

_BIAS_PLANE_LIMIT = 2**31
_POWER_OF_TWO_MIN = 65536
_POWER_OF_TWO_PAD = 128


def _dynamic_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 values with one scale per token. The cast takes the inverse scale in the dtype of the data."""
    largest = torch.maximum(x.amax(dim=-1, keepdim=True), -x.amin(dim=-1, keepdim=True))
    scale = (largest + 1e-8) / FP8_MAX
    quantized = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / scale, False, False, torch.float8_e4m3fn)[0]
    return quantized, scale.float()


def _fp8_pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x as (first + second / 16) * scale, with both parts in FP8, [n, 2, width], and one scale per row, [n, 1].

    One FP8 number has four significant bits, and products with data rounded like that are off by some 4 percent. The
    second part holds what the first one leaves over, which makes the pair about as precise as BF16.
    """
    wide = x.float()
    scale = (wide.abs().amax(dim=-1, keepdim=True) + 1e-8) / FP8_MAX
    scaled = wide / scale

    def cast(values: torch.Tensor) -> torch.Tensor:
        return torch.ops.hpu.cast_to_fp8_v2(values.to(torch.bfloat16), None, False, False, torch.float8_e4m3fn)[0]

    first = cast(scaled)
    second = cast((scaled - torch.ops.hpu.cast_from_fp8(first, None, torch.float32)) * 16)
    return torch.stack((first, second), dim=1), scale


class HpuKernels(Kernels):
    """Fused operators, each of which can be switched off on its own through ``disabled``."""

    name = "hpu-fused"
    FUSED = ("rms_norm", "rotary", "prompt_attention", "merge_block_weights", "moe", "swiglu_moe", "mxfp4_moe",
             "fp8_linear", "fp8_rows", "fp8_moe", "moe_by_token")

    def __init__(self, fp32_softmax: bool = True, disabled: frozenset[str] = frozenset()):
        super().__init__(fp32_softmax)
        from habana_frameworks.torch.hpex.kernels import FusedSDPA, RotaryPosEmbeddingMode, apply_rotary_pos_emb
        from habana_frameworks.torch.hpex.normalization import FusedRMSNorm

        self._fused_sdpa = FusedSDPA
        self._fused_rms_norm = FusedRMSNorm
        self._apply_rotary = apply_rotary_pos_emb
        self._rotary_mode = RotaryPosEmbeddingMode.BLOCKWISE
        self._plain = Kernels(fp32_softmax)
        self.disabled = frozenset(disabled)
        for name in self.disabled:
            if name not in self.FUSED:
                raise ValueError(f"unknown fused kernel {name!r}")
            setattr(self, name, getattr(Kernels, name).__get__(self))

    @property
    def fetches_experts(self) -> bool:
        return "moe_by_token" not in self.disabled

    def plain(self) -> Kernels:
        return self._plain

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        # The fused kernel takes 3-D input and one dtype for data and weight.
        wide = x.to(weight.dtype).reshape(-1, x.shape[-2] if x.dim() > 1 else 1, x.shape[-1])
        return self._fused_rms_norm.apply(wide, weight, eps).reshape(x.shape).to(x.dtype)

    def rotary(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return self._apply_rotary(x, cos, sin, None, 0, self._rotary_mode)

    def prompt_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                         lengths: torch.Tensor | None, sinks: torch.Tensor | None = None) -> torch.Tensor:
        softmax_mode = "fp32" if self.fp32_softmax else "fast"
        scale, width = q.shape[-1]**-0.5, v.shape[-1]
        if width != q.shape[-1]:  # the fused kernel wants keys and values of the same size
            common = max(width, q.shape[-1])
            q, k, v = (x if x.shape[-1] == common else torch.cat(
                (x, x.new_zeros(*x.shape[:-1], common - x.shape[-1])), dim=-1) for x in (q, k, v))
            return self._prompt_attention(q, k, v, mask, lengths, sinks, scale, softmax_mode)[..., :width]
        return self._prompt_attention(q, k, v, mask, lengths, sinks, scale, softmax_mode)

    def _prompt_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                          lengths: torch.Tensor | None, sinks: torch.Tensor | None, scale: float,
                          softmax_mode: str) -> torch.Tensor:
        # Older releases do not know the last arguments, so they are only passed to models that need them.
        extra = () if sinks is None else (False, False, (-1, -1), sinks)
        if mask is None:
            return self._fused_sdpa.apply(q, k, v, None, 0.0, True, scale, softmax_mode, True, lengths, "right", *extra)

        keys = k.shape[-2]
        if keys >= _POWER_OF_TWO_MIN and keys & (keys - 1) == 0:
            k = torch.cat((k, k.new_zeros(*k.shape[:-2], _POWER_OF_TWO_PAD, k.shape[-1])), dim=-2)
            v = torch.cat((v, v.new_zeros(*v.shape[:-2], _POWER_OF_TWO_PAD, v.shape[-1])), dim=-2)
            pad = mask.new_full((*mask.shape[:-1], _POWER_OF_TWO_PAD), float("-inf"))
            mask = torch.cat((mask, pad), dim=-1)

        queries = q.shape[-2]
        row_bytes = mask.shape[-1] * mask.element_size()
        rows = max(1, min(queries, (_BIAS_PLANE_LIMIT - 1) // row_bytes))
        parts = []
        for start in range(0, queries, rows):
            stop = min(start + rows, queries)
            parts.append(
                self._fused_sdpa.apply(q[..., start:stop, :], k, v, mask[..., start:stop, :], 0.0, False, scale,
                                       softmax_mode, True, None, "right", *extra))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2)

    def merge_block_weights(self, block_max: torch.Tensor, block_sum: torch.Tensor, groups: torch.Tensor,
                            mapping: torch.Tensor) -> torch.Tensor:
        blocks, heads = block_max.shape
        batch = mapping.shape[1]
        # The fused operator marks padding with -1 and wants 5-D statistics.
        marked = (groups - (groups == batch).to(groups.dtype) * (batch + 1)).to(torch.int64)
        rescale = torch.ops.hpu.block_softmax_adjustment(block_max.view(blocks, heads, 1, 1, 1),
                                                         block_sum.view(blocks, heads, 1, 1, 1), marked, batch,
                                                         [blocks, heads, 1, 1, 1])
        return rescale.view(blocks, heads)

    def moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
            down: list, activation: str) -> torch.Tensor:
        return torch.ops.hpu.mixture_of_experts(hidden_states=x,
                                                expert_routing_table=expert_ids.to(torch.int64),
                                                router_weights=expert_weights.to(x.dtype),
                                                w12=gate_up,
                                                w3=down,
                                                permuted_weights=True,
                                                activation=activation,
                                                experts_min=0,
                                                experts_max=len(gate_up) - 1)

    def swiglu_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                   down: list, gate_up_bias: list, down_bias: list, alpha: float, limit: float) -> torch.Tensor:
        # This overload is made for GPT-OSS: the gate and its two constants are built in.
        if (alpha, limit) != (1.702, 7.0):
            return Kernels.swiglu_moe(self, x, expert_ids, expert_weights, gate_up, down, gate_up_bias, down_bias,
                                      alpha, limit)
        return torch.ops.hpu.mixture_of_experts.bias_fused_weights(hidden_states=x,
                                                                   expert_routing_table=expert_ids.to(torch.int64),
                                                                   router_weights=expert_weights.to(x.dtype),
                                                                   w12=gate_up,
                                                                   w3=down,
                                                                   w12_bias=gate_up_bias,
                                                                   w3_bias=down_bias,
                                                                   permuted_weights=True,
                                                                   experts_min=0,
                                                                   experts_max=len(gate_up) - 1)

    def mxfp4_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                  down: list, gate_up_scale: list, down_scale: list, gate_up_bias: list, down_bias: list,
                  alpha: float, limit: float) -> torch.Tensor:
        # Unlike its siblings this one wants the expert numbers in int32, and only runs inside a compiled graph.
        return torch.ops.hpu.mixture_of_experts.bias_mxfp4_fused_weights(x,
                                                                         expert_ids.to(torch.int32),
                                                                         expert_weights.to(x.dtype),
                                                                         gate_up,
                                                                         down,
                                                                         gate_up_bias,
                                                                         down_bias,
                                                                         gate_up_scale,
                                                                         down_scale,
                                                                         block_size=MXFP4_GROUP,
                                                                         permuted_weights=True,
                                                                         experts_min=0,
                                                                         experts_max=len(gate_up) - 1,
                                                                         is_fp4=True,
                                                                         chunk_size=0,
                                                                         total_experts=0,
                                                                         alpha=alpha,
                                                                         limit=limit)

    def fp8_rows(self, table: torch.Tensor, rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return torch.ops.hpu.cast_from_fp8(table.index_select(0, rows), None, dtype)

    def fp8_linear(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
        quantized, scale = _dynamic_fp8(x)
        return torch.ops.hpu.fp8_gemm_v2(A=quantized,
                                         trans_A=False,
                                         B=weight,
                                         trans_B=True,
                                         D=None,
                                         out_dtype=x.dtype,
                                         A_scale_inv=scale,
                                         B_scale_inv=weight_scale,
                                         bias=None,
                                         accumulate=False)

    def moe_by_token(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor,
                     gate_up: torch.Tensor, down: torch.Tensor, activation: str,
                     gate_up_scale: torch.Tensor | None = None, down_scale: torch.Tensor | None = None) -> torch.Tensor:
        """The matrix engine is several times quicker with a row times a transposed matrix than with a matrix times a
        column. Matrices in FP8 stay as they are and get the data in pairs of FP8 numbers: from two tokens on that is
        quicker than BF16 (0.40 against 0.65 ms for 16 tokens of Qwen4-35B-A3B), and it is no less precise."""
        (tokens, top_k), (_, width, hidden) = expert_ids.shape, gate_up.shape
        chosen = expert_ids.to(torch.int32).flatten()

        def product(rows: torch.Tensor, table: torch.Tensor, matrices: tuple[int, int, int]) -> torch.Tensor:
            """rows is [n, in], and the matrices of the chosen experts are viewed as [n, out, in]."""
            if gate_up_scale is not None and tokens > 1:
                pair, scale = _fp8_pair(rows)
                parts = torch.ops.hpu.fp8_gemm_v2(A=pair,
                                                  trans_A=False,
                                                  B=table.index_select(0, chosen).view(matrices),
                                                  trans_B=True,
                                                  D=None,
                                                  out_dtype=torch.bfloat16,
                                                  A_scale_inv=None,
                                                  B_scale_inv=None,
                                                  bias=None,
                                                  accumulate=False).float()
                return (parts[:, 0] + parts[:, 1] / 16) * scale
            picked = table.index_select(0, chosen) if gate_up_scale is None else self.fp8_rows(table, chosen, x.dtype)
            return torch.matmul(rows.unsqueeze(1), swap(picked.view(matrices), 1, 2)).squeeze(1)

        inner = product(x, gate_up, (tokens, top_k * width, hidden)).reshape(-1, width)
        if gate_up_scale is not None:
            inner = (inner * gate_up_scale.index_select(0, chosen)).to(x.dtype)
        gate, up = inner.chunk(2, dim=-1)
        out = product(ACTIVATIONS[activation](gate) * up, down, (tokens * top_k, hidden, width // 2)).float()
        if down_scale is not None:
            out = out * down_scale.index_select(0, chosen)
        return (out.view(tokens, top_k, hidden) * expert_weights.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)

    def fp8_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                down: list, gate_up_scale: list, down_scale: list, activation: str) -> torch.Tensor:
        quantized, scale = _dynamic_fp8(x)
        return torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic(hidden_states=quantized,
                                                                          expert_routing_table=expert_ids.to(
                                                                              torch.int64),
                                                                          router_weights=expert_weights.to(x.dtype),
                                                                          w12=gate_up,
                                                                          w3=down,
                                                                          d_scale_hidden_states=scale,
                                                                          d_scale_w12=gate_up_scale,
                                                                          d_scale_w3=down_scale,
                                                                          permuted_weights=True,
                                                                          activation=activation,
                                                                          experts_min=0,
                                                                          experts_max=len(gate_up) - 1)
