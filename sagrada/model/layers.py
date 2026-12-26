"""Building blocks of a decoder layer.

Every module is built straight from the checkpoint and holds only this card's share of the weights. Forward methods
are static-shape: all sizes come from the shapes of the inputs, never from their contents.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sagrada.backend.distributed import TensorParallel
from sagrada.backend.kernels import (ACTIVATIONS, Kernels, attention_over_groups, block_attention, fp8_quantize,
                                     groups_for_decode, groups_for_prompt, mxfp4_decode, select_for_decode,
                                     select_for_prompt, swap)
from sagrada.model.checkpoint import CheckpointError
from sagrada.model.spec import MXFP4_GROUP, DeltaNetSpec, GroupIndexSpec, LatentSpec, ModelSpec, MoeSpec, NgramSpec
from sagrada.model.weights import WeightLoader, split_groups, split_range
from sagrada.ngrams import PIECE_BITS, PIECES, NgramHash


class RMSNorm(nn.Module):

    def __init__(self, loader: WeightLoader, kernels: Kernels, name: str, eps: float, zero_centered: bool = False):
        super().__init__()
        self.kernels = kernels
        self.eps = eps
        if zero_centered:
            # Stored as an offset from one. 1 + w needs more mantissa than BF16 has, so this norm stays in fp32.
            raw = loader.checkpoint.get(f"{loader.prefix}{name}.weight").float() + 1.0
            self.weight = loader.place(raw, torch.float32)
        else:
            self.weight = loader.full(f"{name}.weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kernels.rms_norm(x, self.weight, self.eps)


class StreamNorm(nn.Module):
    """RMS norm of each of several numbers of the size ``count`` side by side, stored as offsets from one."""

    def __init__(self, loader: WeightLoader, name: str, count: int, eps: float):
        super().__init__()
        self.eps = eps
        weight = loader.checkpoint.get(f"{loader.prefix}{name}.weight").float() + 1.0
        self.weight = loader.place(weight.view(count, -1), torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is [tokens, count * size] or [tokens, count, size]; returns the latter in fp32."""
        wide = x.reshape(-1, *self.weight.shape).float()
        return wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


# --- residual connections --------------------------------------------------------------------------------------------


class Residual(nn.Module):
    """The usual way around a block: its input is normalised and its output added."""

    def __init__(self, norm: RMSNorm):
        super().__init__()
        self.norm = norm

    def enter(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Input of the block, and what ``leave`` needs to know."""
        return self.norm(h), None

    def leave(self, h: torch.Tensor, out: torch.Tensor, gates: torch.Tensor | None) -> torch.Tensor:
        return h + out


class GatedResidual(nn.Module):
    """Qwen4's way: the hidden state is there several times (see StreamsSpec), side by side in the last dimension."""

    def __init__(self, loader: WeightLoader, spec: ModelSpec, name: str, injects: bool = True):
        super().__init__()
        self.count = spec.streams.count
        self.norm = StreamNorm(loader, f"{name}.hc_norm", self.count, spec.norm_eps)
        self.down = loader.full(f"{name}.input_mix_weight_down.weight")
        self.up = loader.full(f"{name}.input_mix_weight_up.weight")
        self.inject = loader.full(f"{name}.block_inject_weight.weight") if injects else None

    def enter(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.norm(h)
        flat = normed.flatten(1).to(h.dtype)
        mix = torch.sigmoid(F.linear(F.silu(F.linear(flat, self.down) / self.count), self.up))
        mixed = (mix.view_as(normed).float() * normed).mean(dim=1).to(h.dtype)
        if self.inject is None:
            return mixed, None
        return mixed, 2 * torch.sigmoid(F.linear(flat, self.inject) / self.count)

    def leave(self, h: torch.Tensor, out: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        return h + (out.unsqueeze(1) * gates.unsqueeze(2)).flatten(1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Without ``injects``, this stands behind the last layer."""
        return self.enter(h)[0]


# --- matrix products -------------------------------------------------------------------------------------------------


class Linear(nn.Module):
    """A matrix product over the last dimension, in BF16 or FP8. Holds a slice of the weight; knows nothing of TP."""

    def __init__(self, loader: WeightLoader, kernels: Kernels, matrix: torch.Tensor, fp8: bool):
        super().__init__()
        self.kernels = kernels
        self.fp8 = fp8
        if fp8:
            self.weight, self.scale = loader.quantized(matrix)
        else:
            self.weight = loader.place(matrix)
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp8:
            y = self.kernels.fp8_linear(x.reshape(-1, x.shape[-1]), self.weight, self.scale)
            y = y.view(*x.shape[:-1], -1)
        else:
            y = F.linear(x, self.weight)
        return y if self.bias is None else y + self.bias


def column_linear(loader: WeightLoader, kernels: Kernels, name: str, ranges: list[tuple[int, int]],
                  bias: bool = False, quantize: bool = True) -> Linear:
    """Output features are split: this card computes the rows in ``ranges``."""
    layer = Linear(loader, kernels, loader.linear_parts(name, ranges, dim=0),
                   fp8=quantize and loader.runs_in_fp8(loader.prefix + name))
    if bias:
        layer.bias = loader.bias_parts(name, ranges)
    return layer


class RowLinear(nn.Module):
    """Input features are split: every card adds its share of the output."""

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, name: str, in_features: int,
                 bias: bool = False):
        super().__init__()
        self.tp = tp
        self.linear = Linear(loader, kernels, loader.linear_parts(name, [loader.shard(in_features)], dim=1),
                             fp8=loader.runs_in_fp8(loader.prefix + name))
        self.bias = loader.full(f"{name}.bias") if bias else None

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This card's contribution, before the all-reduce. Only valid without a bias."""
        return self.linear(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tp.all_reduce(self.linear(x))
        return y if self.bias is None else y + self.bias


# --- attention -------------------------------------------------------------------------------------------------------


class Attention(nn.Module):

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str,
                 block_size: int, window: int | None = None):
        super().__init__()
        self.kernels = kernels
        # The fused merge has been seen to corrupt decoding past a sliding window, so windowed layers do without it.
        self.merge_kernels = kernels if window is None else kernels.plain()
        self.block_size = block_size
        self.head_dim = spec.head_dim
        self.gated = spec.gated_attention
        self.heads = spec.num_heads // tp.size
        self.kv_heads = max(1, spec.num_kv_heads // tp.size)
        if spec.num_kv_heads >= tp.size:
            kv_start = tp.rank * self.kv_heads
        else:  # fewer KV heads than cards: neighbouring cards hold a copy of the same head
            kv_start = tp.rank * spec.num_kv_heads // tp.size

        q_width = spec.head_dim * (2 if self.gated else 1)
        q_range = loader.shard(spec.num_heads * q_width)
        kv_range = (kv_start * spec.head_dim, (kv_start + self.kv_heads) * spec.head_dim)
        self.q_proj = column_linear(loader, kernels, f"{name}.q_proj", [q_range], spec.qkv_bias)
        self.k_proj = column_linear(loader, kernels, f"{name}.k_proj", [kv_range], spec.qkv_bias)
        self.v_proj = column_linear(loader, kernels, f"{name}.v_proj", [kv_range], spec.qkv_bias)
        self.o_proj = RowLinear(loader, kernels, tp, f"{name}.o_proj", spec.num_heads * spec.head_dim, spec.out_bias)
        self.q_norm = self.k_norm = None
        if spec.qk_norm:
            self.q_norm = RMSNorm(loader, kernels, f"{name}.q_norm", spec.norm_eps, spec.zero_centered_norm)
            self.k_norm = RMSNorm(loader, kernels, f"{name}.k_norm", spec.norm_eps, spec.zero_centered_norm)
        self.sinks = None
        if spec.attention_sinks:
            first = tp.rank * self.heads
            sinks = loader.checkpoint.get(f"{loader.prefix}{name}.sinks", 0, first, first + self.heads)
            self.sinks = loader.place(sinks)

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotary_dim = cos.shape[-1]
        if rotary_dim == self.head_dim:
            return self.kernels.rotary(x, cos, sin)
        return torch.cat((self.kernels.rotary(x[..., :rotary_dim], cos, sin), x[..., rotary_dim:]), dim=-1)

    def _project(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """h is [tokens, hidden]; returns q, k, v as [tokens, heads, head_dim] and the output gate."""
        tokens = h.shape[0]
        gate = None
        if self.gated:
            q, gate = self.q_proj(h).view(tokens, self.heads, 2 * self.head_dim).chunk(2, dim=-1)
        else:
            q = self.q_proj(h).view(tokens, self.heads, self.head_dim)
        k = self.k_proj(h).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(h).view(tokens, self.kv_heads, self.head_dim)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin), v, gate

    def _finish(self, out: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
        """out is [tokens, heads, head_dim]."""
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out.reshape(out.shape[0], self.heads * self.head_dim))

    def _blocks(self, cache: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        return cache.unflatten(0, (-1, self.block_size)).index_select(0, blocks)

    @staticmethod
    def _store(k_cache: torch.Tensor, v_cache: torch.Tensor, slots: torch.Tensor, real: torch.Tensor, k: torch.Tensor,
               v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes the keys and values of the tokens and returns them, with zeros for padding.

        Other sequences read the scratch block as padding, and masked is not the same as unseen: a NaN in there, left
        behind by one failed sequence, would reach them all.
        """
        real, slots = real.view(-1, 1, 1), slots.to(torch.int64)
        k, v = torch.where(real, k, 0.0), torch.where(real, v, 0.0)
        k_cache.index_copy_(0, slots, k)
        v_cache.index_copy_(0, slots, v)
        return k, v

    def prefill(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, k_cache: torch.Tensor,
                v_cache: torch.Tensor, slots: torch.Tensor, context: torch.Tensor | None, mask: torch.Tensor | None,
                lengths: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        """``real`` tells tokens from padding, one flag per row of h."""
        batch = lengths.shape[0]
        q, k, v, gate = self._project(h, cos, sin)
        k, v = self._store(k_cache, v_cache, slots, real, k, v)

        k = k.view(batch, -1, self.kv_heads, self.head_dim)
        v = v.view(batch, -1, self.kv_heads, self.head_dim)
        if context is not None:
            past_k = self._blocks(k_cache, context).view(batch, -1, self.kv_heads, self.head_dim)
            past_v = self._blocks(v_cache, context).view(batch, -1, self.kv_heads, self.head_dim)
            k, v = torch.cat((past_k, k), dim=1), torch.cat((past_v, v), dim=1)
        q = q.view(batch, -1, self.heads, self.head_dim)
        out = self.kernels.prompt_attention(swap(q, 1, 2), swap(k, 1, 2), swap(v, 1, 2), mask, lengths, self.sinks)
        return self._finish(swap(out, 1, 2).reshape(-1, self.heads, self.head_dim), gate)

    def decode(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, k_cache: torch.Tensor,
               v_cache: torch.Tensor, slots: torch.Tensor, real: torch.Tensor, blocks: torch.Tensor,
               bias: torch.Tensor, groups: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
        q, k, v, gate = self._project(h, cos, sin)
        self._store(k_cache, v_cache, slots, real, k, v)
        out = block_attention(self.merge_kernels, q, self._blocks(k_cache, blocks), self._blocks(v_cache, blocks),
                              bias, groups, mapping, self.sinks)
        return self._finish(out, gate)


class GroupIndex(nn.Module):
    """An entry for every few neighbouring tokens, and queries that say which of them matter (Qwen's sparse attention).

    The entry is the mean of the tokens' keys, normalised, with the position of the first one. In a decode step a group
    grows by one token at a time, so the sum of its keys so far is kept for every sequence, next to the rotary factors
    of its first token. Chunks of a prompt end at block borders, where no group is incomplete.
    """

    def __init__(self, loader: WeightLoader, kernels: Kernels, spec: ModelSpec, name: str, block_size: int):
        super().__init__()
        index: GroupIndexSpec = spec.group_index
        self.kernels, self.heads, self.dim, self.group = kernels, index.heads, index.dim, index.group
        self.rope_dim, self.budget = spec.rope.dim, index.budget
        self.per_block = block_size // index.group
        if self.rope_dim > self.dim:
            raise CheckpointError(f"an index of size {self.dim} has no room for {self.rope_dim} rotary dimensions")
        if block_size % index.group:
            raise CheckpointError(f"groups of {index.group} tokens do not fit into KV blocks of {block_size}")
        self.project = loader.place(loader.matrix(f"{loader.prefix}{name}.index_qk_proj"))
        self.query_norm = RMSNorm(loader, kernels, f"{name}.q_layernorm", spec.norm_eps, spec.zero_centered_norm)
        self.key_norm = RMSNorm(loader, kernels, f"{name}.k_layernorm", spec.norm_eps, spec.zero_centered_norm)

    @property
    def tail_width(self) -> int:
        """Numbers to keep of an incomplete group."""
        return self.dim + 2 * self.rope_dim

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x is [tokens, heads, dim]; cos and sin are [tokens, 1, rope_dim]."""
        if self.rope_dim == self.dim:
            return self.kernels.rotary(x, cos, sin)
        rope, plain = x.split((self.rope_dim, self.dim - self.rope_dim), dim=-1)
        return torch.cat((self.kernels.rotary(rope.contiguous(), cos, sin), plain), dim=-1)

    def _split(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries [tokens, heads, dim] and the key of every token, [tokens, dim] in fp32."""
        q, k = F.linear(h, self.project).split((self.heads * self.dim, self.dim), dim=-1)
        q = self.query_norm(q.reshape(-1, self.heads, self.dim))
        return self._rotate(q, cos, sin), k.float()

    def _entries(self, sums: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Entries [groups, dim] from the sum over the keys of each group."""
        keys = self.key_norm((sums / self.group).to(dtype).unsqueeze(1))
        return self._rotate(keys, cos, sin).squeeze(1)

    def prefill(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: torch.Tensor, tails: torch.Tensor,
                group_slots: torch.Tensor, rows: torch.Tensor, lengths: torch.Tensor, real: torch.Tensor):
        """Stores the entries of the chunk. Returns its queries [batch, tokens, heads, dim] and entries [batch, groups,
        dim]; those of incomplete groups are zero."""
        batch, group = lengths.shape[0], self.group
        q, keys = self._split(h, cos, sin)
        used = real.view(-1, group, 1)
        sums = torch.where(used, keys.view(-1, group, self.dim), 0.0).sum(dim=1)
        first_cos, first_sin = cos.view(-1, group, self.rope_dim)[:, :1], sin.view(-1, group, self.rope_dim)[:, :1]
        entries = torch.where(used[:, group - 1], self._entries(sums, first_cos, first_sin, h.dtype), 0.0)
        cache.index_copy_(0, group_slots.to(torch.int64), entries)

        # If the last group is complete, this keeps some other one, but the next token starts afresh.
        per_row = sums.shape[0] // batch
        columns = torch.arange(per_row, dtype=torch.int32, device=h.device).view(1, -1) * group
        begun = (columns < lengths.view(-1, 1)).to(torch.float32).sum(dim=1).to(torch.int32)
        last = torch.arange(batch, dtype=torch.int32, device=h.device) * per_row + begun - 1
        tail = torch.cat((sums, first_cos.squeeze(1).float(), first_sin.squeeze(1).float()), dim=-1)
        tails.index_copy_(0, rows.to(torch.int64), tail.index_select(0, last))
        return q.view(batch, -1, self.heads, self.dim), entries.view(batch, -1, self.dim)

    def decode(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: torch.Tensor, tails: torch.Tensor,
               slots: torch.Tensor, group_slots: torch.Tensor, rows: torch.Tensor, real: torch.Tensor,
               sources: torch.Tensor | None = None) -> torch.Tensor:
        """Adds one token per row to its group and returns its queries [batch, heads, dim]. For ``sources`` see
        lane_windows."""
        q, keys = self._split(h, cos, sin)
        fresh = torch.cat((keys, cos.squeeze(1).float(), sin.squeeze(1).float()), dim=-1)
        added = torch.cat((keys, torch.zeros_like(fresh[:, self.dim:])), dim=-1)
        starts = (slots % self.group == 0).view(-1, 1)
        if sources is None:
            tail = torch.where(starts, fresh, tails.index_select(0, rows) + added)
            tail = torch.where(real.view(-1, 1), tail, 0.0)
        else:
            tail, lanes = tails.index_select(0, sources), []
            for begins, first, more, used in zip(*(x.chunk(2) for x in (starts, fresh, added, real.view(-1, 1)))):
                tail = torch.where(used, torch.where(begins, first, tail + more), 0.0)
                lanes.append(tail)
            tail = torch.cat(lanes)
        tails.index_copy_(0, rows.to(torch.int64), tail)
        # What is stored for an incomplete group is wrong, but nobody looks at it before its last token arrives.
        sums, first_cos, first_sin = tail.split((self.dim, self.rope_dim, self.rope_dim), dim=-1)
        entries = self._entries(sums, first_cos.to(h.dtype).unsqueeze(1), first_sin.to(h.dtype).unsqueeze(1), h.dtype)
        entries, group_slots = torch.where(real.view(-1, 1), entries, 0.0), group_slots.to(torch.int64)
        if sources is None:
            cache.index_copy_(0, group_slots, entries)
        else:  # both tokens may belong to the same group, and the entry with the second one has to stay
            for slot, entry in zip(group_slots.chunk(2), entries.chunk(2)):
                cache.index_copy_(0, slot, entry)
        return q

    def gather(self, cache: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        return cache.unflatten(0, (-1, self.per_block)).index_select(0, blocks)


class IndexedAttention(Attention):
    """Attention that, in a long context, only sees the part its index has chosen."""

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str,
                 block_size: int):
        super().__init__(loader, kernels, tp, spec, name, block_size)
        self.index = GroupIndex(loader, kernels, spec, f"{name}.indexer", block_size)

    def prefill_indexed(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, k_cache: torch.Tensor,
                        v_cache: torch.Tensor, index_cache: torch.Tensor, tails: torch.Tensor, slots: torch.Tensor,
                        group_slots: torch.Tensor, context: torch.Tensor | None, mask: torch.Tensor | None,
                        rows: torch.Tensor, lengths: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        index, batch = self.index, lengths.shape[0]
        q, entries = index.prefill(h, cos, sin, index_cache, tails, group_slots, rows, lengths, real)
        if context is not None:
            past = index.gather(index_cache, context).view(batch, -1, index.dim)
            entries = torch.cat((past, entries), dim=1)
        if mask is not None and mask.dim() == 1:  # only the number of tokens in the context: see prefill_inputs
            wide, k, v, gate = self._project(h, cos, sin)
            self._store(k_cache, v_cache, slots, real, k, v)
            inside = torch.arange(index.per_block, dtype=torch.int32, device=h.device)
            places = torch.cat(((context.view(-1, 1) * index.per_block + inside).flatten(), group_slots))
            out = attention_over_groups(self.kernels, q[0], entries[0], wide, k_cache, v_cache, places, mask, lengths,
                                        index.budget // index.group, index.group)
            return self._finish(out, gate)
        if entries.shape[1] * index.group > index.budget:
            mask = groups_for_prompt(q, entries, mask, index.budget // index.group, index.group)
        return self.prefill(h, cos, sin, k_cache, v_cache, slots, context, mask, lengths, real)

    def decode_indexed(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, k_cache: torch.Tensor,
                       v_cache: torch.Tensor, index_cache: torch.Tensor, tails: torch.Tensor, slots: torch.Tensor,
                       group_slots: torch.Tensor, rows: torch.Tensor, real: torch.Tensor, blocks: torch.Tensor,
                       bias: torch.Tensor, groups: torch.Tensor, mapping: torch.Tensor,
                       sources: torch.Tensor | None = None) -> torch.Tensor:
        index = self.index
        q = index.decode(h, cos, sin, index_cache, tails, slots, group_slots, rows, real, sources)
        # Nothing is hidden from a sequence whose blocks fit into the budget. If one has more, the scheduler picks a bucket
        # that is larger than all rows together could need without: see Buckets.find_decode.
        if blocks.shape[0] > h.shape[0] * (index.budget // self.block_size):
            bias = groups_for_decode(q, index.gather(index_cache, blocks), bias, groups, mapping,
                                     index.budget // index.group, index.group)
        return self.decode(h, cos, sin, k_cache, v_cache, slots, real, blocks, bias, groups, mapping)


# --- latent attention ------------------------------------------------------------------------------------------------


def _halves(dim: int, rotary: int) -> torch.Tensor:
    """Order of rows that turns "every two neighbours are a pair" into "first half and second half are the pairs".

    The first is how these checkpoints apply the rotary embedding to the first ``rotary`` of ``dim`` numbers, the second
    what the kernels do. Reordering the rows of the matrices once saves reordering their products in every step.
    """
    return torch.cat((torch.arange(0, rotary, 2), torch.arange(1, rotary, 2), torch.arange(rotary, dim)))


class LatentAttention(nn.Module):
    """Multi-head latent attention (GLM-5, DeepSeek).

    One compressed vector per token stands for the keys and values of all heads, and only that goes into the cache. A
    prompt unpacks the vectors into ordinary keys and values, which suits the fused kernel. A decode step does it the
    other way round: it moves each query into the space of the compressed vectors, so nothing has to be unpacked. Both
    compute the same.

    Every card needs the vectors of all tokens, so the cache is not split; the heads are.
    """

    NORM_EPS = 1e-6  # of the norms in here, whatever the configuration says about the others

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str,
                 block_size: int, selects: bool):
        super().__init__()
        latent: LatentSpec = spec.latent
        self.kernels, self.block_size = kernels, block_size
        self.heads = spec.num_heads // tp.size
        self.rank, self.plain_dim, self.rope_dim = latent.kv_rank, latent.plain_dim, latent.rope_dim
        self.value_dim, self.scale = latent.value_dim, (latent.plain_dim + latent.rope_dim)**-0.5
        first = tp.rank * self.heads
        bias = spec.qkv_bias

        self.q_down = column_linear(loader, kernels, f"{name}.q_a_proj", [(0, latent.query_rank)], bias)
        self.q_norm = RMSNorm(loader, kernels, f"{name}.q_a_layernorm", self.NORM_EPS)
        width, pairs = latent.plain_dim + latent.rope_dim, latent.plain_dim + _halves(latent.rope_dim, latent.rope_dim)
        order = torch.cat((torch.arange(latent.plain_dim), pairs))
        self.q_up = self._reordered(loader, kernels, f"{name}.q_b_proj", first * width, self.heads, order)
        order = torch.cat((torch.arange(self.rank), self.rank + _halves(self.rope_dim, self.rope_dim)))
        self.kv_down = self._reordered(loader, kernels, f"{name}.kv_a_proj_with_mqa", 0, 1, order, bias)
        self.kv_norm = RMSNorm(loader, kernels, f"{name}.kv_a_layernorm", self.NORM_EPS)
        # Used in both directions, and small. Stays in the plain precision, also if the checkpoint has it in FP8.
        width = self.plain_dim + self.value_dim
        self.unpack = loader.place(loader.linear_parts(f"{name}.kv_b_proj", [(first * width, (first + self.heads)
                                                                              * width)], dim=0))
        self.o_proj = RowLinear(loader, kernels, tp, f"{name}.o_proj", spec.num_heads * self.value_dim, spec.out_bias)
        self.index = ContextIndex(loader, kernels, spec, f"{name}.indexer") if selects else None
        self.visible = latent.index_top_k

    @staticmethod
    def _reordered(loader: WeightLoader, kernels: Kernels, name: str, start: int, groups: int, order: torch.Tensor,
                   bias: bool = False) -> Linear:
        """Matrix rows from ``start`` on, with the rows of every group in the given order."""
        size = order.shape[0]
        rows = (torch.arange(groups).view(-1, 1) * size + order).flatten()
        matrix = loader.linear_parts(name, [(start, start + groups * size)], dim=0)
        layer = Linear(loader, kernels, matrix.index_select(0, rows), loader.runs_in_fp8(loader.prefix + name))
        if bias:
            full = loader.checkpoint.get(f"{loader.prefix}{name}.bias", 0, start, start + groups * size)
            layer.bias = loader.place(full.index_select(0, rows))
        return layer

    def _project(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """h is [tokens, hidden]. Returns the packed queries, both parts of the queries, and the compressed vectors."""
        packed = self.q_norm(self.q_down(h))
        plain, rope = self.q_up(packed).view(-1, self.heads, self.plain_dim + self.rope_dim).split(
            (self.plain_dim, self.rope_dim), dim=-1)
        latent, position = self.kv_down(h).split((self.rank, self.rope_dim), dim=-1)
        position = self.kernels.rotary(position.unsqueeze(1), cos, sin).squeeze(1)
        return packed, plain, self.kernels.rotary(rope, cos, sin), torch.cat((self.kv_norm(latent), position), dim=-1)

    @staticmethod
    def store(cache: torch.Tensor, slots: torch.Tensor, real: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """See Attention._store."""
        x = torch.where(real.view(-1, 1), x, 0.0)
        cache.index_copy_(0, slots.to(torch.int64), x)
        return x

    def _gather(self, cache: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        return cache.unflatten(0, (-1, self.block_size)).index_select(0, blocks)

    def _with_context(self, cache: torch.Tensor, context: torch.Tensor | None, x: torch.Tensor,
                      batch: int) -> torch.Tensor:
        x = x.view(batch, -1, x.shape[-1])
        if context is None:
            return x
        return torch.cat((self._gather(cache, context).view(batch, -1, x.shape[-1]), x), dim=1)

    def prefill(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: torch.Tensor,
                index_cache: torch.Tensor | None, slots: torch.Tensor, context: torch.Tensor | None,
                mask: torch.Tensor | None, lengths: torch.Tensor,
                real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Also returns the mask, which the layers without an index take over from the last one that has one."""
        batch = lengths.shape[0]
        packed, plain, rope, latent = self._project(h, cos, sin)
        latent = self._with_context(cache, context, self.store(cache, slots, real, latent), batch)
        total = latent.shape[1]
        if self.index is not None:
            keys = self.store(index_cache, slots, real, self.index.keys(h, cos, sin))
            if total > self.visible:
                q, weights = self.index.queries(h, packed, cos, sin)
                mask = select_for_prompt(q.view(batch, -1, *q.shape[1:]), weights.view(batch, -1, weights.shape[-1]),
                                         self._with_context(index_cache, context, keys, batch), mask, self.visible)

        unpacked = F.linear(latent[..., :self.rank], self.unpack).view(batch, total, self.heads, -1)
        keys, values = unpacked.split((self.plain_dim, self.value_dim), dim=-1)
        position = latent[..., self.rank:].unsqueeze(2).expand(-1, -1, self.heads, -1)
        q = torch.cat((plain, rope), dim=-1).view(batch, -1, self.heads, self.plain_dim + self.rope_dim)
        out = self.kernels.prompt_attention(swap(q, 1, 2), swap(torch.cat((keys, position), dim=-1), 1, 2),
                                            swap(values, 1, 2), mask, lengths)
        return self.o_proj(swap(out, 1, 2).reshape(-1, self.heads * self.value_dim)), mask

    def decode(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: torch.Tensor,
               index_cache: torch.Tensor | None, slots: torch.Tensor, real: torch.Tensor, blocks: torch.Tensor,
               bias: torch.Tensor, groups: torch.Tensor, mapping: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed, plain, rope, latent = self._project(h, cos, sin)
        self.store(cache, slots, real, latent)
        if self.index is not None:
            self.store(index_cache, slots, real, self.index.keys(h, cos, sin))
            if blocks.shape[0] * self.block_size > self.visible:
                q, weights = self.index.queries(h, packed, cos, sin)
                bias = select_for_decode(q, weights, self._gather(index_cache, blocks), bias, groups, mapping,
                                         self.visible)

        unpack = self.unpack.view(self.heads, self.plain_dim + self.value_dim, self.rank)
        moved = swap(torch.matmul(swap(plain, 0, 1), unpack[:, :self.plain_dim]), 0, 1)
        context = self._gather(cache, blocks).unsqueeze(2)
        out = block_attention(self.kernels, torch.cat((moved, rope), dim=-1), context, context[..., :self.rank], bias,
                              groups, mapping, scale=self.scale)
        out = torch.matmul(swap(out, 0, 1), swap(unpack[:, self.plain_dim:], 1, 2))
        return self.o_proj(swap(out, 0, 1).reshape(-1, self.heads * self.value_dim)), bias


class ContextIndex(nn.Module):
    """Finds the tokens of the context that matter for a query: a small attention of its own, without values
    (DeepSeek sparse attention). See select_for_prompt for what becomes of its scores."""

    NORM_EPS = 1e-6

    def __init__(self, loader: WeightLoader, kernels: Kernels, spec: ModelSpec, name: str):
        super().__init__()
        latent: LatentSpec = spec.latent
        self.kernels, self.heads, self.dim, self.rope_dim = kernels, latent.index_heads, latent.index_dim, latent.rope_dim
        if self.rope_dim > self.dim:
            raise CheckpointError(f"an index of size {self.dim} has no room for {self.rope_dim} rotary dimensions")
        order = _halves(self.dim, self.rope_dim)
        reordered = LatentAttention._reordered
        self.query = reordered(loader, kernels, f"{name}.wq_b", 0, self.heads, order)
        self.key = reordered(loader, kernels, f"{name}.wk", 0, 1, order)
        norm = f"{loader.prefix}{name}.k_norm"
        self.norm_weight = loader.place(loader.checkpoint.get(f"{norm}.weight").index_select(0, order), torch.float32)
        self.norm_bias = loader.place(loader.checkpoint.get(f"{norm}.bias").index_select(0, order), torch.float32)
        self.head_weights = loader.place(loader.matrix(f"{loader.prefix}{name}.weights_proj"))
        self.factor = (self.dim * self.heads)**-0.5

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rope, plain = x.split((self.rope_dim, self.dim - self.rope_dim), dim=-1)
        return torch.cat((self.kernels.rotary(rope.contiguous(), cos, sin), plain), dim=-1)

    def keys(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        wide = self.key(h).float()
        wide = wide - wide.mean(dim=-1, keepdim=True)
        wide = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.NORM_EPS)
        return self._rotate((wide * self.norm_weight + self.norm_bias).to(h.dtype).unsqueeze(1), cos, sin).squeeze(1)

    def queries(self, h: torch.Tensor, packed: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Queries [tokens, heads, dim] and the weight of every head [tokens, heads]."""
        q = self._rotate(self.query(packed).view(-1, self.heads, self.dim), cos, sin)
        return q, F.linear(h.float(), self.head_weights.float()) * self.factor


# --- recurrent states ------------------------------------------------------------------------------------------------


def load_states(pool: torch.Tensor, rows: torch.Tensor, resume: torch.Tensor) -> torch.Tensor:
    """Saved states of the rows that continue, zeros for new sequences and padding. A product with 0 would not do: it
    lets a NaN through, and one failed sequence would then spoil every later one that gets its row."""
    return torch.where(resume.view(-1, *(1 for _ in pool.shape[1:])), pool.index_select(0, rows), 0.0)


def lane_windows(pool: torch.Tensor, rows: torch.Tensor, real: torch.Tensor, fresh: torch.Tensor,
                 sources: torch.Tensor | None) -> torch.Tensor:
    """The last inputs of a convolution, [batch, reach + 1, width], from those kept in ``pool`` and the new one of every
    row, [batch, 1, width].

    With drafted tokens a sequence has two rows, one in the first half of the batch and one in the second, for a token
    and the draft of the next one. ``sources`` then has the rows of the pool that the first ones continue from. The
    second ones continue from the first. Both results are kept, because only later it turns out which one is needed.
    """
    if sources is None:
        return torch.cat((load_states(pool, rows, real), fresh), dim=1)
    window = torch.cat((load_states(pool, sources, real.chunk(2)[0]), *fresh.chunk(2)), dim=1)
    return torch.cat((window[:, :-1], window[:, 1:]))


def last_inputs(x: torch.Tensor, lengths: torch.Tensor, count: int) -> torch.Tensor:
    """The last ``count`` inputs of every row. x is [batch, count + tokens, dim]: as many of the previous chunk, then
    those of this one, of which ``lengths`` are real."""
    batch, total = x.shape[:2]
    starts = torch.arange(batch, dtype=torch.int32, device=x.device) * total + lengths
    inside = torch.arange(count, dtype=torch.int32, device=x.device)
    return x.flatten(0, 1).index_select(0, (starts.view(-1, 1) + inside).flatten()).view(batch, count, -1)


class DeltaNet(nn.Module):
    """Gated DeltaNet: linear attention with a fixed-size recurrent state per sequence.

    The state S (one key_dim x value_dim matrix per head) is an associative memory. Token t decays it, corrects what
    it currently returns for key k_t towards value v_t, then reads it with q_t:

        S <- exp(g_t) S
        S <- S + k_t (beta_t (v_t - S' k_t))'
        o_t = S' q_t

    Decoding applies this rule once per step. Prefill evaluates a whole chunk of tokens in closed form: the
    corrections inside a chunk depend on each other through a unit lower-triangular system, so inverting that system
    replaces the token-by-token loop, and only the chunks themselves stay sequential.
    """

    MAX_CHUNK = 64

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str,
                 block_size: int):
        super().__init__()
        net: DeltaNetSpec = spec.deltanet
        self.kernels = kernels
        self.key_heads = net.num_key_heads // tp.size
        self.value_heads = net.num_value_heads // tp.size
        self.key_dim, self.value_dim, self.conv_kernel = net.key_dim, net.value_dim, net.conv_kernel
        self.eps, self.gate = spec.norm_eps, ACTIVATIONS[net.gate]
        self.chunk = min(self.MAX_CHUNK, block_size)

        keys, values = net.num_key_heads * net.key_dim, net.num_value_heads * net.value_dim
        k0, k1 = loader.shard(keys)
        v0, v1 = loader.shard(values)
        mixed = [(k0, k1), (keys + k0, keys + k1), (2 * keys + v0, 2 * keys + v1)]
        self.split_sizes = [k1 - k0, k1 - k0, v1 - v0]
        self.in_proj_qkv = column_linear(loader, kernels, f"{name}.in_proj_qkv", mixed)
        self.in_proj_z = column_linear(loader, kernels, f"{name}.in_proj_z", [(v0, v1)])
        head_range = loader.shard(net.num_value_heads)
        self.in_proj_a = column_linear(loader, kernels, f"{name}.in_proj_a", [head_range], quantize=False)
        self.in_proj_b = column_linear(loader, kernels, f"{name}.in_proj_b", [head_range], quantize=False)
        conv = loader.linear_parts(f"{name}.conv1d", mixed, dim=0)
        self.conv_weight = loader.place(conv.reshape(conv.shape[0], self.conv_kernel))
        raw = f"{loader.prefix}{name}"
        decay = loader.checkpoint.get(f"{raw}.A_log", 0, *head_range).float().exp()
        self.decay = loader.place(decay, torch.float32)
        self.dt_bias = loader.place(loader.checkpoint.get(f"{raw}.dt_bias", 0, *head_range), torch.float32)
        self.norm_weight = loader.full(f"{name}.norm.weight")
        self.out_proj = RowLinear(loader, kernels, tp, f"{name}.out_proj", values)
        self._register_inverse_indices(loader.device)

    @property
    def conv_shape(self) -> tuple[int, int]:
        """The channels come last: the vector engine works along the last dimension, and one of 3 or 4 leaves it idle."""
        return self.conv_kernel - 1, sum(self.split_sizes)

    @property
    def state_shape(self) -> tuple[int, int, int]:
        return self.value_heads, self.key_dim, self.value_dim

    # --- shared pieces ---------------------------------------------------------------------------------------

    def _inputs(self, h: torch.Tensor, mixed: torch.Tensor):
        """h and the convolved projections are [batch, tokens, ...]; everything returned is fp32, heads first."""
        batch, tokens, _ = h.shape
        ratio = self.value_heads // self.key_heads
        q, k, v = mixed.split(self.split_sizes, dim=-1)

        def heads(x: torch.Tensor, count: int, dim: int) -> torch.Tensor:
            return swap(x.reshape(batch, tokens, count, dim), 1, 2).float()

        q, k = heads(q, self.key_heads, self.key_dim), heads(k, self.key_heads, self.key_dim)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        if ratio > 1:
            q, k = q.repeat_interleave(ratio, dim=1), k.repeat_interleave(ratio, dim=1)
        q = q * self.key_dim**-0.5
        v = heads(v, self.value_heads, self.value_dim)
        beta = swap(torch.sigmoid(self.in_proj_b(h).float()), 1, 2)
        log_decay = -self.decay.view(-1, 1) * swap(F.softplus(self.in_proj_a(h).float() + self.dt_bias), 1, 2)
        return q, k, v, beta, log_decay

    def _output(self, out: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """out is [batch, heads, tokens, value_dim] in fp32."""
        batch, tokens, _ = h.shape
        out = swap(out, 1, 2).to(h.dtype).reshape(batch * tokens, self.value_heads, self.value_dim)
        gate = self.in_proj_z(h).view(batch * tokens, self.value_heads, self.value_dim)
        out = self.kernels.rms_norm(out, self.norm_weight, self.eps) * self.gate(gate.float())
        return self.out_proj(out.to(h.dtype).reshape(batch, tokens, self.value_heads * self.value_dim))

    # --- prefill ---------------------------------------------------------------------------------------------

    def _register_inverse_indices(self, device: torch.device) -> None:
        """Flat positions of the off-diagonal blocks used at every doubling step of the triangular inverse."""
        n, size, self.inverse_steps = self.chunk, 1, 0
        while size < n:
            pair = torch.arange(n // (2 * size)).view(-1, 1, 1) * 2 * size
            rows = pair + size + torch.arange(size).view(1, -1, 1)
            cols = pair + torch.arange(size).view(1, 1, -1)
            self.register_buffer(f"inverse_index_{self.inverse_steps}",
                                 (rows * n + cols).flatten().to(torch.int32).to(device), persistent=False)
            size *= 2
            self.inverse_steps += 1

    def _unit_lower_inverse(self, system: torch.Tensor) -> torch.Tensor:
        """Inverse of the unit lower-triangular matrices in the last two dimensions.

        Works on diagonal blocks of doubling size, using inv([[A, 0], [C, D]]) = [[A', 0], [-D' C A', D']]. All
        intermediates are entries of actual inverses, so this is as stable as substitution. The obvious
        alternative, a truncated power series, overflows on runs of identical tokens.

        No tensor in here has more than five dimensions: the graph compiler (1.24.1) refuses the fused operator for
        experts if there is one anywhere in its graph ("ndim is currently not supported for MOE").
        """
        n, count = self.chunk, math.prod(system.shape[:-2])
        flat = system.reshape(count, n * n)
        inverse = torch.ones(count, n, 1, 1, dtype=system.dtype, device=system.device)
        size = 1
        for step in range(self.inverse_steps):
            pairs = n // (2 * size)
            corner = flat.index_select(1, getattr(self, f"inverse_index_{step}")).view(count, pairs, size, size)
            pair = inverse.view(count, pairs, 2, size, size)
            upper, lower = pair.select(2, 0), pair.select(2, 1)
            corner = -torch.matmul(torch.matmul(lower, corner), upper)
            top = torch.cat((upper, torch.zeros_like(upper)), dim=-1)
            inverse = torch.cat((top, torch.cat((corner, lower), dim=-1)), dim=-2)
            size *= 2
        return inverse.view(system.shape)

    def prefill(self, h: torch.Tensor, conv_pool: torch.Tensor, state_pool: torch.Tensor, state_rows: torch.Tensor,
                resume: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """h is [batch * tokens, hidden]. ``resume`` is true for rows that continue from their saved state."""
        batch = lengths.shape[0]
        h = h.view(batch, -1, h.shape[-1])
        tokens, tail = h.shape[1], self.conv_kernel - 1
        columns = torch.arange(tokens, dtype=torch.int32, device=h.device)
        valid = columns.view(1, 1, -1) < lengths.view(-1, 1, 1)
        write_rows = state_rows.to(torch.int64)

        # Causal depthwise convolution, seeded with the last inputs of the previous chunk. Summed in fp32: the result
        # feeds the recurrent state, where rounding errors stay.
        history = load_states(conv_pool, state_rows, resume)
        mixed = torch.cat((history, self.in_proj_qkv(h)), dim=1)
        conv_pool.index_copy_(0, write_rows, last_inputs(mixed, lengths, tail))
        weight = self.conv_weight.float()  # enough to make the products fp32, without a copy of all the inputs
        convolved = mixed[:, :tokens] * weight[:, 0]
        for lag in range(1, self.conv_kernel):
            convolved = convolved + mixed[:, lag:lag + tokens] * weight[:, lag]
        q, k, v, beta, log_decay = self._inputs(h, F.silu(convolved))

        # Padding must leave the state untouched: no decay and no write.
        beta, log_decay = beta * valid, log_decay * valid

        n, chunks = self.chunk, tokens // self.chunk

        def chunked(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(batch, self.value_heads, chunks, n, *x.shape[3:])

        q, k, v, beta, log_decay = (chunked(x) for x in (q, k, v, beta, log_decay))
        cumulative = log_decay.cumsum(dim=-1)
        lower = torch.ones(n, n, dtype=torch.bool, device=h.device).tril()
        between = (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)).masked_fill(~lower, float("-inf")).exp()
        k_t = swap(k, -1, -2)
        k_beta, v_beta = k * beta.unsqueeze(-1), v * beta.unsqueeze(-1)
        solve = self._unit_lower_inverse(torch.matmul(k_beta, k_t) * between)
        since_start = cumulative.exp().unsqueeze(-1)
        fresh = torch.matmul(solve, v_beta)
        recalled = torch.matmul(solve, k_beta * since_start)
        inside = torch.matmul(q, k_t) * between
        q_start = q * since_start
        k_end = swap(k * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1), -1, -2)
        chunk_decay = cumulative[..., -1].exp().view(batch, self.value_heads, chunks, 1, 1)

        state = load_states(state_pool, state_rows, resume)
        outputs = []
        for index in range(chunks):
            update = fresh[:, :, index] - torch.matmul(recalled[:, :, index], state)
            outputs.append(torch.matmul(q_start[:, :, index], state) + torch.matmul(inside[:, :, index], update))
            state = state * chunk_decay[:, :, index] + torch.matmul(k_end[:, :, index], update)
        state_pool.index_copy_(0, write_rows, state)
        return self._output(torch.cat(outputs, dim=2), h).view(batch * tokens, -1)

    # --- decode ----------------------------------------------------------------------------------------------

    def decode(self, h: torch.Tensor, conv_pool: torch.Tensor, state_pool: torch.Tensor, state_rows: torch.Tensor,
               real: torch.Tensor, sources: torch.Tensor | None = None) -> torch.Tensor:
        """h is [batch, hidden], one token per row. For ``sources`` see lane_windows."""
        h, write_rows = h.unsqueeze(1), state_rows.to(torch.int64)
        window = lane_windows(conv_pool, state_rows, real, self.in_proj_qkv(h), sources)
        conv_pool.index_copy_(0, write_rows, window[:, 1:])
        convolved = (window * swap(self.conv_weight.float(), 0, 1)).sum(dim=1, keepdim=True)
        q, k, v, beta, log_decay = self._inputs(h, F.silu(convolved))  # one token: [batch, heads, 1, dim]

        def advance(state: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, log_decay: torch.Tensor):
            state = state * log_decay.exp().unsqueeze(-1)
            update = (v - torch.matmul(k, state)) * beta.unsqueeze(-1)
            return state + torch.matmul(swap(k, -1, -2), update)

        if sources is None:
            state = advance(load_states(state_pool, state_rows, real), k, v, beta, log_decay)
        else:
            state, lanes = load_states(state_pool, sources, real.chunk(2)[0]), []
            for inputs in zip(*(x.chunk(2) for x in (k, v, beta, log_decay))):
                state = advance(state, *inputs)
                lanes.append(state)
            state = torch.cat(lanes)
        state_pool.index_copy_(0, write_rows, state)
        return self._output(torch.matmul(q, state), h).squeeze(1)


# --- n-gram tables ---------------------------------------------------------------------------------------------------


def hash_tables(hashing: NgramHash, first: int, last: int) -> tuple[torch.Tensor, ...]:
    """What finish_hash needs for the heads from ``first`` to ``last``, on the host."""
    own, rest = hashing.tables()
    values, heads = 2**PIECE_BITS, last - first
    side = torch.arange(values, dtype=torch.int32)
    exclusive_or = (side.view(-1, 1) ^ side).flatten()
    order_of = torch.arange(first, last, dtype=torch.int32) // hashing.spec.heads_per_order
    starts = torch.arange(heads * PIECES, dtype=torch.int32).view(heads, PIECES) * values
    return (torch.from_numpy(own), exclusive_or, order_of, torch.from_numpy(rest[first:last]).flatten(), starts,
            torch.tensor(hashing.sizes[first:last], dtype=torch.int32))


def finish_hash(ids: torch.Tensor, before: torch.Tensor, own: torch.Tensor, exclusive_or: torch.Tensor,
                order_of: torch.Tensor, rest: torch.Tensor, rest_starts: torch.Tensor,
                sizes: torch.Tensor) -> torch.Tensor:
    """Rows [tokens, heads] of the n-gram tables for the tokens ``ids`` ([tokens]).

    ``before`` ([tokens, orders, PIECES]) is what the host knows, see NgramHash.before. Nothing in here needs more than
    32 bits, and nothing but looking up, adding and comparing, so there is little a graph compiler can get wrong.
    """
    index = own.index_select(0, ids).unsqueeze(1) * 2**PIECE_BITS + before
    mixed = exclusive_or.index_select(0, index.flatten()).view(before.shape)
    places = mixed.index_select(1, order_of) + rest_starts
    parts = rest.index_select(0, places.flatten()).view(places.shape)
    total = parts[..., 0]
    for piece in range(1, PIECES):
        total = total + parts[..., piece]
    for factor in (4, 2, 1):  # the sum of seven rests is less than seven times the divisor
        limit = sizes * factor
        total = total - (total >= limit).to(torch.int32) * limit
    return total


class NgramLayer(nn.Module):
    """Adds learned vectors for the last few tokens to every copy of the hidden state (Qwen4's per-layer embedding).

    The host knows all tokens of a prompt and sends the rows to look up. In a decode step it may not know the newest
    token yet. It then sends its part of the hash, and the card does the rest, see :mod:`sagrada.ngrams`.
    """

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str):
        super().__init__()
        ngrams: NgramSpec = spec.ngrams
        self.kernels, self.tp, self.hidden = kernels, tp, spec.hidden_size
        self.width = spec.streams.count * spec.hidden_size
        self.dilation, self.reach = ngrams.order, ngrams.conv_reach
        index = ngrams.layers.index(int(name.split(".")[1]))
        hashing = NgramHash.create(ngrams, spec.vocab_size, index)
        self._compare_hash(loader, f"{loader.prefix}{name}.ple_embedding", hashing)
        first, last = loader.shard(ngrams.heads)
        self.columns = (index * ngrams.heads + first, index * ngrams.heads + last)  # in what the host sends
        self.index = index
        self.scales, tables = [], []
        for table, scale in self._tables(loader, f"{loader.prefix}{name}.ple_embedding.ngram_embedding", hashing.sizes,
                                         first, last):
            tables.append(table)
            self.scales.append(scale)
        self.tables = nn.ParameterList(tables)

        columns = loader.shard(ngrams.dim)
        self.project = loader.place(torch.cat([loader.matrix(f"{loader.prefix}{name}.{part}_proj", 1, *columns)
                                               for part in ("key", "value")]))
        self.norm_key, self.norm_query, self.norm_conv = (
            StreamNorm(loader, f"{name}.norm_{part}", spec.streams.count, spec.norm_eps)
            for part in ("key", "query", "conv"))
        conv = loader.checkpoint.get(f"{loader.prefix}{name}.conv1d.weight")
        self.conv_weight = loader.place(conv.reshape(self.width, ngrams.conv_kernel))
        self.hash_tables = []
        for number, table in enumerate(hash_tables(hashing, first, last)):
            self.register_buffer(f"hash_table_{number}", table.to(loader.device), persistent=False)
            self.hash_tables.append(f"hash_table_{number}")

    @staticmethod
    def _compare_hash(loader: WeightLoader, name: str, hashing: NgramHash) -> None:
        offsets = [sum(hashing.sizes[:head]) for head in range(len(hashing.sizes))]
        for key, expected in (("layer_multipliers", hashing.multipliers), ("ngram_heads_vocab_sizes", hashing.sizes),
                              ("ngram_heads_offsets", offsets)):
            if loader.checkpoint.has(f"{name}.{key}"):
                found = loader.checkpoint.get(f"{name}.{key}").tolist()
                if found != list(expected):
                    raise CheckpointError(f"{name}.{key} is {found}, but the configuration leads to {list(expected)}")

    @staticmethod
    def _tables(loader: WeightLoader, name: str, sizes: tuple[int, ...], first: int, last: int):
        """Yields the table of every head from ``first`` to ``last``, and what to multiply its entries by.

        All tables of a model together have too many entries for the card to address in one tensor. The checkpoint has
        them one below the other, cut into pieces of its own.
        """
        checkpoint, pieces, start = loader.checkpoint, [], 0
        while checkpoint.has(f"{name}.shard_{len(pieces)}.weight"):
            pieces.append(f"{name}.shard_{len(pieces)}.weight")
        ranges = []
        for piece in pieces or [f"{name}.weight"]:
            ranges.append((piece, start, start + checkpoint.shape(piece)[0]))
            start = ranges[-1][2]
        if start < sum(sizes):
            raise CheckpointError(f"{name} has {start} rows, but {sum(sizes)} are needed")
        stored = checkpoint.get(f"{name}.weight_scale").float().item() if checkpoint.has(f"{name}.weight_scale") else 1.0
        for head in range(first, last):
            begin, end = sum(sizes[:head]), sum(sizes[:head + 1])
            table = torch.cat([checkpoint.get(piece, 0, max(begin, low) - low, min(end, high) - low)
                               for piece, low, high in ranges if low < end and high > begin])
            scale = stored
            if table.dtype != torch.float8_e4m3fn and loader.precision == "fp8":
                table, factor = fp8_quantize(table.flatten())
                table, scale = table.view(end - begin, -1), scale * factor.item()
            yield loader.place(table, table.dtype if table.dtype == torch.float8_e4m3fn else None), scale

    @property
    def conv_shape(self) -> tuple[int, int]:
        return self.reach, self.width

    def _gated(self, h: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the vectors in ``rows`` ([tokens, heads]) have to say to every copy of the hidden state, and the input
        of the convolution. Both are [tokens, width], the first one in fp32."""
        vectors = []
        for head, (table, scale) in enumerate(zip(self.tables, self.scales)):
            if table.dtype == torch.float8_e4m3fn:
                vectors.append((self.kernels.fp8_rows(table, rows[:, head], h.dtype).float() * scale).to(h.dtype))
            else:
                vectors.append(table.index_select(0, rows[:, head]))
        projected = self.tp.all_reduce(F.linear(torch.cat(vectors, dim=-1), self.project))
        key, value = projected.split((self.width, self.hidden), dim=-1)
        gate = (self.norm_key(key) * self.norm_query(h)).sum(dim=-1, keepdim=True) * self.hidden**-0.5
        gate = torch.sign(gate) * torch.sqrt(gate.abs().clamp_min(1e-6))
        gated = torch.sigmoid(gate) * value.float().unsqueeze(1)
        return gated.flatten(1), self.norm_conv(gated).flatten(1).to(h.dtype)

    def prefill(self, h: torch.Tensor, rows: torch.Tensor, pool: torch.Tensor, state_rows: torch.Tensor,
                resume: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """h is [batch * tokens, width]; ``rows`` is what the host sent for all n-gram layers and heads."""
        batch = lengths.shape[0]
        gated, inputs = self._gated(h, rows[:, slice(*self.columns)])
        inputs = inputs.view(batch, -1, self.width)
        tokens = inputs.shape[1]
        inputs = torch.cat((load_states(pool, state_rows, resume), inputs), dim=1)
        pool.index_copy_(0, state_rows.to(torch.int64), last_inputs(inputs, lengths, self.reach))
        weight = self.conv_weight.float()
        mixed = inputs[:, :tokens] * weight[:, 0]
        for tap in range(1, weight.shape[1]):
            mixed = mixed + inputs[:, tap * self.dilation:tap * self.dilation + tokens] * weight[:, tap]
        return h + (gated + F.silu(mixed).flatten(0, 1)).to(h.dtype)

    def decode(self, h: torch.Tensor, ids: torch.Tensor, before: torch.Tensor, pool: torch.Tensor,
               state_rows: torch.Tensor, real: torch.Tensor, sources: torch.Tensor | None = None) -> torch.Tensor:
        """h is [batch, width], one token per row; ``before`` is [batch, n-gram layers, orders, PIECES]. For ``sources``
        see lane_windows."""
        rows = finish_hash(ids, before[:, self.index], *(getattr(self, name) for name in self.hash_tables))
        gated, fresh = self._gated(h, rows)
        inputs = lane_windows(pool, state_rows, real, fresh.unsqueeze(1), sources)
        pool.index_copy_(0, state_rows.to(torch.int64), inputs[:, 1:])
        weight = self.conv_weight.float()
        mixed = inputs[:, 0] * weight[:, 0]
        for tap in range(1, weight.shape[1]):
            mixed = mixed + inputs[:, tap * self.dilation] * weight[:, tap]
        return h + (gated + F.silu(mixed)).to(h.dtype)


# --- feed-forward ----------------------------------------------------------------------------------------------------


class MLP(nn.Module):

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, name: str, intermediate: int,
                 activation: str, bias: bool = False):
        super().__init__()
        rows = [loader.shard(intermediate)]
        self.act = ACTIVATIONS[activation]
        self.gate_proj = column_linear(loader, kernels, f"{name}.gate_proj", rows, bias)
        self.up_proj = column_linear(loader, kernels, f"{name}.up_proj", rows, bias)
        self.down_proj = RowLinear(loader, kernels, tp, f"{name}.down_proj", intermediate, bias)

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.partial(self.act(self.gate_proj(x)) * self.up_proj(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """Routed experts, each split across the cards along its intermediate dimension, plus an optional shared expert."""

    # Up to this many chosen experts, as a share of all experts, their matrices are fetched instead of going through all
    # experts. Measured per layer on a Gaudi 3 with Qwen4-35B-A3B in FP8: 0.08, 0.22, 0.40 and 0.78 ms for 1, 8, 16 and
    # 32 tokens, while the fused operator needs 0.7 to 1.3 ms and is less precise.
    FEW = 1.0
    LARGEST_TENSOR = 2**31  # numbers that the card can address in one tensor

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str):
        super().__init__()
        moe: MoeSpec = spec.moe
        self.kernels, self.tp = kernels, tp
        self.top_k, self.normalize, self.activation = moe.top_k, moe.normalize_top_k, spec.activation
        self.scale, self.offset = moe.scale, None
        if moe.routing == "sigmoid":
            self.offset = loader.place(loader.checkpoint.get(f"{loader.prefix}{name}.gate.e_score_correction_bias"),
                                       torch.float32)
        # All experts share one fused operator, so they also share one precision.
        first = f"{loader.prefix}{name}.experts.0.gate_proj"
        self.fp8 = loader.runs_in_fp8(first) if loader.checkpoint.has(f"{first}.weight") else (
            loader.quantization == "fp8")
        self.router = loader.place(loader.checkpoint.get(f"{loader.prefix}{name}.gate.weight"))
        numbers = 2 * moe.num_experts * moe.intermediate_size // tp.size * spec.hidden_size
        fetches = kernels.fetches_experts and numbers < self.LARGEST_TENSOR
        self.few = int(self.FEW * moe.num_experts / moe.top_k) if fetches else 0
        self._load_experts(loader, moe, f"{name}.experts", spec.hidden_size)
        self.shared = self.shared_gate = None
        if moe.shared_intermediate_size:
            shared = "shared_expert" if self.offset is None else "shared_experts"
            self.shared = MLP(loader, kernels, tp, f"{name}.{shared}", moe.shared_intermediate_size, spec.activation)
            if self.offset is None:
                self.shared_gate = loader.full(f"{name}.shared_expert_gate.weight")

    def _load_experts(self, loader: WeightLoader, moe: MoeSpec, name: str, hidden: int) -> None:
        """The matrices of all experts lie in one tensor, from which a few can be fetched. The fused operator wants a
        list, and gets one that refers to the parts of that tensor."""
        names = ("gate_up", "down", "gate_up_scale", "down_scale")
        dtypes = dict(zip(names, (torch.float8_e4m3fn,) * 2 + (torch.float32,) * 2 if self.fp8 else (loader.dtype,) * 2))
        parts: dict[str, list[torch.Tensor]] = {key: [] for key in names}
        for matrices in self._experts(loader, moe, name, hidden):
            for key, matrix in zip(names, matrices):
                if self.fp8:
                    matrix, scale = fp8_quantize(matrix)
                    parts[f"{key}_scale"].append(scale.squeeze(-1))
                parts[key].append(matrix)
        for key in names:
            whole = None
            if self.few and parts[key]:
                whole = loader.place(torch.stack([part.to(dtypes[key]) for part in parts[key]]), dtypes[key])
                pieces = [nn.Parameter(whole[index], requires_grad=False) for index in range(moe.num_experts)]
            else:
                pieces = [loader.place(part, dtypes[key]) for part in parts[key]]
            setattr(self, f"all_{key}", whole)
            setattr(self, key, nn.ParameterList(pieces))
            parts[key].clear()

    @staticmethod
    def _experts(loader: WeightLoader, moe: MoeSpec, name: str, hidden: int):
        """Yields (gate and up rows, down columns) per expert, for either checkpoint layout."""
        start, stop = split_range(moe.intermediate_size, loader.rank, loader.tp_size)
        width, base = moe.intermediate_size, loader.prefix + name
        if loader.checkpoint.has(f"{base}.0.gate_proj.weight"):
            for index in range(moe.num_experts):
                expert = f"{base}.{index}"
                yield (torch.cat((loader.matrix(f"{expert}.gate_proj", 0, start, stop),
                                  loader.matrix(f"{expert}.up_proj", 0, start, stop))),
                       loader.matrix(f"{expert}.down_proj", 1, start, stop))
            return
        fused, down = f"{base}.gate_up_proj", f"{base}.down_proj"
        shape = loader.checkpoint.shape(fused)
        transposed = shape == (moe.num_experts, hidden, 2 * width) and (
            loader.spec.architecture.startswith("Qwen3VLMoe") or hidden != 2 * width)
        if not transposed and shape != (moe.num_experts, 2 * width, hidden):
            raise CheckpointError(f"unexpected shape {shape} for {fused!r}")
        rows = 2 if transposed else 1
        gate = loader.checkpoint.get(fused, rows, start, stop)
        up = loader.checkpoint.get(fused, rows, width + start, width + stop)
        down_part = loader.checkpoint.get(down, 1 if transposed else 2, start, stop)
        for index in range(moe.num_experts):
            if transposed:
                yield torch.cat((gate[index], up[index]), dim=1).t(), down_part[index].t()
            else:
                yield torch.cat((gate[index], up[index]), dim=0), down_part[index]

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Weights and numbers of the experts of every token. In fp32, because in BF16 many scores are exactly the same,
        and then it is a matter of luck which expert gets a token."""
        if self.offset is None:
            scores = F.linear(x.float(), self.router.float())
            weights, ids = torch.topk(torch.softmax(scores, dim=-1), self.top_k, dim=-1)
        else:
            scores = torch.sigmoid(F.linear(x.float(), self.router.float()))
            ids = torch.topk(scores + self.offset, self.top_k, dim=-1).indices.to(torch.int32)
            tokens, experts = scores.shape
            first = torch.arange(tokens, dtype=torch.int32, device=x.device).unsqueeze(-1) * experts
            weights = scores.flatten().index_select(0, (first + ids).flatten()).view(tokens, self.top_k)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.scale if self.scale != 1.0 else weights, ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights, ids = self._route(x)
        if x.shape[0] <= self.few:
            out = self.kernels.moe_by_token(x, ids, weights, self.all_gate_up, self.all_down, self.activation,
                                            self.all_gate_up_scale, self.all_down_scale)
        elif self.fp8:
            out = self.kernels.fp8_moe(x, ids, weights, list(self.gate_up), list(self.down),
                                       list(self.gate_up_scale), list(self.down_scale), self.activation)
        else:
            out = self.kernels.moe(x, ids, weights, list(self.gate_up), list(self.down), self.activation)
        if self.shared is not None:
            shared = self.shared.partial(x)
            out = out + (shared if self.shared_gate is None else torch.sigmoid(F.linear(x, self.shared_gate)) * shared)
        return self.tp.all_reduce(out)


class SwigluMoE(nn.Module):
    """GPT-OSS's experts: with biases, a gate of their own and scores that are normalised after the choice.

    The published checkpoints hold both matrices of every expert in 4 bits (MXFP4). They are unpacked to BF16 while
    loading, or stay as they are if the engine runs with ``quantization="mxfp4"``.
    """

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, name: str):
        super().__init__()
        moe: MoeSpec = spec.moe
        checkpoint, base = loader.checkpoint, f"{loader.prefix}{name}"
        self.kernels, self.tp, self.top_k, self.gate = kernels, tp, moe.top_k, moe.swiglu
        self.packed = loader.precision == "mxfp4"
        self.router = loader.place(checkpoint.get(f"{base}.router.weight"))
        self.router_bias = loader.place(checkpoint.get(f"{base}.router.bias"))
        stored_packed = checkpoint.has(f"{base}.experts.gate_up_proj_blocks")
        start, stop = split_groups(moe.intermediate_size, MXFP4_GROUP if stored_packed else 1, tp.rank, tp.size)
        read = self._packed_experts if stored_packed else self._plain_experts
        matrices = {"gate_up": [], "down": [], "gate_up_scale": [], "down_scale": []}
        for parts in read(loader, moe, f"{base}.experts", spec.hidden_size, start, stop):
            for key, part in parts.items():
                matrices[key].append(loader.place(part, part.dtype if part.dtype == torch.uint8 else None))
        for key, parts in matrices.items():
            setattr(self, key, nn.ParameterList(parts))
        gate_up_bias = checkpoint.get(f"{base}.experts.gate_up_proj_bias", 1, 2 * start, 2 * stop)
        # Every card adds its share of the output, so the output's bias must come from only one of them.
        down_bias = checkpoint.get(f"{base}.experts.down_proj_bias") * float(tp.rank == 0)
        self.gate_up_bias = nn.ParameterList(loader.place(row) for row in gate_up_bias)
        self.down_bias = nn.ParameterList(loader.place(row) for row in down_bias)

    @staticmethod
    def _plain_experts(loader: WeightLoader, moe: MoeSpec, name: str, hidden: int, start: int, stop: int):
        checkpoint, (up, down) = loader.checkpoint, (f"{name}.gate_up_proj", f"{name}.down_proj")
        if checkpoint.shape(up) != (moe.num_experts, hidden, 2 * moe.intermediate_size):
            raise CheckpointError(f"unexpected shape {checkpoint.shape(up)} for {up!r}")
        gate_up, down = checkpoint.get(up, 2, 2 * start, 2 * stop), checkpoint.get(down, 1, start, stop)
        for index in range(moe.num_experts):
            yield {"gate_up": gate_up[index].t(), "down": down[index].t()}

    def _packed_experts(self, loader: WeightLoader, moe: MoeSpec, name: str, hidden: int, start: int, stop: int):
        """Blocks are [experts, rows, columns / 32, 16 bytes] and scales [experts, rows, columns / 32]."""
        checkpoint = loader.checkpoint
        if moe.intermediate_size % MXFP4_GROUP or hidden % MXFP4_GROUP:
            raise CheckpointError(f"the experts' sizes {hidden} and {moe.intermediate_size} do not fit MXFP4")
        expected = (moe.num_experts, 2 * moe.intermediate_size, hidden // MXFP4_GROUP, MXFP4_GROUP // 2)
        if checkpoint.shape(f"{name}.gate_up_proj_blocks") != expected:
            raise CheckpointError(f"unexpected shape {checkpoint.shape(f'{name}.gate_up_proj_blocks')} for "
                                  f"{name + '.gate_up_proj_blocks'!r}")
        wanted = {"gate_up": ("gate_up_proj", 1, 2 * start, 2 * stop),
                  "down": ("down_proj", 2, start // MXFP4_GROUP, stop // MXFP4_GROUP)}
        stored = {key: (checkpoint.get(f"{name}.{matrix}_blocks", *part), checkpoint.get(f"{name}.{matrix}_scales", *part))
                  for key, (matrix, *part) in wanted.items()}
        for index in range(moe.num_experts):
            parts = {}
            for key, (blocks, scales) in stored.items():
                packed, scale = blocks[index].flatten(-2), scales[index]
                if self.packed:
                    parts[key], parts[f"{key}_scale"] = packed, scale
                else:
                    parts[key] = mxfp4_decode(packed, scale)
            yield parts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores, ids = torch.topk(F.linear(x, self.router, self.router_bias).float(), self.top_k, dim=-1)
        weights, gate = torch.softmax(scores, dim=-1), self.gate
        biases = list(self.gate_up_bias), list(self.down_bias)
        if self.packed:
            out = self.kernels.mxfp4_moe(x, ids, weights, list(self.gate_up), list(self.down), list(self.gate_up_scale),
                                         list(self.down_scale), *biases, gate.alpha, gate.limit)
        else:
            out = self.kernels.swiglu_moe(x, ids, weights, list(self.gate_up), list(self.down), *biases, gate.alpha,
                                          gate.limit)
        return self.tp.all_reduce(out)
