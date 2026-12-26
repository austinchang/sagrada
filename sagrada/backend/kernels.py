"""Compute kernels, plain PyTorch version.

Every operation that has a fused counterpart on Gaudi goes through this class. The methods below define what each
kernel must compute; :mod:`sagrada.backend.hpu_kernels` overrides them with fused operators, and
:mod:`sagrada.backend.selfcheck` compares the two on the real card before the engine trusts the fused ones.

All methods are static-shape and free of data-dependent control flow, so they can be captured as a single graph.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F

from sagrada.model.spec import MXFP4_GROUP

# PyTorch announces this operator as beta once per process. Its behaviour is covered by the tests.
warnings.filterwarnings("ignore", message=r"index_reduce\(\) is in beta")

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
# Largest table of attention scores the plain attention builds at a time.
ATTENTION_SCORE_BYTES = 2**30
# Most comparisons between a score and a limit that a decode step makes at a time.
_COMPARISONS = 2**24
# Decode steps with up to this many rows, and numbers in the table of their scores, sort the scores to select groups.
_SORTED_LANES, _SORTED_SCORES = 8, 2**18
# Most queries that get keys and values of their own at a time. With more of them each one takes longer.
_OWN_KEYS_QUERIES = 1024
# Finite stand-in for -inf. A block or row that is masked out completely then yields zeros instead of NaN.
MASKED = -1.0e30

ACTIVATIONS = {
    "silu": F.silu,
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "gelu": F.gelu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
}


def swap(x: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """``x.transpose(a, b)``, written as a permutation: the bridge's transpose has been seen to lose its result where
    it leaves a compiled graph."""
    order = list(range(x.dim()))
    order[a], order[b] = order[b], order[a]
    return x.permute(order)


def is_finite(x: torch.Tensor) -> torch.Tensor:
    """Like ``torch.isfinite``, in two operations."""
    largest = torch.finfo(x.dtype).max
    return x.clamp(-largest, largest) == x


def fp8_quantize(x: torch.Tensor, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric FP8 (E4M3) quantisation with one scale per slice along ``dim``."""
    x = x.float()
    scale = (x.abs().amax(dim=dim, keepdim=True) + 1e-8) / FP8_MAX
    return (x / scale).to(torch.float8_e4m3fn), scale


def mxfp4_decode(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpacks a matrix from MXFP4. BF16 holds the result exactly.

    packed is [rows, columns / 2], two 4-bit floats per byte with the first one in the lower half; scale is
    [rows, columns / 32], the exponent (biased by 127) that 32 neighbouring columns share.
    """
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=dtype, device=packed.device)
    values = torch.cat((values, -values))
    pairs = torch.stack((values.repeat(16), values.repeat_interleave(16)), dim=-1)  # by byte: (lower, upper half)
    wide = pairs.index_select(0, packed.flatten().to(torch.int32)).view(*scale.shape, MXFP4_GROUP)
    factor = torch.exp2(scale.to(torch.float32) - 127.0).to(dtype)
    return (wide * factor.unsqueeze(-1)).flatten(-2)


def _threshold(low: torch.Tensor, high: torch.Tensor, count_from, wanted: int, bits: int,
               step: int = 1) -> torch.Tensor:
    """The largest score that at least ``wanted`` entries reach, or ``low`` if there are not that many.

    The usual operator sorts thousands of entries for this and returns 64-bit positions, which compiled graphs had
    better stay away from. Cutting the interval into 2 ** step parts, again and again, takes nothing but comparisons and
    sums. An entry may slip in that misses the limit by 1 / 2 ** bits of the range of all scores.

    ``low`` and ``high`` are [..., 1]. ``count_from(limits)`` gets several limits in the last dimension and says for each
    one how many entries reach it.
    """
    parts = 2**step
    cuts = torch.arange(1, parts, dtype=torch.int32, device=low.device).float() / parts
    for _ in range(-(-bits // step)):
        limits = low + (high - low) * cuts
        enough = count_from(limits) >= wanted
        low, high = (torch.where(enough, limits, low).amax(dim=-1, keepdim=True),
                     torch.where(enough, high, limits).amin(dim=-1, keepdim=True))
    return low


def _lane_threshold(score: torch.Tensor, low: torch.Tensor, high: torch.Tensor, owner: torch.Tensor,
                    lanes: torch.Tensor, wanted: int, bits: int) -> torch.Tensor:
    """The same for every sequence of a decode step: score is [blocks, entries], low and high are [batch]. Returns the
    limit for every block, [blocks, 1]."""
    # Many small operations in a row cost more than a few larger ones, so the interval is cut into as many parts as the
    # memory for the comparison allows.
    step = min(8, max(1, (_COMPARISONS // score.numel()).bit_length() - 1))

    def count(limits: torch.Tensor) -> torch.Tensor:
        reached = score.unsqueeze(-1) >= limits.index_select(0, owner).unsqueeze(1)
        return torch.matmul(swap(lanes, 0, 1), reached.to(torch.float32).sum(dim=1))

    limit = _threshold(low.unsqueeze(-1), high.unsqueeze(-1), count, wanted, bits, step)
    return limit.index_select(0, owner)


def _score_bits(dtype: torch.dtype) -> int:
    """How finely to tell scores apart. Keys in BF16 have rounding errors a hundred times as large as this."""
    return 30 if dtype == torch.float32 else 16


def select_for_prompt(q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor | None,
                      wanted: int) -> torch.Tensor:
    """Sparse attention in a prefill step: hides all but the ``wanted`` most relevant tokens from every query.

    q is [batch, queries, heads, dim], weights [batch, queries, heads] and keys [batch, keys, dim]. ``mask`` is the
    additive bias [batch, 1, queries, keys] of :meth:`Kernels.prompt_attention` (None: causal). Returns the new bias in
    the dtype of the keys.
    """
    batch, queries, heads, dim = q.shape
    total = keys.shape[1]
    rows = max(1, min(queries, ATTENTION_SCORE_BYTES // (4 * batch * heads * total)))
    columns = swap(keys, 1, 2).float()
    parts = []
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        size = stop - start
        relevance = torch.matmul(q[:, start:stop].reshape(batch, size * heads, dim).float(), columns)
        relevance = F.relu(relevance).view(batch, size, heads, total)
        score = torch.matmul(weights[:, start:stop].float().unsqueeze(-2), relevance).squeeze(-2)
        allowed = _seen(mask, start, stop, batch, total, q.device)
        low = torch.where(allowed, score, -MASKED).amin(dim=-1, keepdim=True)
        score = torch.where(allowed, score, MASKED)
        high = score.amax(dim=-1, keepdim=True)
        chosen = allowed & (score >= _threshold(low, high, _counter(score), wanted, _score_bits(keys.dtype)))
        parts.append(torch.zeros_like(chosen, dtype=keys.dtype).masked_fill(~chosen, float("-inf")))
    return torch.cat(parts, dim=1).unsqueeze(1)


def _seen(mask: torch.Tensor | None, start: int, stop: int, batch: int, total: int,
          device: torch.device) -> torch.Tensor:
    """Which tokens the queries from ``start`` to ``stop`` see according to ``mask``: [batch, queries, tokens]."""
    if mask is not None:
        return mask[:, 0, start:stop] == 0
    row = torch.arange(start, stop, dtype=torch.int32, device=device).view(1, -1, 1)
    column = torch.arange(total, dtype=torch.int32, device=device).view(1, 1, -1)
    return (column <= row).expand(batch, -1, -1)


def _counter(score: torch.Tensor):
    """Counts the entries [..., entries] that reach a limit [..., 1]."""
    return lambda limit: (score >= limit).to(torch.float32).sum(dim=-1, keepdim=True)


def select_for_decode(q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor,
                      groups: torch.Tensor, mapping: torch.Tensor, wanted: int) -> torch.Tensor:
    """The same in a decode step, over the flat list of blocks of :func:`block_attention`.

    q is [batch, heads, dim], weights [batch, heads] and keys [blocks, block_size, dim]; bias, groups and mapping are
    those of block_attention. Returns the new bias.
    """
    lanes = mapping.to(torch.float32)
    owner = groups.clamp_max(mapping.shape[1] - 1)
    relevance = F.relu(torch.matmul(keys.float(), swap(q.float(), 1, 2).index_select(0, owner)))
    score = torch.matmul(relevance, weights.float().index_select(0, owner).unsqueeze(-1)).squeeze(-1)
    allowed = bias == 0
    mine = lanes > 0  # [blocks, batch]
    low = torch.where(allowed, score, -MASKED).amin(dim=-1, keepdim=True)
    low = torch.where(mine, low, -MASKED).amin(dim=0)
    score = torch.where(allowed, score, MASKED)
    high = torch.where(mine, score.amax(dim=-1, keepdim=True), MASKED).amax(dim=0)
    limit = _lane_threshold(score, low, high, owner, lanes, wanted, _score_bits(keys.dtype))
    return bias.masked_fill(score < limit, MASKED)


# Many groups can have a score of exactly zero. If there are not enough better ones, the most recent of them are taken, and
# no more than are wanted. For that they get scores of their own, up to this share of the best one, and all others move up
# by as much.
_ZERO_BAND = 1e-4
_GROUP_BITS = 30  # enough to tell a hundred thousand groups without a score apart


def _ranked(score: torch.Tensor, complete: torch.Tensor, age: torch.Tensor, best: torch.Tensor) -> torch.Tensor:
    """Scores in which no two groups are equal. ``age`` is 0 for the oldest group and just below 1 for the newest."""
    band = best * _ZERO_BAND
    return torch.where(complete, torch.where(score > 0, score + band, age * band), MASKED)


def groups_for_prompt(q: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor | None, wanted: int,
                      group: int) -> torch.Tensor:
    """Qwen's sparse attention in a prefill step: hides all but the ``wanted`` most relevant groups from every query.

    q is [batch, queries, heads, dim] and keys [batch, groups, dim], one for every ``group`` neighbouring tokens. Only
    groups that are complete up to the query take part. The tokens of the last, incomplete one stay visible. ``mask`` is
    the additive bias [batch, 1, queries, tokens] of :meth:`Kernels.prompt_attention` (None: causal). Returns the new
    bias in the dtype of the keys.
    """
    batch, queries, heads, dim = q.shape
    count, device = keys.shape[1], q.device
    rows = max(1, min(queries, ATTENTION_SCORE_BYTES // (4 * batch * heads * count)))
    columns = swap(keys, 1, 2).float()
    age = torch.arange(count, dtype=torch.int32, device=device).float() / count
    parts = []
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        size = stop - start
        score = torch.matmul(q[:, start:stop].reshape(batch, size * heads, dim).float(), columns)
        score = F.relu(score).view(batch, size, heads, count).sum(dim=2)
        seen = _seen(mask, start, stop, batch, count * group, device)
        complete = seen.view(batch, size, count, group)[..., group - 1]
        best = torch.where(complete, score, 0.0).amax(dim=-1, keepdim=True).clamp_min(1e-30)
        score = _ranked(score, complete, age, best)
        limit = _threshold(torch.zeros_like(best), best * (1 + 2 * _ZERO_BAND), _counter(score), wanted, _GROUP_BITS)
        hidden = (complete & (score < limit)).unsqueeze(-1).expand(-1, -1, -1, group).reshape(batch, size, -1)
        visible = seen & ~hidden
        parts.append(torch.zeros_like(visible, dtype=keys.dtype).masked_fill(~visible, float("-inf")))
    return torch.cat(parts, dim=1).unsqueeze(1)


def _best(score: torch.Tensor, wanted: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``wanted`` highest scores [queries, wanted] of every row and their columns, in any order.

    Sorting a long row is slow. The best entries are all in the cells with the best maximum, so it takes two short ones:
    of the maxima of all cells, and of the entries in the chosen cells.
    """
    queries, count = score.shape
    cell = 1
    while cell * cell * wanted < count and count % (2 * cell) == 0:
        cell *= 2
    if cell == 1 or count // cell <= wanted:
        values, columns = torch.topk(score, wanted, dim=-1)
        return values, columns.to(torch.int32)
    cells = torch.topk(score.view(queries, -1, cell).amax(dim=-1), wanted, dim=-1).indices.to(torch.int32)
    inside = torch.arange(cell, dtype=torch.int32, device=score.device)
    columns = (cells.unsqueeze(-1) * cell + inside).flatten(1)
    values, chosen = torch.topk(torch.gather(score, 1, columns.to(torch.int64)), wanted, dim=-1)
    return values, torch.gather(columns, 1, chosen)


def attention_over_groups(kernels: Kernels, index_q: torch.Tensor, entries: torch.Tensor, q: torch.Tensor,
                          k_cache: torch.Tensor, v_cache: torch.Tensor, places: torch.Tensor, past: torch.Tensor,
                          length: torch.Tensor, wanted: int, group: int) -> torch.Tensor:
    """The attention of a prefill step for one sequence, with the choice of :func:`groups_for_prompt`.

    Every query gets only the keys and values it sees. That takes as long in any context, while a masked table for all
    queries together, which is quicker in a short one, grows with it. What remains are the scores of the groups.

    index_q is [queries, index heads, index dim], entries [groups, index dim] and q [queries, heads, dim]. ``places`` says
    where in the caches each group is: first those of the context, of which the first ``past`` [1] tokens are real, then
    those of the chunk itself, which has ``length`` [1] tokens and is in the caches already. Returns [queries, heads, dim].
    """
    queries, heads, dim = q.shape
    count, device = entries.shape[0], q.device
    before = count - queries // group  # groups in front of the chunk
    columns = swap(entries, 0, 1).float()
    number = torch.arange(count, dtype=torch.int32, device=device)
    age = number.float() / count
    # The position in the chunk of the last token of each group. Those of the context are in front of all queries.
    ends = (number - before) * group + group - 1
    ends = torch.where(number < before, torch.where(number * group < past, -1, queries), ends)
    ends = torch.where(ends < length, ends, queries)
    inside = torch.arange(group, dtype=torch.int32, device=device).view(1, -1)

    def rows(cache: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
        taken = cache.view(-1, group * cache[0].numel()).index_select(0, chosen.flatten())
        return swap(taken.view(chosen.shape[0], -1, *cache.shape[1:]), 1, 2)

    # A table of scores for all index heads at a time has to fit as well.
    size = min(_OWN_KEYS_QUERIES, max(1, ATTENTION_SCORE_BYTES // (2 * index_q.shape[1] * count)))
    parts = []
    for start in range(0, queries, size):
        stop = min(start + size, queries)
        some = stop - start
        score = torch.matmul(index_q[start:stop].reshape(-1, index_q.shape[2]).float(), columns)
        score = F.relu(score).view(some, -1, count).sum(dim=1)
        position = torch.arange(start, stop, dtype=torch.int32, device=device).view(-1, 1)
        complete = ends.view(1, -1) <= position
        best = torch.where(complete, score, 0.0).amax(dim=-1, keepdim=True).clamp_min(1e-30)
        values, chosen = _best(_ranked(score, complete, age, best), wanted)
        # The tokens up to the query of its own group, unless that is complete and one of the others.
        own = before + torch.div(position, group, rounding_mode="floor")
        last = position % group
        visible = torch.cat(((values > MASKED / 2).unsqueeze(-1).expand(-1, -1, group).reshape(some, -1),
                             (inside <= last) & ((last < group - 1) | (position >= length))), dim=1)
        bias = torch.zeros_like(visible, dtype=q.dtype).masked_fill(~visible, float("-inf")).view(some, 1, 1, -1)
        taken = places.index_select(0, torch.cat((chosen, own), dim=1).flatten()).view(some, -1)
        out = kernels.prompt_attention(q[start:stop].unsqueeze(2), rows(k_cache, taken), rows(v_cache, taken), bias, None)
        parts.append(out.reshape(some, heads, -1))
    return torch.cat(parts)


def groups_for_decode(q: torch.Tensor, keys: torch.Tensor, bias: torch.Tensor, groups: torch.Tensor,
                      mapping: torch.Tensor, wanted: int, group: int) -> torch.Tensor:
    """The same in a decode step, over the flat list of blocks of :func:`block_attention`.

    q is [batch, heads, dim] and keys [blocks, groups per block, dim]; bias, groups and mapping are those of
    block_attention. The blocks of a sequence have to follow each other, oldest first. Returns the new bias.
    """
    blocks, count, _ = keys.shape
    lanes = mapping.to(torch.float32)
    owner = groups.clamp_max(mapping.shape[1] - 1)
    score = F.relu(torch.matmul(keys.float(), swap(q.float(), 1, 2).index_select(0, owner))).sum(dim=-1)
    complete = bias.view(blocks, count, group)[..., group - 1] == 0
    best = torch.where(complete, score, 0.0).amax(dim=-1, keepdim=True)
    best = torch.where(lanes > 0, best, 0.0).amax(dim=0).clamp_min(1e-30)  # [batch]
    age = torch.arange(blocks * count, dtype=torch.int32, device=q.device).float().view(blocks, count) / (blocks * count)
    score = _ranked(score, complete, age, best.index_select(0, owner).unsqueeze(-1))
    batch = lanes.shape[1]
    if batch <= _SORTED_LANES and batch * blocks * count <= _SORTED_SCORES:  # quicker for a few rows
        table = torch.where(swap(lanes, 0, 1).unsqueeze(-1) > 0, score.unsqueeze(0), MASKED).flatten(1)
        limit = torch.topk(table, min(wanted, table.shape[1]), dim=-1).values[:, -1].index_select(0, owner).unsqueeze(-1)
    else:
        limit = _lane_threshold(score, torch.zeros_like(best), best * (1 + 2 * _ZERO_BAND), owner, lanes, wanted,
                                _GROUP_BITS)
    hidden = complete & (score < limit)
    return bias.masked_fill(hidden.unsqueeze(-1).expand(-1, -1, group).reshape(blocks, -1), MASKED)


def swiglu(gate_up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """The gate of GPT-OSS. Gate and data alternate in the last dimension."""
    gate = gate_up[..., 0::2].clamp_max(limit)
    return (gate_up[..., 1::2].clamp(-limit, limit) + 1) * gate * torch.sigmoid(gate * alpha)


class Kernels:
    """Reference kernels. ``name`` is what shows up in the start-up log and in ``sagrada doctor``."""

    name = "reference"

    def __init__(self, fp32_softmax: bool = True):
        self.fp32_softmax = fp32_softmax

    @property
    def fetches_experts(self) -> bool:
        """Whether moe_by_token may be used, and with it one tensor for the matrices of all experts of a layer."""
        return True

    def plain(self) -> Kernels:
        """The same operations without any fused kernel."""
        return self

    # --- normalisation and positions ---------------------------------------------------------------------------

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
        return (wide * weight.float()).to(x.dtype)

    def rotary(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x is [tokens, heads, dim]; cos and sin are [tokens, 1, dim] with the two halves repeated."""
        first, second = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-second, first), dim=-1) * sin

    # --- attention ---------------------------------------------------------------------------------------------

    def prompt_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                         lengths: torch.Tensor | None, sinks: torch.Tensor | None = None) -> torch.Tensor:
        """Attention over whole sequences.

        q is [batch, heads, queries, dim], k and v are [batch, kv_heads, keys, dim]. Either ``mask`` is an additive
        [batch, 1, queries, keys] bias, or it is None and attention is causal over right-padded rows of ``lengths``.
        ``sinks`` ([heads]) is the score of one more key that every query sees and whose value is zero: it lets a head
        attend to nothing in particular.
        """
        repeats = q.shape[1] // k.shape[1]
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        # Right padding is invisible to causal queries, so ``lengths`` is only a hint for fused kernels.
        if q.device.type == "cpu" and sinks is None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask.to(q.dtype),
                                                  is_causal=mask is None)
        return self._spelled_out_attention(q, k, v, mask, sinks)

    def _spelled_out_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                               sinks: torch.Tensor | None) -> torch.Tensor:
        """Attention from basic operators. PyTorch's own function may end up in the very kernel this has to replace."""
        batch, heads, queries, dim = q.shape
        keys = k.shape[-2]
        if mask is None:
            hidden = torch.ones(queries, keys, dtype=torch.bool, device=q.device).tril().logical_not()
            mask = torch.zeros(1, 1, queries, keys, device=q.device).masked_fill(hidden, float("-inf"))
        # All scores of a long prompt at once would need tens of gigabytes.
        rows = max(1, min(queries, ATTENTION_SCORE_BYTES // (4 * batch * heads * keys)))
        k, parts = swap(k, -1, -2), []
        for start in range(0, queries, rows):
            score = torch.matmul(q[..., start:start + rows, :] * dim**-0.5, k)
            score = (score.float() if self.fp32_softmax else score) + mask[..., start:start + rows, :]
            if sinks is not None:
                sink = sinks.to(score.dtype).view(1, heads, 1, 1).expand(batch, heads, score.shape[-2], 1)
                share = torch.softmax(torch.cat((score, sink), dim=-1), dim=-1)[..., :-1]
            else:
                share = torch.softmax(score, dim=-1)
            parts.append(torch.matmul(share.to(v.dtype), v))
        return torch.cat(parts, dim=-2)

    def merge_block_weights(self, block_max: torch.Tensor, block_sum: torch.Tensor, groups: torch.Tensor,
                            mapping: torch.Tensor) -> torch.Tensor:
        """Turns per-block softmax statistics into per-block weights, so blocks of one sequence sum to one softmax.

        Every block b computed exp(score - max_b) and its sum. For the softmax over all blocks of a sequence the
        block has to be scaled by exp(max_b - max_seq) / sum_seq.

        block_max and block_sum are [blocks, heads] in fp32, groups is [blocks] with ``batch`` marking padding, and
        mapping is the matching one-hot [blocks, batch].
        """
        batch = mapping.shape[1]
        group_max = torch.full((batch + 1, block_max.shape[1]), MASKED * 2, dtype=block_max.dtype,
                               device=block_max.device)
        group_max = group_max.index_reduce(0, groups.to(torch.int64), block_max, "amax")
        weight = torch.exp(block_max - group_max.index_select(0, groups))
        total = torch.matmul(swap(mapping, 0, 1).to(weight.dtype), weight * block_sum)
        return weight / total.index_select(0, groups.clamp_max(batch - 1)).clamp_min(1e-30)

    # --- mixture of experts ------------------------------------------------------------------------------------

    def moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
            down: list, activation: str) -> torch.Tensor:
        """x is [tokens, hidden]; ids and weights are [tokens, top_k].

        gate_up[e] is [2 * ffn, hidden] (gate rows first), down[e] is [hidden, ffn].
        """
        act = ACTIVATIONS[activation]
        expert_ids, out = expert_ids.to(torch.int32), torch.zeros_like(x)
        for index in range(len(gate_up)):
            share = torch.where(expert_ids == index, expert_weights, 0.0).sum(dim=-1, keepdim=True)
            gate, up = F.linear(x, gate_up[index]).chunk(2, dim=-1)
            out = out + F.linear(act(gate) * up, down[index]) * share.to(x.dtype)
        return out

    def moe_by_token(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor,
                     gate_up: torch.Tensor, down: torch.Tensor, activation: str,
                     gate_up_scale: torch.Tensor | None = None, down_scale: torch.Tensor | None = None) -> torch.Tensor:
        """The same as :meth:`moe`, or with scales as :meth:`fp8_moe`, for a handful of tokens.

        A fused operator goes through all experts, whether a token has chosen them or not. This one fetches the matrices
        of the chosen ones, which is less work as long as they are few. The matrices of all experts are one tensor each,
        [experts, 2 * ffn, hidden] and [experts, hidden, ffn], and so are the scales, [experts, 2 * ffn] and
        [experts, hidden].
        """
        (tokens, top_k), (_, width, hidden) = expert_ids.shape, gate_up.shape
        chosen = expert_ids.to(torch.int32).flatten()

        def pick(matrices: torch.Tensor) -> torch.Tensor:
            return matrices.index_select(0, chosen) if gate_up_scale is None else self.fp8_rows(
                matrices, chosen, x.dtype)

        inner = torch.matmul(pick(gate_up).view(tokens, top_k * width, hidden), x.unsqueeze(-1)).view(-1, width)
        if gate_up_scale is not None:
            inner = (inner * gate_up_scale.index_select(0, chosen)).to(x.dtype)
        gate, up = inner.chunk(2, dim=-1)
        out = torch.matmul(pick(down), (ACTIVATIONS[activation](gate) * up).unsqueeze(-1)).squeeze(-1).float()
        if down_scale is not None:
            out = out * down_scale.index_select(0, chosen)
        return (out.view(tokens, top_k, hidden) * expert_weights.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)

    def swiglu_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                   down: list, gate_up_bias: list, down_bias: list, alpha: float, limit: float) -> torch.Tensor:
        """GPT-OSS's experts. gate_up[e] is [2 * ffn, hidden] with gate and data rows alternating."""
        expert_ids, out = expert_ids.to(torch.int32), torch.zeros_like(x)
        for index in range(len(gate_up)):
            share = torch.where(expert_ids == index, expert_weights, 0.0).sum(dim=-1, keepdim=True)
            inner = swiglu(F.linear(x, gate_up[index], gate_up_bias[index]), alpha, limit)
            out = out + F.linear(inner, down[index], down_bias[index]) * share.to(x.dtype)
        return out

    def mxfp4_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                  down: list, gate_up_scale: list, down_scale: list, gate_up_bias: list, down_bias: list,
                  alpha: float, limit: float) -> torch.Tensor:
        """The same with both matrices of every expert in MXFP4, see :func:`mxfp4_decode`."""
        wide = [mxfp4_decode(weight, scale, x.dtype) for weight, scale in zip(gate_up, gate_up_scale)]
        wide_down = [mxfp4_decode(weight, scale, x.dtype) for weight, scale in zip(down, down_scale)]
        return Kernels.swiglu_moe(self, x, expert_ids, expert_weights, wide, wide_down, gate_up_bias, down_bias,
                                  alpha, limit)

    # --- FP8 ---------------------------------------------------------------------------------------------------

    def fp8_rows(self, table: torch.Tensor, rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The given entries along the first dimension of an FP8 tensor. BF16 holds the result exactly."""
        if table.device.type == "cpu":  # not every release of PyTorch can gather FP8 on the host
            return table.view(torch.uint8).index_select(0, rows).view(table.dtype).to(dtype)
        return table.index_select(0, rows).to(dtype)

    def fp8_linear(self, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
        """x is [tokens, in]; weight is FP8 [out, in] with one scale per output channel, shape [out]."""
        quantized, scale = fp8_quantize(x)
        wide = F.linear(quantized.float() * scale, weight.float() * weight_scale.float().unsqueeze(-1))
        return wide.to(x.dtype)

    def fp8_moe(self, x: torch.Tensor, expert_ids: torch.Tensor, expert_weights: torch.Tensor, gate_up: list,
                down: list, gate_up_scale: list, down_scale: list, activation: str) -> torch.Tensor:
        act = ACTIVATIONS[activation]
        expert_ids, out = expert_ids.to(torch.int32), torch.zeros_like(x)
        for index in range(len(gate_up)):
            share = torch.where(expert_ids == index, expert_weights, 0.0).sum(dim=-1, keepdim=True)
            gate, up = self.fp8_linear(x, gate_up[index], gate_up_scale[index]).chunk(2, dim=-1)
            out = out + self.fp8_linear(act(gate) * up, down[index], down_scale[index]) * share.to(x.dtype)
        return out


def block_attention(kernels: Kernels, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                    groups: torch.Tensor, mapping: torch.Tensor, sinks: torch.Tensor | None = None,
                    scale: float | None = None) -> torch.Tensor:
    """One decode step of attention over a flat list of KV blocks (PagedAttention).

    Sequences of very different length share a batch, so the KV blocks of all sequences are laid out in one flat
    list instead of a [batch, longest] table: the work is proportional to the blocks in use, not to the longest
    sequence. Each block computes its own partial softmax, and the parts are merged per sequence afterwards.

    q       [batch, heads, dim]
    k, v    [blocks, block_size, kv_heads, dim]; the values may have another size than the keys
    bias    [blocks, block_size], 0 for visible tokens and a large negative number for the others
    groups  [blocks], batch row of each block, ``batch`` for padding
    mapping [blocks, batch], one-hot version of ``groups`` (all zero for padding)
    sinks   [heads], see :meth:`Kernels.prompt_attention`
    scale   factor for the scores, one over the square root of ``dim`` unless given
    """
    batch, heads, dim = q.shape
    blocks, block_size, kv_heads, _ = k.shape
    per_kv, width = heads // kv_heads, v.shape[-1]

    # The heads that share keys are the rows of one matrix product, so nothing has to be repeated for them.
    spread = q.index_select(0, groups.clamp_max(batch - 1)).view(blocks, kv_heads, per_kv, dim)
    spread = spread * (dim**-0.5 if scale is None else scale)
    k = k.permute(0, 2, 3, 1)  # [blocks, kv_heads, dim, block_size]
    v = swap(v, 1, 2)  # [blocks, kv_heads, block_size, width]

    score = torch.matmul(spread, k)
    if kernels.fp32_softmax:
        score = score.float()
    score = score + bias.to(score.dtype).view(blocks, 1, 1, block_size)
    top = score.amax(dim=-1, keepdim=True)
    if sinks is not None:
        # The sink counts once per sequence. Each of the n blocks of a sequence carries an n-th part of it.
        count = mapping.float().sum(dim=0).clamp_min(1.0).index_select(0, groups.clamp_max(batch - 1))
        sink = sinks.float().view(1, kv_heads, per_kv, 1) - torch.log(count).view(blocks, 1, 1, 1)
        sink = sink.to(score.dtype)
        top = torch.maximum(top, sink)
    partial = torch.exp(score - top)
    total = partial.sum(dim=-1)
    if sinks is not None:
        total = total + torch.exp(sink - top).squeeze(-1)
    out = torch.matmul(partial.to(v.dtype), v).reshape(blocks, heads, width)

    # 0 * NaN is NaN, so the sums over the blocks of all sequences would carry a NaN of one sequence into all the
    # others. Faulty blocks are left out of them, and their sequences are marked: those have to fail, not to go on with
    # a part of their context missing.
    top, total = top.float().reshape(blocks, heads), total.float().reshape(blocks, heads)
    usable = is_finite(top + total)
    rescale = kernels.merge_block_weights(torch.where(usable, top, MASKED), torch.where(usable, total, 0.0), groups,
                                          mapping)
    out = (out * rescale.to(out.dtype).unsqueeze(-1)).reshape(blocks, heads * width)
    healthy = is_finite(out.sum(dim=-1, keepdim=True))
    lanes = swap(mapping, 0, 1).to(out.dtype)
    merged = torch.matmul(lanes, torch.where(healthy, out, 0.0))
    spoiled = torch.matmul(lanes, (~healthy).to(out.dtype)) > 0
    return torch.where(spoiled, float("nan"), merged).view(batch, heads, width)
