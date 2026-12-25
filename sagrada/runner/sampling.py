"""Token sampling.

Randomness comes from the host: each request draws one uniform number per output position from its own seed, and the
device turns it into a token through the inverse CDF. The result depends only on the seed, the position and the
logits, not on which other requests happened to share the batch or on how many cards computed it.
"""
from __future__ import annotations

import torch

from sagrada.core.modes import GREEDY, PLAIN, TOP_K, TOP_K_LIMIT

# Keeps u * total strictly below total after fp32 rounding.
_U_SCALE = 1.0 - 2.0**-20
INVALID_TOKEN = -1


# Integers are int32 throughout, and chosen between with arithmetic: see the note on integers in sagrada.model.decoder.


def _pick(probabilities: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    cdf = probabilities.cumsum(dim=-1)
    target = u * _U_SCALE * cdf[:, -1:]
    return (cdf <= target).sum(dim=-1, keepdim=True, dtype=torch.int32).clamp_max(probabilities.shape[-1] - 1)


def _choose(condition: torch.Tensor, a: torch.Tensor, b: torch.Tensor | int) -> torch.Tensor:
    """``torch.where`` for int32 tensors."""
    return b + (a - b) * condition.to(torch.int32)


def _pick_truncated(values: torch.Tensor, ids: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
                    min_p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """values are scaled logits in descending order, ids the matching token ids."""
    rank = torch.arange(values.shape[-1], dtype=torch.int32, device=values.device).view(1, -1)
    keep = ((top_k <= 0) | (rank < top_k)) & (values - values[:, :1] >= torch.log(min_p))
    probabilities = torch.softmax(values.masked_fill(~keep, float("-inf")), dim=-1)
    before = probabilities.cumsum(dim=-1) - probabilities
    probabilities = probabilities.masked_fill((before >= top_p) & (rank > 0), 0.0)
    rows, width = ids.shape
    starts = torch.arange(rows, dtype=torch.int32, device=ids.device).view(-1, 1) * width
    return ids.to(torch.int32).flatten().index_select(0, (starts + _pick(probabilities, u)).flatten()).view(-1, 1)


def sample_tokens(logits: torch.Tensor, floats: torch.Tensor, top_k: torch.Tensor, mode: int) -> torch.Tensor:
    """logits is [batch, vocab] in fp32; floats is [batch, 4]: temperature, top_p, min_p, u. Returns int32 ids.

    A row whose logits are not finite yields INVALID_TOKEN, so a numerical fault ends one request instead of feeding
    garbage back into the model.
    """
    best, greedy = logits.max(dim=-1, keepdim=True)
    temperature, top_p, min_p, u = floats.unsqueeze(1).unbind(dim=-1)
    token = greedy = greedy.to(torch.int32)
    if mode != GREEDY:
        scaled = logits / temperature.clamp_min(1e-6)
        top_k = top_k.view(-1, 1)
        if mode == PLAIN:
            sampled = _pick(torch.softmax(scaled, dim=-1), u)
        elif mode == TOP_K:
            values, ids = torch.topk(scaled, min(TOP_K_LIMIT, scaled.shape[-1]), dim=-1)
            sampled = _pick_truncated(values, ids, top_k, top_p, min_p, u)
        else:
            values, ids = torch.sort(scaled, dim=-1, descending=True)
            truncated = _pick_truncated(values, ids, top_k, top_p, min_p, u)
            unlimited = (top_k <= 0) & (top_p >= 1.0) & (min_p <= 0.0)
            sampled = _choose(unlimited, _pick(torch.softmax(scaled, dim=-1), u), truncated)
        token = _choose(temperature > 0, sampled, greedy)
    return _choose(torch.isfinite(best), token, INVALID_TOKEN).squeeze(-1)


def record_tokens(board: torch.Tensor, rows: torch.Tensor, tokens: torch.Tensor) -> None:
    """Graph function: leaves the sampled tokens where the next decode step finds them."""
    board.index_copy_(0, rows.to(torch.int64), tokens.clamp_min(0))
