"""Shortcuts for the card, checked with ordinary tensors against what they stand for."""
import pytest
import torch
import torch.nn.functional as F

from sagrada.backend import kernels
from sagrada.model.decoder import CANDIDATES, output_logits


@pytest.mark.parametrize("wanted", (1, 5, 40, 500))
@pytest.mark.parametrize("zeros", (False, True))
def test_sorting_and_searching_select_the_same_groups(wanted, zeros, monkeypatch):
    generator = torch.Generator().manual_seed(wanted)
    lengths, group, size, count = (9, 1, 4, 13), 4, 16, 4
    owner = torch.cat([torch.full((n,), lane) for lane, n in enumerate(lengths)] + [torch.full((3,), 4)]).to(torch.int32)
    blocks = len(owner)
    q, keys = torch.randn(4, 3, 8, generator=generator), torch.randn(blocks, count, 8, generator=generator)
    if zeros:  # most groups without a score: the most recent ones count
        q, keys = q.abs(), -keys.abs() * (torch.rand(blocks, count, 1, generator=generator) > 0.1)
    bias = torch.zeros(blocks, size)
    for lane in range(4):
        bias[sum(lengths[:lane + 1]) - 1, 6:] = kernels.MASKED
    bias[-3:, 1:] = kernels.MASKED
    mapping = (owner.view(-1, 1) == torch.arange(4).view(1, -1)).float()
    results = []
    for lanes in (8, 0):
        monkeypatch.setattr(kernels, "_SORTED_LANES", lanes)
        results.append(kernels.groups_for_decode(q, keys, bias, owner, mapping, wanted, group))
    real = owner < 4  # padding belongs to nobody
    assert torch.equal(results[0][real], results[1][real])
    assert (results[0][real] == 0).sum() < (bias[real] == 0).sum() or wanted >= 40


def test_candidates_are_exact_with_an_output_matrix_in_bf16():
    generator = torch.Generator().manual_seed(0)
    matrix, h = torch.randn(3000, 64, generator=generator).to(torch.bfloat16), torch.randn(7, 64, generator=generator)
    h = h.to(torch.bfloat16)
    exact = F.linear(h.float(), matrix.float())
    logits = output_logits(lambda x: x, matrix, h, None)
    best = exact.topk(CANDIDATES // 2)
    assert torch.allclose(logits.gather(1, best.indices), best.values, rtol=1e-5)
    assert torch.equal(logits.argmax(-1), exact.argmax(-1)) and (logits - exact).abs().max() < 0.2


@pytest.mark.parametrize("zeros", (False, True))
@pytest.mark.parametrize("wanted, context, past, tokens, length", ((8, 1024, 1024, 256, 256), (8, 1024, 960, 256, 201),
                                                                   (70, 512, 320, 64, 63), (40, 64, 64, 128, 100)))
def test_queries_with_keys_of_their_own_see_the_same_groups(wanted, context, past, tokens, length, zeros, monkeypatch):
    monkeypatch.setattr(kernels, "_OWN_KEYS_QUERIES", 100)
    generator, group, total = torch.Generator().manual_seed(wanted), 4, context + tokens
    rand = lambda *shape: torch.randn(*shape, generator=generator)
    entries, index_q, q = rand(total // group, 8), rand(tokens, 3, 8), rand(tokens, 6, 16)
    if zeros:
        index_q, entries = index_q.abs(), -entries.abs() * (torch.rand(total // group, 1, generator=generator) > 0.05)
    k_cache, v_cache = rand(2 * total, 2, 16), rand(2 * total, 2, 16)
    places = torch.randperm(2 * total // group, generator=generator)[:total // group].to(torch.int32)
    slots = (places.view(-1, 1) * group + torch.arange(group)).flatten()
    query, key = torch.arange(tokens).view(-1, 1), torch.arange(total).view(1, -1)
    inside = key - context
    seen = torch.where(key < context, key < past, (inside <= query) & (inside < length)) | (inside == query)
    mask = torch.zeros(tokens, total).masked_fill(~seen, float("-inf")).view(1, 1, tokens, total)
    mask = kernels.groups_for_prompt(index_q[None], entries[None], mask, wanted, group)
    plain = kernels.Kernels()
    expected = plain.prompt_attention(q.permute(1, 0, 2)[None], k_cache[slots].permute(1, 0, 2)[None],
                                      v_cache[slots].permute(1, 0, 2)[None], mask, None)[0].permute(1, 0, 2)
    result = kernels.attention_over_groups(plain, index_q, entries, q, k_cache, v_cache, places, torch.tensor([past]),
                                           torch.tensor([length]), wanted, group)
    assert (mask[0, 0, :length] == 0).sum(-1).max() < 4 * wanted + 4 <= total
    assert torch.allclose(result[:length], expected[:length], atol=1e-5) and torch.isfinite(result).all()
