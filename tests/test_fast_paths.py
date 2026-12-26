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
