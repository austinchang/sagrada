import math

import pytest
import torch

from sagrada.core.modes import FULL, GREEDY, PLAIN, TOP_K, choose_mode, merge_modes, uniform
from sagrada.core.params import RequestError, SamplingParams
from sagrada.runner.sampling import INVALID_TOKEN, sample_tokens

VOCAB = 300


def draw(logits, *, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, mode=None, count=40000, seed=5):
    """Samples ``count`` tokens from one distribution, each with its own random number."""
    u = torch.tensor([uniform(seed, i) for i in range(count)])
    floats = torch.stack((torch.full((count,), temperature), torch.full((count,), top_p),
                          torch.full((count,), min_p), u), dim=1)
    mode = choose_mode(temperature, top_k, top_p, min_p) if mode is None else mode
    return sample_tokens(logits.expand(count, -1), floats, torch.full((count,), top_k, dtype=torch.int32), mode)


def expected(logits, *, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    """Textbook definition, one step at a time."""
    p = torch.softmax(logits.double() / temperature, -1)
    order = p.argsort(descending=True)
    keep = torch.zeros_like(p, dtype=torch.bool)
    kept = [i for r, i in enumerate(order.tolist()) if (top_k == 0 or r < top_k) and p[i] >= min_p * p.max()]
    total, mass = sum(float(p[i]) for i in kept), 0.0
    for i in kept:
        if mass / total >= top_p:
            break
        keep[i] = True
        mass += float(p[i])
    p = torch.where(keep, p, 0.0)
    return p / p.sum()


@pytest.mark.parametrize("options", (dict(), dict(temperature=0.6), dict(top_k=5), dict(top_p=0.7), dict(min_p=0.1),
                                     dict(top_k=20, top_p=0.9, temperature=1.4), dict(top_k=100, top_p=0.5),
                                     dict(top_k=40, min_p=0.05, top_p=0.8)))
def test_distribution_matches_the_definition(options):
    logits = torch.randn(VOCAB, generator=torch.Generator().manual_seed(0)) * 2.5
    target = expected(logits, **options)
    for mode in {choose_mode(options.get("temperature", 1.0), options.get("top_k", 0), options.get("top_p", 1.0),
                             options.get("min_p", 0.0)), FULL}:
        tokens = draw(logits, mode=mode, **options)
        frequency = torch.bincount(tokens.long(), minlength=VOCAB).double() / len(tokens)
        assert not frequency[target == 0].any(), "sampled a token outside the allowed set"
        assert float((frequency - target).abs().sum()) < 0.06


def test_a_row_does_not_depend_on_the_mode_of_its_batch():
    logits = torch.randn(1, VOCAB, generator=torch.Generator().manual_seed(1)) * 2
    for options in (dict(top_k=20, top_p=0.9), dict(), dict(temperature=0.0)):
        own = draw(logits, count=2000, **options)
        assert torch.equal(own, draw(logits, count=2000, mode=FULL, **options))


def test_modes():
    assert choose_mode(0.0, 5, 0.5, 0.1) == GREEDY and choose_mode(1.0, 0, 1.0, 0.0) == PLAIN
    assert choose_mode(1.0, 20, 0.9, 0.0) == TOP_K and choose_mode(1.0, 65, 1.0, 0.0) == FULL
    assert merge_modes(set()) == GREEDY and merge_modes({GREEDY, TOP_K}) == TOP_K
    assert merge_modes({PLAIN, TOP_K}) == FULL


def test_extremes():
    logits = torch.full((4, 8), -5.0)
    logits[:, 3] = 5.0
    logits[1, 2] = float("nan")
    logits[2] = float("-inf")
    logits[2, 6] = 1.0
    floats = torch.tensor([[0.0, 1, 0, 0.5], [1, 1, 0, 0.5], [1, 1, 0, 1 - 2**-24], [1e-6, 0.01, 1, 0.0]])
    for mode in (PLAIN, TOP_K, FULL):
        assert sample_tokens(logits, floats, torch.zeros(4, dtype=torch.int32), mode).tolist() == [3, INVALID_TOKEN, 6, 3]


def test_random_numbers_are_uniform_and_independent_of_neighbouring_seeds():
    values = torch.tensor([[uniform(s, i) for i in range(200)] for s in range(200)])
    assert 0 <= float(values.min()) and float(values.max()) < 1
    assert abs(float(values.mean()) - 0.5) < 0.01
    assert abs(float(values.var()) - 1 / 12) < 0.002
    centred = values - values.mean()
    assert abs(float((centred[1:] * centred[:-1]).mean())) < 0.003
    assert abs(float((centred[:, 1:] * centred[:, :-1]).mean())) < 0.003


@pytest.mark.parametrize("bad", (dict(max_tokens=0), dict(temperature=-1), dict(temperature=math.nan), dict(top_p=0),
                                 dict(top_k=-2), dict(min_p=2), dict(presence_penalty=3), dict(repetition_penalty=0),
                                 dict(logprobs=21), dict(logit_bias={1: 101}), dict(stop=("",)),
                                 dict(min_tokens=5, max_tokens=4)))
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(RequestError):
        SamplingParams(**bad).validate()
