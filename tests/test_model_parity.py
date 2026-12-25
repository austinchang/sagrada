"""The engine against HuggingFace, for every supported architecture."""
import pytest
from helpers import MODELS, assert_matches_reference, config, params, prompt, run

from sagrada.core.engine import Engine

# One token, around a block boundary (16), around a prefill chunk (64), and several chunks.
LENGTHS = (1, 7, 15, 16, 17, 33, 64, 65, 100, 200)


@pytest.mark.parametrize("name", MODELS)
def test_greedy_generation_matches_reference(name):
    engine = Engine(config(name))
    requests = {str(n): (prompt(n), params(max_tokens=20, logprobs=5)) for n in LENGTHS}
    events = run(engine, requests)
    for key, (tokens, _) in requests.items():
        assert len(events[key]) == 20
        assert_matches_reference(name, tokens, events[key])


@pytest.mark.parametrize("name", ("llama", "mistral_window", "qwen3_moe", "qwen3_5", "glm5"))
def test_device_sampling_path_matches_reference(name):
    """Without logprobs the tokens never touch the host before they are fed back (overlapped execution)."""
    engine = Engine(config(name))
    requests = {str(n): (prompt(n, 1), params(max_tokens=40)) for n in LENGTHS}
    events = run(engine, requests, stagger=3)
    for key, (tokens, _) in requests.items():
        assert_matches_reference(name, tokens, events[key])
