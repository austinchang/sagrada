"""Several cards must give the same answer as one."""
import pytest
from helpers import assert_matches_reference, config, params, prompt, run, tokens_of

from sagrada.core.engine import Engine

LENGTHS = (1, 16, 17, 65, 150)


@pytest.mark.parametrize("name,cards", [("llama_bias", 2), ("mistral_window", 2), ("qwen3_moe", 4), ("qwen3_5", 2),
                                        ("qwen3_5_moe", 4), ("qwen3", 8), ("glm5", 2), ("glm5", 4)])
def test_cards_agree_with_reference(name, cards):
    """qwen3 on 8 cards has fewer KV heads (4) than cards, so neighbours share a head."""
    engine = Engine(config(name, tensor_parallel_size=cards))
    try:
        requests = {f"{n}{kind}": (prompt(n), params(max_tokens=12, logprobs=3 if kind == "h" else None))
                    for n in LENGTHS for kind in "hd"}
        requests["sampled"] = (prompt(40), params(max_tokens=12, temperature=0.9, top_p=0.9))
        events = run(engine, requests, seeds={"sampled": 7})
    finally:
        engine.close()
    for key, (tokens, sampling) in requests.items():
        if sampling.temperature == 0:
            assert_matches_reference(name, tokens, events[key])
    single = Engine(config(name))
    alone = run(single, {"sampled": requests["sampled"]}, seeds={"sampled": 7})
    assert tokens_of(alone["sampled"]) == tokens_of(events["sampled"])
