"""Compiled execution: every graph is captured whole, and nothing compiles once warm-up is over."""
import pytest
import torch
from helpers import assert_matches_reference, config, params, prompt, run

from sagrada.core.engine import Engine

SMALL = dict(exec_mode="compile", max_model_len=80, block_size=16, max_num_batched_tokens=32, max_num_seqs=3,
             max_prefill_seqs=2, num_kv_blocks=24)


@pytest.fixture(scope="module")
def counting_backend():
    from torch._dynamo.backends.common import aot_autograd
    from torch._dynamo.backends.registry import register_backend
    graphs = []

    def lower(gm, example_inputs):
        graphs.append([tuple(x.shape) for x in example_inputs if isinstance(x, torch.Tensor)])

        def execute(args):
            return torch.fx.Interpreter(gm).run(*args, enable_io_processing=False)

        execute._boxed_call = True
        return execute

    register_backend(name="sagrada_counting", compiler_fn=aot_autograd(fw_compiler=lower, bw_compiler=lower,
                                                                       keep_inference_input_mutations=True))
    return graphs


def load():
    requests = {str(n): (prompt(n), params(max_tokens=12)) for n in (1, 15, 16, 17, 31, 40, 60)}
    requests["top_k"] = (prompt(9), params(max_tokens=12, temperature=1.0, top_k=5))
    requests["full"] = (prompt(33), params(max_tokens=12, temperature=1.0, top_p=0.8))
    requests["plain"] = (prompt(5), params(max_tokens=12, temperature=1.0))
    requests["host"] = (prompt(20), params(max_tokens=12, frequency_penalty=0.5))
    return requests


@pytest.mark.parametrize("name", ("llama", "mistral_window", "qwen3_5_moe", "glm5", "qwen4_moe"))
def test_no_graph_is_compiled_while_serving(name, counting_backend):
    engine = Engine(config(name, compile_backend="sagrada_counting", **SMALL))
    warm = len(counting_backend)
    requests = load()
    for stagger in (0, 1, 3):
        events = run(engine, requests, stagger=stagger)
        for key, (tokens, sampling) in requests.items():
            if sampling.temperature == 0 and not sampling.needs_host:
                assert_matches_reference(name, tokens, events[key])
    assert len(counting_backend) == warm, f"compiled after warm-up: {counting_backend[warm:]}"
    assert engine.stats().late_compiles == 0


def test_layers_share_their_graphs(counting_backend):
    before = len(counting_backend)
    engine = Engine(config("llama", compile_backend="sagrada_counting", **SMALL))
    programs = engine.device.warmup["programs"]
    assert len(counting_backend) - before == programs, "each of the three layers was compiled separately"


def test_two_cards_compiled():
    engine = Engine(config("llama", tensor_parallel_size=2, **SMALL))
    try:
        requests = {str(n): (prompt(n), params(max_tokens=10)) for n in (1, 17, 40)}
        events = run(engine, requests)
        for key, (tokens, _) in requests.items():
            assert_matches_reference("llama", tokens, events[key])
        assert engine.stats().late_compiles == 0
    finally:
        engine.close()
