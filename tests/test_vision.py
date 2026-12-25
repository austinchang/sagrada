"""Pictures: the encoder, their place in the prompt, caches, and the way through the API."""
import base64

import pytest
from helpers import (IMAGE, SEEING_MODELS, assert_matches_reference, config, params, picture, prompt, run, tokens_of,
                     with_pictures)
from test_hpu_path import on_simulated_card

from sagrada.core.engine import Engine
from sagrada.core.params import RequestError
from sagrada.core.sequence import EngineRequest
from sagrada.images import image_processor
from sagrada.model.spec import load_spec
from sagrada.server.chat import Prompter

A, B, C = picture(100, 60, 1), picture(47, 160, 2), picture(16, 16, 3)


def requests_with_pictures(name: str) -> dict[str, tuple[list[int], list, list[bytes]]]:
    """name -> tokens, prepared pictures, files"""
    cases = {"three": [5, A, 11, B, C, 3], "first": [C, 20], "last": [30, B], "text": [40], "again": [9, A, 2]}
    return {key: (*with_pictures(name, parts), [part for part in parts if isinstance(part, bytes)])
            for key, parts in cases.items()}


def check(name: str, engine: Engine, cases: dict, tolerance: float = 2e-3, max_tokens: int = 12, **options) -> None:
    events = run(engine, {key: (tokens, params(max_tokens=max_tokens, logprobs=5))
                          for key, (tokens, _, _) in cases.items()},
                 images={key: images for key, (_, images, _) in cases.items()}, **options)
    for key, (tokens, _, files) in cases.items():
        assert all(event.error is None for event in events[key])
        assert_matches_reference(name, tokens, events[key], tolerance, files)


@pytest.mark.parametrize("name", SEEING_MODELS)
def test_same_answers_as_the_reference(name):
    """Prompts longer than a step, so that pictures are cut; the second time everything comes from the caches."""
    engine = Engine(config(name, max_num_batched_tokens=32))
    cases = requests_with_pictures(name)
    check(name, engine, cases, stagger=1)
    cached = engine.stats().cached_prompt_tokens
    check(name, engine, cases)
    assert engine.stats().cached_prompt_tokens > cached


@pytest.mark.parametrize("name", ("qwen3_vl", "qwen4_moe_vl"))
def test_preemption(name):
    engine = Engine(config(name, num_kv_blocks=14, max_model_len=160))
    check(name, engine, requests_with_pictures(name), max_tokens=45)
    assert engine.stats().preemptions > 0


def test_the_prefix_cache_tells_pictures_apart():
    """The tokens of two pictures of one size are the same, what they show is not."""
    engine = Engine(config("qwen3_vl"))
    files = [picture(96, 96, seed) for seed in (1, 2)]
    cases = [with_pictures("qwen3_vl", [20, file, 10]) for file in files]
    assert cases[0][0] == cases[1][0]
    for (tokens, images), file in zip(cases, files):
        events = run(engine, {"a": (tokens, params(logprobs=5))}, images={"a": images})["a"]
        assert_matches_reference("qwen3_vl", tokens, events, files=[file])


@pytest.mark.parametrize("name", ("qwen3_5_moe_vl", "qwen4_moe_vl"))
def test_two_cards(name):
    with_two = Engine(config(name, tensor_parallel_size=2))
    try:
        check(name, with_two, requests_with_pictures(name))
    finally:
        with_two.close()


def test_a_text_model_refuses_pictures():
    tokens, images = with_pictures("qwen3_vl", [5, C])
    with pytest.raises(RequestError):
        Engine(config("llama")).add_request(EngineRequest("a", tokens, params(), 0, (), images=images))


SERVE = """
import json
from helpers import *
from test_vision import requests_with_pictures
name = %r
engine = Engine(config(name, device="hpu", dtype="bfloat16", max_model_len=112, block_size=16, max_num_batched_tokens=32,
                       max_num_seqs=3, max_prefill_seqs=2, num_kv_blocks=None, exec_mode="compile"))
cases = requests_with_pictures(name)
events = run(engine, {key: (tokens, params(max_tokens=10)) for key, (tokens, _, _) in cases.items()}, stagger=2,
             images={key: images for key, (_, images, _) in cases.items()})
gap = 0.0
for key, (tokens, _, files) in cases.items():
    generated = tokens_of(events[key])
    assert len(generated) == 10, events[key][-1].error
    whole = tokens + generated
    table = reference_with_pictures(name, whole, files) if files else reference_logprobs(name, whole)
    for i, token in enumerate(generated):
        row = table[len(tokens) - 1 + i]
        if not row[0].isnan():
            gap = max(gap, float(row.max() - row[token]))
print(json.dumps(dict(gap=gap, late=engine.stats().late_compiles, **engine.device.description)))
"""


@pytest.mark.parametrize("name", ("qwen3_vl", "qwen4_moe_vl"))
def test_on_a_simulated_card(name):
    """In BF16, compiled, and without any graph after warm-up."""
    outcome = on_simulated_card(SERVE % name)
    assert outcome["device"] == "hpusim" and outcome["late"] == 0
    assert outcome["gap"] < 0.4


# --- the way through the API ------------------------------------------------------------------------------------------


def data_url(file: bytes, kind: str = "png") -> str:
    return f"data:image/{kind};base64,{base64.b64encode(file).decode()}"


@pytest.fixture(scope="module")
def prompter():
    from served import served_model
    settings = config("qwen4_moe_vl")
    return Prompter(served_model(), False, None, None, image_processor(settings, load_spec(settings.model)))


def test_placeholders_become_pictures(prompter):
    tokens, images = prompter.with_pictures([5, IMAGE, 6, IMAGE, 7], [data_url(A), data_url(picture(64, 48, 1, "JPEG"),
                                                                                         "jpeg")])
    assert [tokens[image.start:image.stop] for image in images] == [[IMAGE] * image.tokens for image in images]
    assert [token for token in tokens if token != IMAGE] == [5, 6, 7]
    assert len(tokens) == 3 + sum(image.tokens for image in images)


@pytest.mark.parametrize("url", ["http://169.254.169.254/latest", "https://example.com/a.png", "file:///etc/passwd",
                                 "data:image/png;base64,@@", "data:text/html;base64,AAAA", "",
                                 data_url(b"not a picture"), data_url(A[:60])])
def test_bad_pictures_are_the_clients_mistake(prompter, url):
    with pytest.raises(RequestError):
        prompter.with_pictures([IMAGE], [url])


@pytest.mark.parametrize("urls", [[], [data_url(C)] * 2])
def test_as_many_placeholders_as_pictures(prompter, urls):
    """A client that writes the placeholder's token into its text must not get at another request's picture."""
    with pytest.raises(RequestError):
        prompter.with_pictures([5, IMAGE, 6], urls)
