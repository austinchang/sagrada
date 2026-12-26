"""Tokens guessed by the model's own prediction layer (Qwen4): they may change the speed, never the output."""
import functools
import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from sagrada.core.engine import Engine
from sagrada.model.checkpoint import CheckpointError
from sagrada.model.spec import UnsupportedModelError
from tests.helpers import config, model_dir, params, prompt, run, tokens_of

NAME = "qwen4_exp"


@functools.lru_cache(maxsize=None)
def drafting_model(with_weights: bool = True) -> str:
    """The small model with a prediction layer. It has the weights of an ordinary layer, so its guesses are poor."""
    source, path = model_dir(NAME), model_dir(NAME) + ("-mtp" if with_weights else "-mtp-empty")
    shutil.copytree(source, path, dirs_exist_ok=True)
    with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
        settings = json.load(handle)
    settings["mtp_num_hidden_layers"] = 1
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(settings, handle)
    if with_weights:
        tensors = load_file(os.path.join(source, "model.safetensors"))
        layer = max(int(name.split("layers.")[1].split(".")[0]) for name in tensors if ".indexer." in name)
        marker = f"layers.{layer}."
        for name in [name for name in tensors if marker in name]:
            tensors["mtp.layers.0." + name.split(marker)[1]] = tensors[name].clone()
        for name in [name for name in tensors if "hyper_connection_mixer." in name and "layers." not in name]:
            tensors["mtp.hyper_connection_mixer." + name.split("hyper_connection_mixer.")[1]] = tensors[name].clone()
        size, streams = settings["hidden_size"], settings["hc_count"]
        generator = torch.Generator().manual_seed(0)
        tensors["mtp.pre_fc_norm_embedding.weight"] = torch.zeros(size)
        tensors["mtp.pre_fc_norm_hidden.weight"] = torch.zeros(size * streams)
        for name in ("embedding", "hidden"):
            tensors[f"mtp.fc_{name}.weight"] = torch.randn(size, size, generator=generator) / size ** 0.5
        save_file(tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    return path


def requests(count: int = 6, **sampling) -> dict:
    return {str(k): (prompt(5 + 23 * k, seed=k), params(**{"max_tokens": 30 + k, **sampling})) for k in range(count)}


def outputs(events: dict) -> dict:
    return {key: tokens_of(value) for key, value in events.items()}


def drafting(**overrides) -> Engine:
    return Engine(config(NAME, model=drafting_model(), speculative_tokens=1, **overrides))


def guess_from(engine: Engine, known: dict, right) -> None:
    """Replaces the guesses by the true next tokens where ``right`` (number of outputs) says so, and else by others."""
    complete = engine.scheduler.complete

    def with_guesses(step, result):
        batch = step.plan.batches[result.index]
        if result.drafts is not None:
            for lane, sequence in enumerate(step.members[result.index]):
                if sequence is None or sequence.finished:
                    continue
                for ahead, place in ((1, lane), (2, len(result.drafts) // 2 + lane)):
                    if ahead == 2 and batch.kind != "decode":
                        continue
                    count = sequence.num_outputs + ahead
                    answer = known[sequence.request_id]
                    if count < len(answer):
                        result.drafts[place] = answer[count] if right(count) else (answer[count] + 1) % 100
        return complete(step, result)

    engine.scheduler.complete = with_guesses


@pytest.mark.parametrize("sampling", ({}, {"temperature": 0.8, "top_p": 0.9}), ids=("greedy", "sampled"))
@pytest.mark.parametrize("right", (None, lambda count: True, lambda count: False, lambda count: count % 3 != 0),
                         ids=("own", "right", "wrong", "mixed"))
def test_drafts_do_not_change_results(sampling, right):
    known = outputs(run(Engine(config(NAME)), requests(**sampling)))
    engine = drafting()
    if right is not None:
        guess_from(engine, known, right)
    assert outputs(run(engine, requests(**sampling), stagger=3)) == known
    stats = engine.stats()
    assert stats.drafted_tokens > 0
    if right is not None and right(1) and right(3):
        assert stats.accepted_tokens == stats.drafted_tokens
    if right is not None and not right(1):
        assert stats.accepted_tokens == 0


def test_drafts_with_preemption_and_prefix_cache():
    work = {str(k): (prompt(40) + prompt(10 + k, seed=k), params(max_tokens=60)) for k in range(6)}
    known = outputs(run(Engine(config(NAME)), work))
    engine = drafting(num_kv_blocks=24, max_model_len=256)
    guess_from(engine, known, lambda count: count % 4 != 0)
    for _ in range(2):  # the second time the prompts come from the prefix cache
        assert outputs(run(engine, work, stagger=2)) == known
    assert engine.stats().preemptions > 0


def test_host_sampling_goes_without_drafts():
    work = requests(3, logprobs=3)
    known = run(Engine(config(NAME)), work)
    found = run(drafting(), work)
    assert outputs(found) == outputs(known)


def test_stop_token_in_an_accepted_draft():
    work = requests(1, ignore_eos=False)
    known = outputs(run(Engine(config(NAME)), work))["0"]
    for stop in range(3, 7):
        eos = (known[stop],)
        engine = drafting()
        guess_from(engine, {"0": known}, lambda count: True)
        found = run(engine, work, eos=eos)["0"]
        assert tokens_of(found) == known[:known.index(known[stop]) + 1]
        assert found[-1].finish_reason is not None


def test_models_without_the_layer_are_refused():
    with pytest.raises(UnsupportedModelError):
        Engine(config("llama", speculative_tokens=1))
    with pytest.raises(CheckpointError):
        Engine(config(NAME, model=drafting_model(False), speculative_tokens=1))
