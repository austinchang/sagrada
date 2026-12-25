"""End-to-end behaviour of the engine on tiny models."""
import pytest
import torch
from helpers import VOCAB, assert_matches_reference, config, params, prompt, run, tokens_of

from sagrada.core.engine import Engine
from sagrada.core.sequence import EngineRequest, FinishReason

NAMES = ("llama", "mistral_window", "qwen3_5", "glm5")


@pytest.mark.parametrize("name", NAMES)
def test_prefix_cache_does_not_change_results(name):
    engine = Engine(config(name))
    shared = prompt(90)
    first = run(engine, {"a": (shared, params(max_tokens=24, logprobs=5))})
    follow_up = shared + tokens_of(first["a"]) + prompt(30, 9)
    again = run(engine, {"b": (follow_up, params(max_tokens=16, logprobs=5)),
                         "c": (shared[:70] + prompt(10, 3), params(max_tokens=16, logprobs=5))})
    assert engine.stats().cached_prompt_tokens >= 64
    assert_matches_reference(name, follow_up, again["b"])
    assert_matches_reference(name, shared[:70] + prompt(10, 3), again["c"])


@pytest.mark.parametrize("name", NAMES)
def test_preemption_does_not_change_results(name):
    engine = Engine(config(name, num_kv_blocks=18, max_model_len=256))
    requests = {str(i): (prompt(20 + 7 * i, i), params(max_tokens=60)) for i in range(6)}
    events = run(engine, requests)
    assert engine.stats().preemptions > 0
    for key, (tokens, _) in requests.items():
        assert_matches_reference(name, tokens, events[key])


def test_overlapped_and_lock_step_execution_agree():
    requests = {str(i): (prompt(5 + 13 * i, i), params(max_tokens=30, temperature=0.8, top_k=20, top_p=0.95))
                for i in range(8)}
    seeds = {key: 100 + index for index, key in enumerate(requests)}
    results = [run(Engine(config("llama", async_scheduling=overlap)), requests, seeds=seeds, stagger=2)
               for overlap in (True, False)]
    assert all(tokens_of(results[0][key]) == tokens_of(results[1][key]) for key in requests)


def test_seeded_output_does_not_depend_on_the_other_requests():
    engine = Engine(config("llama"))
    probe = (prompt(33), params(max_tokens=40, temperature=1.0, top_k=10))
    alone = run(engine, {"p": probe}, seeds={"p": 42})
    crowd = {"p": probe, "greedy": (prompt(50), params(max_tokens=40)),
             "plain": (prompt(12), params(max_tokens=40, temperature=1.2)),
             "full": (prompt(70), params(max_tokens=40, temperature=1.0, top_p=0.5)),
             "host": (prompt(25), params(max_tokens=40, temperature=1.0, repetition_penalty=1.3))}
    together = run(engine, crowd, seeds={"p": 42, "plain": 1, "full": 2, "host": 3}, stagger=1)
    other_seed = run(engine, {"p": probe}, seeds={"p": 43})
    assert tokens_of(alone["p"]) == tokens_of(together["p"]) != tokens_of(other_seed["p"])


def test_stop_conditions():
    engine = Engine(config("llama"))
    tokens = prompt(20)
    free = tokens_of(run(engine, {"a": (tokens, params(max_tokens=30))})["a"])
    stop = free[4]
    first = free.index(stop)
    by_id = run(engine, {"a": (tokens, params(max_tokens=30, stop_token_ids=(stop,)))})["a"]
    assert tokens_of(by_id) == free[:first + 1] and by_id[-1].finish_reason is FinishReason.STOP
    by_eos = run(engine, {"a": (tokens, params(max_tokens=30, ignore_eos=False))}, eos=(stop,))["a"]
    assert tokens_of(by_eos) == free[:first + 1]
    ignored = run(engine, {"a": (tokens, params(max_tokens=30))}, eos=(stop,))["a"]
    assert tokens_of(ignored) == free and ignored[-1].finish_reason is FinishReason.LENGTH
    held = run(engine, {"a": (tokens, params(max_tokens=30, ignore_eos=False, min_tokens=first + 5))}, eos=(stop,))["a"]
    assert stop not in tokens_of(held)[:first + 5]


def test_context_limit_ends_a_request():
    engine = Engine(config("llama", max_model_len=64))
    events = run(engine, {"a": (prompt(60), params(max_tokens=100))})["a"]
    assert len(events) == 4 and events[-1].finish_reason is FinishReason.LENGTH


def test_penalties_and_bias_follow_their_definition():
    engine = Engine(config("llama"))
    tokens = prompt(24)
    sampling = params(max_tokens=12, frequency_penalty=1.5, presence_penalty=0.7, repetition_penalty=1.4,
                      logit_bias={5: 3.0, 7: -100.0}, logprobs=0)
    got = tokens_of(run(engine, {"a": (tokens, sampling)})["a"])
    from helpers import reference
    seen, history = set(tokens), []
    for token in got:
        with torch.no_grad():
            logits = reference("llama")(torch.tensor([tokens + history])).logits[0, -1].double()
        logits[5] += 3.0
        logits[7] -= 100.0
        for t in seen:
            logits[t] = logits[t] / 1.4 if logits[t] > 0 else logits[t] * 1.4
        for t in set(history):
            logits[t] -= 1.5 * history.count(t) + 0.7
        assert float(logits[token]) >= float(logits.max()) - 2e-3
        history.append(token)
        seen.add(token)


def test_abort_returns_all_resources():
    engine = Engine(config("qwen3_5", num_kv_blocks=60))
    for index in range(10):
        engine.add_request(EngineRequest(str(index), prompt(40 + index), params(max_tokens=50), 0))
    for step in range(12):
        engine.step()
        if step % 2:
            engine.abort_request(str(step // 2))
    for index in range(10):
        engine.abort_request(str(index))
    while engine.has_work:
        assert not engine.step()
    engine.pool.check()
    assert engine.pool.num_free == engine.pool.num_usable and not engine.abort_request("0")


def test_non_finite_logits_fail_one_request_only(monkeypatch):
    engine = Engine(config("llama"))
    from sagrada.runner import model_runner
    original, calls = model_runner.ModelRunner._logits, []

    def poisoned(self, kind, bucket, h, last):
        logits = original(self, kind, bucket, h, last)
        calls.append(kind)
        if len(calls) == 6:
            logits = logits.clone()
            logits[0] = float("nan")
        return logits

    monkeypatch.setattr(model_runner.ModelRunner, "_logits", poisoned)
    requests = {k: (prompt(10 + i, i), params(max_tokens=15)) for i, k in enumerate("ab")}
    events = run(engine, requests)
    failed = [k for k in "ab" if events[k][-1].finish_reason is FinishReason.ERROR]
    assert len(failed) == 1 and "non-finite" in events[failed[0]][-1].error
    healthy = "b" if failed == ["a"] else "a"
    assert_matches_reference("llama", requests[healthy][0], events[healthy])


@pytest.mark.parametrize("name", ("llama", "mistral_window", "qwen3_moe", "qwen3_5_moe"))
def test_a_numerical_fault_stays_in_its_sequence(name):
    """One token gets NaN for an embedding, as after an overflow. Sequences with it fail; no other one notices."""
    engine = Engine(config(name, max_num_seqs=4, num_kv_blocks=60))
    runner = engine.executor.runner
    healthy = {str(n): (prompt(n, 5), params(max_tokens=20)) for n in (1, 5, 16, 33, 47, 60, 90, 130)}
    healthy["same start"] = (prompt(40, 5) + prompt(9, 6), params())
    clean = {key: tokens_of(events) for key, events in run(engine, healthy).items()}
    used = {token for key in healthy for token in healthy[key][0] + clean[key]}
    bad = next(token for token in range(3, VOCAB) if token not in used)
    row = runner.model.embedding[bad].clone()
    with torch.inference_mode():
        runner.model.embedding[bad] = float("nan")

    broken = {"middle": (prompt(40, 5) + [bad] + prompt(20, 5), params()), "alone": ([bad], params()),
              "later": (prompt(18, 5), params(logit_bias={bad: 100.0}))}  # generates it, so it fails while decoding
    order = ["1", "middle", "5", "16", "alone", "33", "later", "47", "60", "same start", "90", "130"]
    for stagger in (0, 2):
        engine.reset_prefix_cache()
        events = run(engine, {key: {**healthy, **broken}[key] for key in order}, stagger=stagger)
        for key in healthy:
            assert tokens_of(events[key]) == clean[key], key
        for key in broken:
            assert events[key][-1].finish_reason is FinishReason.ERROR and "non-finite" in events[key][-1].error, key
    # The scratch block and the scratch row are what other sequences read as padding.
    for layer, (first, second) in zip(engine.spec.layers, runner.caches):
        padding = (first[-1], second[-1]) if layer.mixer == "deltanet" else (first[:16], second[:16])
        assert all(torch.isfinite(part).all() for part in padding)

    # The fault was temporary. The prompt that failed must not be answered from what it left in the cache.
    with torch.inference_mode():
        runner.model.embedding[bad] = row
    again = run(engine, {"middle": broken["middle"]})["middle"]
    assert_matches_reference(name, broken["middle"][0], again)


def test_vocabulary_edges():
    """The largest token id and out-of-range ids in host-side options must not break anything."""
    engine = Engine(config("llama"))
    sampling = params(max_tokens=5, logit_bias={VOCAB - 1: 100.0, VOCAB + 5: 1.0}, stop_token_ids=(VOCAB + 9,))
    assert tokens_of(run(engine, {"a": ([VOCAB - 1] * 3, sampling)})["a"]) == [VOCAB - 1] * 5


@pytest.mark.parametrize("family", ("dense", "hybrid"))
def test_default_settings_under_load(tmp_path, family):
    """Block, batch and bucket sizes as in production; prompts from one token to most of the context."""
    from transformers import AutoModelForCausalLM

    from sagrada.config import EngineConfig
    from sagrada.tools.synthetic import VOCAB as LARGE_VOCAB
    from sagrada.tools.synthetic import write_checkpoint
    path = write_checkpoint(str(tmp_path / family), family)
    engine = Engine(EngineConfig(model=path, device="cpu", exec_mode="eager", max_model_len=4000, num_kv_blocks=60))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
    generator = torch.Generator().manual_seed(1)

    def noise(count: int) -> list[int]:
        return torch.randint(3, LARGE_VOCAB, (count,), generator=generator).tolist()

    def check(requests: dict, events: dict) -> None:
        for key, (tokens, sampling) in requests.items():
            generated = tokens_of(events[key])
            assert len(generated) == min(sampling.max_tokens, 4000 - len(tokens))
            with torch.no_grad():
                hidden = model.model(torch.tensor([tokens + generated])).last_hidden_state[0, len(tokens) - 1:-1]
                logits = model.lm_head(hidden).float()
            chosen = logits.gather(1, torch.tensor(generated).unsqueeze(1)).squeeze(1)
            assert float((logits.amax(-1) - chosen).max()) < 5e-3, key

    lengths = [1, 127, 128, 129, 3900, 640, 1500, 2100, 5, 900, 3000, 1100, 256, 2500, 60, 1300]
    common = noise(4000)
    requests = {}
    for index, length in enumerate(lengths):
        shared = length // 2 if index % 3 == 0 else 0
        requests[str(index)] = (common[:shared] + noise(length - shared), params(max_tokens=90 + 10 * index))
    events = run(engine, requests, stagger=1)
    assert engine.stats().preemptions > 0
    check(requests, events)

    # The next turn of a conversation continues from the cache.
    before = engine.stats().cached_prompt_tokens
    history = requests["15"][0] + tokens_of(events["15"])
    follow_up = {"next": (history + noise(40), params(max_tokens=20))}
    check(follow_up, run(engine, follow_up))
    assert engine.stats().cached_prompt_tokens - before >= 1200
