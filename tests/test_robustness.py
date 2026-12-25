"""One request, however odd, must neither stop the engine nor hold up the others."""
import threading
import time

import pytest
from helpers import assert_matches_reference, config, params, prompt, run, tokens_of
from served import Server, served_model

from sagrada import guides
from sagrada.core.engine import Engine
from sagrada.core.sequence import EngineRequest, FinishReason
from sagrada.guides import GuideCompiler, parse_guide


def collect(engine: Engine, events: dict[str, list], until) -> None:
    deadline = time.monotonic() + 60
    while not until():
        assert time.monotonic() < deadline
        for event in engine.step():
            events.setdefault(event.request_id, []).append(event)


@pytest.mark.parametrize("cards", [1, 2])
def test_a_constraint_that_never_gets_ready_fails_alone(monkeypatch, cards):
    """Compiling cannot be interrupted, so its thread stays busy; everybody else has to get along without it."""
    if cards > 1:  # the compiler runs in the first card's process, out of reach of monkeypatch
        slow = ("json_schema", {"type": "string", "enum": [f"value-{i}-{'x' * (i % 30)}" for i in range(8500)]})
        limit = 5.0
    else:
        release, real = threading.Event(), GuideCompiler._compile
        slow, limit = ("choice", ["never"]), 1.0

        def compile_slowly(self, grammar, never=parse_guide(*slow)[1]):
            if grammar == never:
                release.wait(60)
            return real(self, grammar)

        monkeypatch.setattr(GuideCompiler, "_compile", compile_slowly)
    monkeypatch.setattr(guides, "COMPILE_LIMIT_S", limit)
    model = served_model() if cards > 1 else config("qwen3").model
    engine = Engine(config("qwen3", model=model, tokenizer=served_model(), tensor_parallel_size=cards))
    try:
        engine.executor.load_guides()
        time.sleep(4)
        events: dict[str, list] = {}
        jobs = {"slow": params(max_tokens=30, guide=parse_guide(*slow)),
                "quick": params(max_tokens=30, guide=parse_guide("choice", ["yes", "no"]), ignore_eos=False),
                "free": params(max_tokens=30)}
        for key, sampling in jobs.items():
            engine.add_request(EngineRequest(key, prompt(20), sampling, 0, (2,)))
        collect(engine, events, lambda: {"quick", "free"} <= {k for k, e in events.items() if e[-1].finish_reason})
        assert "slow" not in events, "the others had to wait for the slow constraint"
        assert events["quick"][-1].finish_reason is FinishReason.STOP and len(events["free"]) == 30
        collect(engine, events, lambda: "slow" in events)
        [event] = events["slow"]
        assert event.finish_reason is FinishReason.ERROR and event.refused and "too complex" in event.error
        assert not engine.has_work and not engine._preparing and engine.pool.num_free == engine.pool.num_usable
    finally:
        if cards == 1:
            release.set()
        engine.close()


def test_an_unexpected_error_while_sampling_fails_alone(monkeypatch):
    engine = Engine(config("llama"))
    sampler = engine.executor.runner.host_sampler
    real = sampler.sample

    def sample(request_id, logits):
        if request_id == "odd" and sampler._states[request_id].num_outputs == 3:
            raise ZeroDivisionError("nobody expected this")
        return real(request_id, logits)

    monkeypatch.setattr(sampler, "sample", sample)
    requests = {key: (prompt(30, seed), params(max_tokens=12, logprobs=3)) for seed, key in enumerate(("odd", "b", "c"))}
    events = run(engine, requests)
    assert events["odd"][-1].error == "internal error while sampling" and len(events["odd"]) == 4
    for key in ("b", "c"):
        assert len(tokens_of(events[key])) == 12
        assert_matches_reference("llama", requests[key][0], events[key])


def test_a_request_the_engine_chokes_on_is_refused(monkeypatch):
    """Whatever goes wrong while a request is taken in, the engine goes on and keeps nothing of it."""
    from sagrada.core import service

    engine = Engine(config("llama"))
    sent = []
    connection = type("Connection", (), {"send": lambda self, message: sent.append(message)})()
    broken = EngineRequest("broken", prompt(10), params(), 0)
    broken.params = params(guide=("key", "not a grammar"))
    monkeypatch.setattr(engine.executor, "prepare_guide", lambda guide: 1 / 0)
    assert service._handle(engine, connection, ("add", broken))
    kind, request_id, error = sent[0]
    assert (kind, request_id) == ("rejected", "broken") and "ZeroDivisionError" in str(error)
    assert not engine.has_work and not engine.scheduler.sequences
    assert len(run(engine, {"next": (prompt(10), params())})["next"]) == 16


def test_long_texts_do_not_stop_the_others():
    """Turning megabytes of text into tokens takes seconds, and must not happen where all answers are sent."""
    server = Server()
    try:
        text, answers = "The quick brown fox jumps over the lazy dog. " * 150_000, []
        thread = threading.Thread(target=lambda: answers.append(server.post("/tokenize", prompt=text)))
        started = time.monotonic()
        thread.start()
        slowest = 0.0
        while thread.is_alive():
            before = time.monotonic()
            assert server.http.get("/health").status_code == 200
            slowest = max(slowest, time.monotonic() - before)
            time.sleep(0.01)
        took = time.monotonic() - started
        assert answers[0].status_code == 200 and answers[0].json()["count"] > 1_000_000
        assert slowest < took / 3, f"the server was silent for {slowest:.1f} s of {took:.1f} s"
    finally:
        server.stop()
