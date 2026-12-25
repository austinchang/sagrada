"""Start, overload, failure and shutdown of the whole process tree."""
import json
import os
import signal
import subprocess
import sys
import threading
import time

import httpx
import pytest
from served import ROOT, Server, gone, served_model

HELLO = [{"role": "user", "content": "Hello"}]
LONG = dict(messages=HELLO, max_tokens=480, ignore_eos=True, temperature=0)


@pytest.fixture
def launch():
    """Starts servers and makes sure that none of them survives a failed test."""
    started = []

    def start(*options: str, **keywords) -> Server:
        started.append(Server(*options, **keywords))
        return started[-1]

    yield start
    for server in started:
        for pid in [*server.children(), server.process.pid] if server.process.poll() is None else ():
            os.kill(pid, signal.SIGKILL)
        server.process.wait()


def test_loading_overload_and_graceful_stop(launch):
    server = launch("--max-num-seqs", "2", "--max-waiting", "1", "--max-model-len", "4096", "--shutdown-timeout",
                    "300", wait=False)
    codes = set()
    while server.process.poll() is None:  # the port answers long before the model does
        try:
            response = server.http.get("/health")
        except httpx.TransportError:
            time.sleep(0.05)
            continue
        codes.add(response.status_code)
        if response.status_code == 200:
            break
        early = server.post("/v1/chat/completions", messages=HELLO)
        assert early.status_code in (200, 503) and (early.status_code == 200 or "loading" in early.text)
        time.sleep(0.05)
    assert codes == {200, 503}

    answers = []
    body = {**LONG, "max_tokens": 3000}
    threads = [threading.Thread(target=lambda: answers.append(server.post("/v1/chat/completions", **body)))
               for _ in range(3)]
    for thread in threads:
        thread.start()
    while server.metric("requests_running") + server.metric("requests_waiting") < 3:
        time.sleep(0.05)
    refused = server.post("/v1/chat/completions", **{**LONG, "stream": True})
    assert refused.status_code == 503 and refused.headers["retry-after"] and "overloaded" in refused.text

    # A stop signal lets the running requests finish and leaves no process behind.
    children = server.children()
    assert children
    server.process.send_signal(signal.SIGTERM)
    for thread in threads:
        thread.join()
    assert [a.status_code for a in answers] == [200, 200, 200]
    assert all(a.json()["usage"]["completion_tokens"] == 3000 for a in answers)
    assert server.stop(400) in (0, -signal.SIGTERM)
    assert gone(children)


@pytest.mark.parametrize("cards", [1, 2])
def test_loss_of_the_engine_ends_the_server(launch, cards):
    """Two cards also cover the worker processes, the collectives and constrained output across processes."""
    server = launch("--tensor-parallel-size", str(cards))
    schema = {"type": "object", "properties": {"n": {"type": "integer", "enum": [7]}}, "required": ["n"]}
    answer = server.chat(guided_json=schema, max_tokens=400, chat_template_kwargs={"enable_thinking": False})
    assert json.loads(answer["choices"][0]["message"]["content"]) == {"n": 7}
    assert (server.http.get("/version").json()["device"]["torch"])

    children = server.children()
    outcome = {}

    def ask() -> None:
        with server.http.stream("POST", "/v1/chat/completions", json={**LONG, "stream": True}) as response:
            outcome["lines"] = [line for line in response.iter_lines() if line.startswith("data: ")]

    thread = threading.Thread(target=ask)
    thread.start()
    time.sleep(0.5)
    victims = []
    for pid in children:
        with open(f"/proc/{pid}/cmdline", encoding="utf-8") as handle:
            if "spawn_main" in handle.read():
                victims.append(pid)
    os.kill(victims[-1], signal.SIGKILL)  # with two cards this is a worker, otherwise the engine itself
    thread.join(timeout=60)
    assert "stopped unexpectedly" in outcome["lines"][-2] and outcome["lines"][-1] == "data: [DONE]"
    assert server.process.wait(60) == 1, server.log
    assert "engine lost" in server.log
    assert gone(children)


def command(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "sagrada", *arguments], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": ROOT}, check=False)


@pytest.mark.parametrize("arguments,fragment", [
    (["/does/not/exist"], "config.json not found"),
    ([], "model directory is missing"),
    (["MODEL", "--tensor-parallel-size", "3"], "must be 1, 2, 4 or 8"),
    (["MODEL", "--tensor-parallel-size", "8"], "cannot be split over 8 cards"),
    (["MODEL", "--max-model-len", "99999"], "exceeds the model limit"),
    (["MODEL", "--block-size", "100"], "power of two"),
    (["MODEL", "--reasoning-parser", "magic"], "unknown parser"),
    (["MODEL", "--chat-template", "/no/such/file"], "not found"),
    (["MODEL", "--override-generation-config", '{"heat": 1}'], "does not know"),
])
def test_configuration_errors_are_short_and_immediate(arguments, fragment):
    done = command("serve", *[served_model() if a == "MODEL" else a for a in arguments])
    assert done.returncode == 2 and fragment in done.stderr, done.stderr
    assert "Traceback" not in done.stderr


def test_a_problem_found_by_the_engine_reaches_the_operator(launch):
    server = launch("--num-kv-blocks", "3", wait=False)
    assert server.process.wait(60) == 1
    assert "cannot hold one sequence" in server.log and "Traceback" not in server.log


def test_a_stop_signal_does_not_wait_forever(launch):
    """Requests that outlast the grace period end with an explanation, streamed or not."""
    server = launch("--max-model-len", "4096", "--shutdown-timeout", "1")
    outcome = {}

    def ask(stream: bool) -> None:
        body = {**LONG, "max_tokens": 4000, "stream": stream}
        if not stream:
            outcome[stream] = server.post("/v1/chat/completions", **body)
            return
        with server.http.stream("POST", "/v1/chat/completions", json=body) as response:
            outcome[stream] = [line for line in response.iter_lines() if line.startswith("data: ")]

    threads = [threading.Thread(target=ask, args=(stream,)) for stream in (True, False)]
    for thread in threads:
        thread.start()
    while server.metric("requests_running") < 2:
        time.sleep(0.05)
    children = server.children()
    server.process.send_signal(signal.SIGTERM)
    for thread in threads:
        thread.join(timeout=60)
    assert outcome[False].status_code == 503 and "shutting down" in outcome[False].text
    assert "shutting down" in outcome[True][-2] and outcome[True][-1] == "data: [DONE]"
    assert server.stop() in (0, -signal.SIGTERM) and "Traceback" not in server.log
    assert gone(children)


@pytest.mark.parametrize("cards", [1, 2])
def test_a_hanging_card_is_noticed(launch, cards):
    """A process that stands still reports no error. The server has to find out by itself, say so, and end."""
    server = launch("--tensor-parallel-size", str(cards), "--stall-timeout", "10", "--max-model-len", "4096")
    children = server.children()
    workers = [pid for pid in children if "spawn_main" in open(f"/proc/{pid}/cmdline", encoding="utf-8").read()]
    time.sleep(12)  # silence alone means nothing as long as there is nothing to do
    assert server.http.get("/health").status_code == 200 and server.metric("engine_stalled_seconds") == 0

    outcome = {}

    def ask() -> None:
        outcome["answer"] = server.post("/v1/chat/completions", **{**LONG, "max_tokens": 4000})

    thread = threading.Thread(target=ask)
    thread.start()
    while server.metric("requests_running") < 1:
        time.sleep(0.05)
    os.kill(workers[-1], signal.SIGSTOP)  # stands in for a driver call that never returns
    time.sleep(4)
    assert server.metric("engine_stalled_seconds") > 1 and server.http.get("/version").status_code == 200
    thread.join(timeout=60)
    assert outcome["answer"].status_code == 503
    assert server.process.wait(60) == 1
    assert "no progress for 10 s" in server.log
    if cards > 1:  # the engine itself still runs and shows that it waits for the card
        assert "Current thread" in server.log and "_receive" in server.log
    assert gone(children)
