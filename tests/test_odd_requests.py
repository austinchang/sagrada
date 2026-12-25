"""Whatever a request contains: it is answered or refused with a reason, and it never harms the engine."""
import json
import random
import threading

import httpx
import pytest
from served import KEY, Server

HALF = "\ud83d"  # what is left when a JavaScript program cuts a text in the middle of an emoji


@pytest.fixture(scope="module")
def server():
    running = Server("--max-num-seqs", "8")
    yield running
    assert running.process.poll() is None and running.metric("requests_running") == 0
    assert "Traceback" not in running.log
    running.stop()


def send(server, path: str, body, client: httpx.Client | None = None) -> httpx.Response:
    content = body if isinstance(body, bytes) else json.dumps(body).encode()  # json.dumps also writes NaN and halves
    return (client or server.http).post(path, content=content, headers={"Content-Type": "application/json"})


def check(answer: httpx.Response, body) -> int:
    """Returns the status. A stream has to end properly, too."""
    assert answer.status_code == 200 or 400 <= answer.status_code < 500, (body, answer.text)
    if answer.status_code != 200:
        assert answer.json()["error"]["message"], body
    elif "text/event-stream" in answer.headers["content-type"]:
        assert answer.text.endswith("data: [DONE]\n\n") and '"code":500' not in answer.text, (body, answer.text)
    return answer.status_code


def user(content) -> list[dict]:
    return [{"role": "user", "content": content}]


@pytest.mark.parametrize("path,body,status", [
    ("completions", dict(prompt="Hi", top_k=2**31), 200),
    ("completions", dict(prompt="Hi", top_k=2**64), 200),
    ("completions", dict(prompt="Hi", seed=2**64 - 1, n=2), 200),
    ("completions", dict(prompt="Hi", seed=2**64), 400),
    ("completions", dict(prompt="Hi", stop_token_ids=[2**40, -1], min_tokens=2), 200),
    ("completions", dict(prompt="Hi", logit_bias={str(2**40): 5, "-1": 5}), 200),
    ("completions", dict(prompt="Hi", logit_bias={str(token): -100 for token in range(384)}), 200),
    ("completions", dict(prompt="Hi", repetition_penalty=1e-45), 400),
    ("completions", dict(prompt="Hi", temperature=float("nan")), 400),
    ("completions", dict(prompt="Hi", temperature=1e-320, top_p=1e-320, min_p=1e-320), 200),
    ("completions", dict(prompt="cut " + HALF), 200),
    ("completions", dict(prompt="Hi", model=HALF), 404),
    ("completions", dict(prompt="Hi", cache_salt=HALF, stop=[HALF]), 200),
    ("chat/completions", dict(messages=user("cut " + HALF)), 200),
    ("chat/completions", dict(messages=user([{"type": "text", "text": HALF + "x"}])), 200),
    ("chat/completions", dict(messages=[{"role": "assistant", "tool_calls": [None]}]), 400),
    ("chat/completions", dict(messages=[{"role": "assistant", "tool_calls": "x"}]), 400),
    ("chat/completions", dict(messages=[{"role": "assistant", "tool_calls": [{"function": {"name": 5}}]}]), 400),
    # The answer is complete after one token, and no other token may follow.
    ("chat/completions", dict(messages=user("Hi"), guided_choice=["a"], min_tokens=5), 200),
    # Every token would end the answer, and none may.
    ("completions", dict(prompt="Hi", stop_token_ids=list(range(384)), min_tokens=3), 400),
])
def test_found_by_random_requests(server, path, body, status):
    for stream in (False, True):
        answer = send(server, f"/v1/{path}", {"max_tokens": 8, **body, "stream": stream})
        checked = check(answer, body)
        # A contradiction only shows while tokens are generated; a stream has begun by then and carries the error.
        assert checked == status or (stream and '"code":400' in answer.text), answer.text


def test_other_endpoints(server):
    for path, body, status in (("/detokenize", {"tokens": [-1]}, 400), ("/detokenize", {"tokens": [2**40]}, 400),
                               ("/detokenize", {"tokens": []}, 200), ("/tokenize", {"prompt": HALF}, 200),
                               ("/tokenize", {"messages": [{}]}, 400), ("/tokenize", b"null", 400),
                               ("/v1/completions", b"[" * 100_000, 400), ("/v1/completions", b'{"a":' * 50_000, 400),
                               ("/v1/completions", b"\xff\xfe", 400), ("/v1/chat/completions", b'"x"', 400)):
        assert check(send(server, path, body), body) == status, body[:50] if isinstance(body, bytes) else body


ODD = [None, True, 0, -1, 2**31, 2**64, 10**400, 1.5, float("nan"), float("inf"), "", "a", "\0", HALF, [], [None], {},
       {"a": 1}, [1, 2], [2**40], {"type": "json_object"}, {"type": "json_schema"}, "auto", "required", "low",
       {"type": "json_schema", "json_schema": {"schema": {"$ref": "#/nowhere"}}}, {"type": "function"},
       [{"type": "function", "function": {"name": "f", "parameters": "x"}}], {"include_usage": True}, {"5": 1e9}]
NUMBERS = [0, 1, 2, 64, 384, 2**31 - 1, 2**31, 2**63, 2**64, -1, 1e-320, 1e-45, 0.5, 1.0, 2.0]
SCHEMAS = [{"type": "object"}, {"type": "string", "maxLength": 3}, {"enum": ["a", 1]}, {"minimum": 5, "maximum": 4},
           {"$defs": {"n": {"properties": {"n": {"$ref": "#/$defs/n"}}}}, "$ref": "#/$defs/n"}, True, False, {"not": {}}]
FIELDS = {**{name: NUMBERS for name in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty",
                                        "frequency_penalty", "repetition_penalty", "min_tokens", "logprobs", "priority")},
          "n": [1, 3, 0], "stop": ["a", ["a", " "], [""], "\ufffd"], "stop_token_ids": [[2], list(range(384))],
          "ignore_eos": [True, False], "logit_bias": [{"5": 100}, {"5": -100, "384": 1}], "guided_json": SCHEMAS,
          "guided_regex": ["a*", "(a|b){3}", "(", "", "(?=a)b"], "guided_choice": [["a", "b"], [], [""], ["中文"]],
          "guided_grammar": ['root ::= "a"', "nope"], "cache_salt": ["", "é"], "include_stop_str_in_output": [True],
          "tools": [[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]],
          "tool_choice": ["auto", "required", "none"], "chat_template_kwargs": [{"enable_thinking": True}, {"a": 1}],
          "response_format": [{"type": "json_object"}, {"type": "text"}], "echo": [True], "top_logprobs": [1, 21]}


def test_random_requests(server):
    failures, counts = [], {200: 0, "refused": 0}

    def work(seed: int) -> None:
        source = random.Random(seed)
        try:
            with httpx.Client(base_url=server.url, headers={"Authorization": f"Bearer {KEY}"}, timeout=60,
                              trust_env=False) as client:
                for _ in range(150):
                    chat = source.random() < 0.5
                    body = {"messages": user("Hi")} if chat else {"prompt": source.choice(["Hi", [1, 2], ["a", "b"]])}
                    body.update(max_tokens=source.choice([1, 3, 20]), stream=source.random() < 0.3)
                    for name in source.sample(list(FIELDS), source.randint(1, 3)):
                        body[name] = source.choice(ODD if source.random() < 0.2 else FIELDS[name])
                    path = "/v1/chat/completions" if chat else "/v1/completions"
                    status = check(send(server, path, body, client), body)
                    counts[status if status == 200 else "refused"] += 1
        except Exception as error:  # noqa: BLE001 - shown by the test itself
            failures.append(error)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise failures[0]
    assert counts[200] > 200 and counts["refused"] > 200, counts
    assert send(server, "/v1/completions", {"prompt": "Hi", "max_tokens": 3}).status_code == 200
