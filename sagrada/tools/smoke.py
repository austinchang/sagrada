"""``sagrada smoke``: two minutes of questions to a running server, right after a deployment."""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from sagrada.config import ConfigError

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
_SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "enum": ["Hsinchu", "Taoyuan"]},
                                            "count": {"type": "integer", "minimum": 0, "maximum": 99}},
           "required": ["city", "count"], "additionalProperties": False}


class _Server:

    def __init__(self, url: str, key: str | None, timeout: float):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        # The server is addressed directly, whatever proxy the environment is configured for.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open(self, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, headers=self.headers)
        try:
            return self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{path} answered HTTP {error.code}: {error.read()[:300].decode(errors='replace')}")
        except TimeoutError as error:  # connected, but slow; a failed connection arrives as URLError
            raise RuntimeError(f"{path} gave no answer within {self.timeout:g} s") from error
        except OSError as error:
            raise ConfigError(f"{self.url} cannot be reached: {error}") from error

    def json(self, path: str, body: dict | None = None) -> dict:
        with self.open(path, body) as response:
            return json.load(response)

    def stream(self, path: str, body: dict) -> list[dict]:
        with self.open(path, {**body, "stream": True}) as response:
            lines = [line.decode().strip() for line in response]
        events = [line[6:] for line in lines if line.startswith("data: ")]
        if not events or events[-1] != "[DONE]":
            raise RuntimeError("the stream ended without [DONE]")
        return [json.loads(event) for event in events[:-1]]


def run(url: str, model: str | None, key: str | None, timeout: float, report: Callable[[str, str, str], None]) -> None:
    """Reports (status, name, detail) for every check. Raises ConfigError if the server cannot be reached."""
    server = _Server(url, key, timeout)
    try:
        entries = server.json("/v1/models")["data"]
    except RuntimeError as error:  # wrong key, or something else that listens on this port
        report(FAIL, "models", str(error))
        return
    names = [entry["id"] for entry in entries]
    context = entries[0].get("max_model_len") or 8192
    model = model or names[0]
    report(PASS if model in names else FAIL, "models", ", ".join(names))
    if model not in names:
        return
    base = {"model": model, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

    def check(name: str, action: Callable[[], tuple[str, str]]) -> None:
        try:
            status, detail = action()
        except ConfigError:
            raise
        except Exception as error:  # noqa: BLE001 - the other checks are still of interest
            status, detail = FAIL, f"{type(error).__name__}: {error}"
        report(status, name, detail)

    question = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]
    seen: dict[str, str] = {}

    def answer() -> tuple[str, str]:
        choice = server.json("/v1/chat/completions", {**base, "messages": question, "max_tokens": 64})["choices"][0]
        seen["text"] = choice["message"]["content"] or ""
        sensible = "42" in seen["text"]
        return PASS if sensible else WARN, repr(seen["text"][:80]) + ("" if sensible else " - expected 42")

    def streaming() -> tuple[str, str]:
        events = server.stream("/v1/chat/completions", {**base, "messages": question, "max_tokens": 64,
                                                        "stream_options": {"include_usage": True}})
        text = "".join(c["delta"].get("content") or "" for e in events for c in e["choices"])
        if not events[-1].get("usage"):
            return FAIL, "the last event has no usage"
        same = text == seen.get("text")
        return PASS if same else WARN, f"{len(events)} events" + ("" if same else ", text differs from the plain answer")

    def constrained() -> tuple[str, str]:
        choice = server.json("/v1/chat/completions", {
            **base, "messages": [{"role": "user", "content": "Pick a city and a number of machines, as JSON."}],
            "max_tokens": 600, "response_format": {"type": "json_schema", "json_schema": {
                "name": "pick", "schema": _SCHEMA}}})["choices"][0]
        value = json.loads(choice["message"]["content"])
        good = (set(value) == {"city", "count"} and value["city"] in _SCHEMA["properties"]["city"]["enum"]
                and isinstance(value["count"], int))
        return PASS if good else FAIL, json.dumps(value)

    def cache() -> tuple[str, str]:
        lines = min(80, context // 24)  # several KV blocks, whatever the tokenizer makes of it
        text = " ".join(f"Station {i} reports status {i * 7 % 10}." for i in range(lines))
        body = {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0}
        server.json("/v1/completions", body)
        usage = server.json("/v1/completions", body)["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return PASS if cached else WARN, f"{cached} of {usage['prompt_tokens']} prompt tokens reused"

    def crowd() -> tuple[str, str]:
        def one(index: int) -> int:
            body = {"model": model, "prompt": f"Request number {index}:", "max_tokens": 32, "ignore_eos": True}
            return server.json("/v1/completions", body)["usage"]["completion_tokens"]

        with ThreadPoolExecutor(16) as pool:
            counts = list(pool.map(one, range(16)))
        return PASS if counts == [32] * 16 else FAIL, f"{sum(counts)} tokens for 16 simultaneous requests"

    def counters() -> tuple[str, str]:
        with server.open("/metrics") as response:
            text = response.read().decode()

        def value(pattern: str) -> float:
            return sum(float(number) for number in re.findall(rf"^{pattern}\S* (\S+)$", text, flags=re.M))

        late, errors = value("sagrada_graphs_compiled_after_warmup"), value(r'sagrada_requests_total\{.*reason="error"')
        detail = f"{late:.0f} graphs compiled after warm-up, {errors:.0f} failed requests"
        return FAIL if errors else WARN if late else PASS, detail

    check("chat", answer)
    check("streaming", streaming)
    check("JSON schema", constrained)
    check("prefix cache", cache)
    check("16 at once", crowd)
    if "sagrada" in str(server.json("/version")):
        check("counters", counters)


def main(args: argparse.Namespace) -> int:
    statuses = []

    def show(status: str, name: str, detail: str) -> None:
        statuses.append(status)
        print(f"[{status}] {name}: {detail}", flush=True)

    run(args.url, args.model, (os.environ.get("SAGRADA_API_KEY") or "").split(",")[0] or None, args.timeout, show)
    print(f"\n{statuses.count(PASS)} passed, {statuses.count(WARN)} warnings, {statuses.count(FAIL)} failed")
    return 1 if FAIL in statuses else 0
