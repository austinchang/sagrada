"""``sagrada soak``: hours of mixed load against a running server, watching for what only shows up with time.

A short test finds wrong answers and crashes. Memory that is never given back, KV blocks that get lost, graphs that are
compiled again, speed that decays and answers that start to drift need many hours and a load that is as untidy as real
use: short and long prompts, streams that are abandoned half-way, constrained output, sampling with penalties, requests
that are refused.

Answers are checked against the server's own answers from before the load. The comparison is made on probabilities, with
a tolerance: which requests share a batch changes the rounding, so the same prompt may legitimately end in another
word, but never with clearly different probabilities.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field

from sagrada.config import ConfigError
from sagrada.log import get_logger

logger = get_logger(__name__)

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
LOGPROB_TOLERANCE = 0.5
SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 20}, "count": {"type": "integer"},
                                           "kind": {"enum": ["a", "b"]}},
          "required": ["city", "count", "kind"], "additionalProperties": False}
# What the clients do, with relative frequencies.
ACTIONS = {"check": 30, "stream": 25, "abandon": 15, "sampled": 12, "json": 10, "refused": 8}


class Unexpected(RuntimeError):
    """The server did something it should not have done."""


@dataclass
class Known:
    """A prompt with the answer the server gave before the load began."""
    prompt: list[int]
    tokens: list[str]
    top: list[dict[str, float]]


@dataclass
class Sample:
    seconds: float
    values: dict[str, float]


@dataclass
class Record:
    counts: Counter = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)
    worst: float = 0.0
    checks: int = 0
    samples: list[Sample] = field(default_factory=list)
    # (time, seconds per output token) of every completed stream
    pace: list[tuple[float, float]] = field(default_factory=list)


def difference(known: Known, tokens: list[str], top: list[dict[str, float]]) -> float:
    """Largest difference between the log-probabilities, up to the first token at which the texts part.

    From there on the answers continue different texts and cannot be compared.
    """
    largest = 0.0
    for index, (before, after) in enumerate(zip(known.top, top)):
        for token in before.keys() & after.keys():
            largest = max(largest, abs(before[token] - after[token]))
        ours, theirs = tokens[index], known.tokens[index]
        if ours != theirs:
            # Both had to be close candidates, or one of the two answers is wrong.
            return max(largest, before[theirs] - before.get(ours, min(before.values())))
    return largest


class Soak:

    def __init__(self, args: argparse.Namespace, session):
        self.args = args
        self.session = session
        self.base = args.url.rstrip("/")
        self.random = random.Random(args.seed)
        self.record = Record()
        self.known: list[Known] = []
        self.text: list[int] = []
        self.model = ""
        self.context = self.limit = 0
        self.chat = False
        self.started = 0.0

    # --- requests ------------------------------------------------------------------------------------------------

    async def post(self, path: str, body: dict, expect: int = 200) -> dict:
        async with self.session.post(self.base + path, json={"model": self.model, **body}) as response:
            text = await response.text()
            if response.status != expect:
                raise Unexpected(f"{path} answered HTTP {response.status} instead of {expect}: {text[:200]}")
            return json.loads(text)

    async def metrics(self) -> dict[str, float]:
        values: dict[str, float] = {}
        async with self.session.get(self.base + "/metrics") as response:
            for line in (await response.text()).splitlines():
                match = re.fullmatch(r"sagrada_(\w+)\{(.*)\} (\S+)", line)
                if match and "le=" not in match[2]:
                    process = re.search(r'process="(\w+)"', match[2])
                    name = match[1] + (f":{process[1]}" if process else "")
                    values[name] = values.get(name, 0.0) + float(match[3])
        return values

    def prompt(self, longest: int) -> list[int]:
        """Mostly short, sometimes as long as allowed."""
        length = max(1, min(longest, int(longest**self.random.random())))
        start = self.random.randrange(len(self.text) - length)
        return self.text[start:start + length]

    async def ask_known(self, prompt: list[int]) -> tuple[list[str], list[dict[str, float]]]:
        answer = await self.post("/v1/completions", {"prompt": prompt, "max_tokens": 8, "temperature": 0,
                                                     "logprobs": 5, "ignore_eos": True})
        found = answer["choices"][0]["logprobs"]
        return found["tokens"], found["top_logprobs"]

    # --- actions -------------------------------------------------------------------------------------------------

    async def check(self) -> None:
        known = self.random.choice(self.known)
        off = difference(known, *await self.ask_known(known.prompt))
        self.record.checks += 1
        self.record.worst = max(self.record.worst, off)
        if off > LOGPROB_TOLERANCE:
            raise Unexpected(f"the answer to a prompt of {len(known.prompt)} tokens has changed: log-probabilities are "
                             f"off by {off:.2f}")

    async def stream(self, stop_after: int | None = None) -> None:
        prompt = self.prompt(self.context // 2)
        wanted = self.random.randint(1, max(2, min(400, self.context // 4)))
        body = {"model": self.model, "prompt": prompt, "max_tokens": wanted, "ignore_eos": True, "stream": True,
                "temperature": self.random.choice((0, 0.7, 1.0)), "stream_options": {"include_usage": True}}
        events, tokens, first, last = 0, 0, None, None
        async with self.session.post(self.base + "/v1/completions", json=body) as response:
            if response.status != 200:
                raise Unexpected(f"a stream was refused with HTTP {response.status}: {(await response.text())[:200]}")
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                event = json.loads(line[5:])
                if "error" in event:
                    raise Unexpected(f"a stream broke off: {event['error']}")
                tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
                last = time.perf_counter()
                first = first or last
                events += 1
                if stop_after is not None and events >= stop_after:
                    response.close()  # gone without a word, like a closed browser tab
                    return
        if stop_after is None and tokens != wanted:
            raise Unexpected(f"a stream ended after {tokens} of {wanted} tokens")
        if tokens > 8:
            self.record.pace.append((time.monotonic() - self.started, (last - first) / (tokens - 1)))

    async def abandon(self) -> None:
        await self.stream(stop_after=self.random.randint(1, 20))

    async def sampled(self) -> None:
        count = self.random.randint(1, 3)
        answer = await self.post("/v1/completions", {
            "prompt": self.prompt(self.context // 4), "max_tokens": 24, "ignore_eos": True, "n": count,
            "temperature": 1.2, "top_p": 0.9, "top_k": self.random.choice((0, 40)), "min_p": 0.02,
            "repetition_penalty": self.random.choice((1.0, 1.1)), "presence_penalty": self.random.choice((0.0, 0.5))})
        if len(answer["choices"]) != count or answer["usage"]["completion_tokens"] != 24 * count:
            raise Unexpected(f"wrong number of answers or tokens: {answer['usage']}")

    async def json(self) -> None:
        if not self.chat:
            return await self.sampled()
        answer = await self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Report number {self.random.randrange(10**6)}, as JSON."}],
            "max_tokens": min(400, self.context // 2), "temperature": 0.5,
            "response_format": {"type": "json_schema", "json_schema": {"name": "report", "schema": SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False}})
        choice = answer["choices"][0]
        if choice["finish_reason"] == "stop":
            found = json.loads(choice["message"]["content"])
            if set(found) != set(SCHEMA["required"]):
                raise Unexpected(f"the answer does not follow the schema: {found}")

    async def refused(self) -> None:
        body = self.random.choice((
            {"prompt": self.text[:10], "temperature": -1}, {"prompt": self.text[:10], "guided_regex": "(("},
            {"prompt": []}, {"prompt": self.text[:1] * self.limit, "max_tokens": 1}))
        await self.post("/v1/completions", body, expect=400)

    # --- run -----------------------------------------------------------------------------------------------------

    async def prepare(self) -> None:
        import aiohttp
        try:
            async with self.session.get(self.base + "/v1/models") as response:
                if response.status != 200:
                    raise ConfigError(f"{self.base}/v1/models answered HTTP {response.status}")
                entry = (await response.json())["data"][0]
        except aiohttp.ClientError as error:
            raise ConfigError(f"{self.base} cannot be reached: {error}") from error
        self.model = self.args.model or entry["id"]
        self.limit = entry["max_model_len"]
        self.context = min(self.limit, self.args.context)
        text = " ".join(f"Station {i * 37 % 1000} reports status {i % 10}, next check in {i % 24} hours."
                        for i in range(max(200, self.context // 6)))
        self.text = (await self.post("/tokenize", {"prompt": text, "add_special_tokens": False}))["tokens"]
        try:
            await self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})
            self.chat = True
        except Unexpected:
            print("no chat template: constrained output is left out")
        lengths = sorted({min(n, self.context // 2) for n in (1, 7, 30, 128, 129, 400, 1000, 2100, 5000, 12000)})
        for length in lengths:
            start = self.random.randrange(max(1, len(self.text) - length))
            prompt = self.text[start:start + length]
            self.known.append(Known(prompt, *await self.ask_known(prompt)))
        print(f"{self.base}, model {self.model}: {self.args.hours:g} h with {self.args.concurrency} clients, prompts of "
              f"up to {self.context // 2} tokens, {len(self.known)} known answers", flush=True)

    async def client(self, until: float) -> None:
        names, weights = list(ACTIONS), list(ACTIONS.values())
        while time.monotonic() < until:
            action = self.random.choices(names, weights)[0]
            self.record.counts[action] += 1
            try:
                await getattr(self, action)()
            except Exception as error:  # noqa: BLE001 - everything the server does wrong ends up here
                if len(self.record.problems) < 1000:
                    after = time.monotonic() - self.started
                    self.record.problems.append(f"after {after:.0f} s, {action}: {type(error).__name__}: {error}")
                self.record.counts["failed"] += 1
                await asyncio.sleep(1)

    async def watch(self) -> None:
        printed = 0.0
        while True:
            try:
                sample = Sample(time.monotonic() - self.started, await self.metrics())
            except Exception as error:  # noqa: BLE001 - the clients report a server that is gone
                logger.warning("no metrics: %s", error)
                await asyncio.sleep(self.args.interval)
                continue
            self.record.samples.append(sample)
            if sample.seconds - printed >= self.args.report_every or not printed:
                printed = sample.seconds or 1e-9
                self.show(sample)
            await asyncio.sleep(self.args.interval)

    def show(self, sample: Sample) -> None:
        values = sample.values
        memory = " ".join(f"{key.split(':')[1]} {value / 2**20:.0f}" for key, value in sorted(values.items())
                          if key.startswith("host_memory_bytes:"))
        done = sum(self.record.counts[action] for action in ACTIONS)
        print(f"{sample.seconds / 3600:6.2f} h  {done:>8} requests  {self.record.counts['failed']} failed  "
              f"running {values.get('requests_running', 0):.0f}  KV {values.get('kv_cache_usage_ratio', 0):.0%}  "
              f"late graphs {values.get('graphs_compiled_after_warmup', 0):.0f}  memory MB: {memory}", flush=True)

    async def run(self) -> None:
        await self.prepare()
        self.started = time.monotonic()
        watcher = asyncio.create_task(self.watch())
        until = self.started + self.args.hours * 3600
        await asyncio.gather(*(self.client(until) for _ in range(self.args.concurrency)))
        for _ in range(100):  # abandoned requests take a moment to disappear
            values = await self.metrics()
            if not values["requests_running"] and not values["requests_waiting"]:
                break
            await asyncio.sleep(0.2)
        await asyncio.sleep(1)
        watcher.cancel()
        self.record.samples.append(Sample(time.monotonic() - self.started, await self.metrics()))


def verdicts(record: Record) -> list[tuple[str, str, str]]:
    """(status, what, detail) for every property that was watched."""
    found = []
    last = record.samples[-1].values
    done = sum(record.counts[action] for action in ACTIONS)
    failed = record.counts["failed"]
    found.append((FAIL if failed else PASS, "requests", f"{done} requests, {failed} failed"))
    found.append((FAIL if any("has changed" in problem for problem in record.problems) else PASS, "answers",
                  f"{record.checks} answers compared with the ones before the load, log-probabilities off by at most "
                  f"{record.worst:.3f} (limit {LOGPROB_TOLERANCE})"))
    left = [name for name in ("requests_running", "requests_waiting", "kv_cache_usage_ratio") if last.get(name)]
    found.append((FAIL if left else PASS, "nothing left behind",
                  "still set after the load: " + ", ".join(f"{name} {last[name]:g}" for name in left) if left else
                  "no requests and no KV blocks in use after the load"))
    late = last.get("graphs_compiled_after_warmup", 0)
    found.append((WARN if late else PASS, "graphs", f"{late:.0f} graphs compiled under load"))

    # Start-up effects are over after the first quarter. What still grows after that would go on growing.
    end = record.samples[-1].seconds
    quarter = [s for s in record.samples if end * 0.2 <= s.seconds <= end * 0.4]
    final = [s for s in record.samples if s.seconds >= end * 0.8]
    for name in sorted(name for name in last if name.startswith("host_memory_bytes:")):
        before = statistics.median(s.values.get(name, 0) for s in quarter or record.samples[:1]) / 2**20
        after = statistics.median(s.values.get(name, 0) for s in final) / 2**20
        grown = after - before > max(64.0, 0.05 * before)
        found.append((WARN if grown else PASS, f"memory, {name.split(':')[1]}",
                      f"{before:.0f} MB in the first half, {after:.0f} MB at the end"))
    early = [pace for when, pace in record.pace if when < end / 4]
    late_pace = [pace for when, pace in record.pace if when > end * 3 / 4]
    if len(early) >= 5 and len(late_pace) >= 5:
        before, after = statistics.median(early), statistics.median(late_pace)
        found.append((WARN if after > 1.3 * before else PASS, "speed",
                      f"{before * 1e3:.1f} ms per token in the first quarter, {after * 1e3:.1f} ms in the last"))
    return found


async def _soak(args: argparse.Namespace) -> Record:
    import aiohttp

    key = os.environ.get("SAGRADA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {key.split(',')[0]}"} if key else {}
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=args.timeout),
                                     connector=aiohttp.TCPConnector(limit=0), read_bufsize=2**20) as session:
        soak = Soak(args, session)
        await soak.run()
        return soak.record


def main(args: argparse.Namespace) -> int:
    if args.hours <= 0 or args.concurrency < 1:
        raise ConfigError("--hours and --concurrency must be positive")
    record = asyncio.run(_soak(args))
    print()
    results = verdicts(record)
    for status, what, detail in results:
        print(f"[{status}] {what}: {detail}")
    for problem in record.problems[:10]:
        print(f"       {problem}")
    if len(record.problems) > 10:
        print(f"       ... and {len(record.problems) - 10} more")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"results": results, "counts": record.counts, "problems": record.problems,
                       "samples": [{"seconds": round(s.seconds, 1), **s.values} for s in record.samples],
                       "pace": record.pace}, handle)
        print(f"\ndetails written to {args.json}")
    return 1 if any(status == FAIL for status, _, _ in results) else 0
