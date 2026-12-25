"""``sagrada bench``: load test for any OpenAI-compatible server.

Prompts are random token ids, so every request has exactly the requested length on every server, and output length is
fixed with ``ignore_eos``. That makes runs against different engines directly comparable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field

from sagrada.config import ConfigError
from sagrada.log import get_logger

logger = get_logger(__name__)

# Ids in this range are ordinary text tokens in all common vocabularies.
FIRST_ID, LAST_ID = 1000, 20000


@dataclass
class Outcome:
    started: float
    first: float | None = None
    finished: float | None = None
    output_tokens: int = 0
    cached_tokens: int = 0
    gaps: list[float] = field(default_factory=list)
    error: str | None = None


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    position = share * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


async def _request(session, url: str, body: dict) -> Outcome:
    outcome = Outcome(time.perf_counter())
    try:
        async with session.post(url, json=body) as response:
            if response.status != 200:
                outcome.error = f"HTTP {response.status}: {(await response.text())[:200]}"
                return outcome
            last = None
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                now = time.perf_counter()
                event = json.loads(payload)
                if "error" in event:
                    outcome.error = str(event["error"])[:200]
                    return outcome
                usage = event.get("usage")
                if usage:
                    outcome.output_tokens = usage["completion_tokens"]
                    outcome.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                if event.get("choices"):
                    if last is None:
                        outcome.first = now
                    else:
                        outcome.gaps.append(now - last)
                    last = now
            outcome.finished = last
            if last is None or not outcome.output_tokens:
                outcome.error = "the stream ended without tokens or without usage"
    except asyncio.TimeoutError:
        outcome.error = "timeout"
    except Exception as error:  # noqa: BLE001 - one failed request must not end the run
        outcome.error = f"{type(error).__name__}: {error}"
    return outcome


async def _run(args: argparse.Namespace, model: str, session, concurrency: int, count: int, seed: int) -> dict:
    rng = random.Random(seed)
    shared = [rng.randint(FIRST_ID, LAST_ID) for _ in range(args.shared_prefix)]
    bodies = [{"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
               "max_tokens": args.output_tokens, "ignore_eos": True,
               "prompt": shared + [rng.randint(FIRST_ID, LAST_ID) for _ in range(args.input_tokens - len(shared))]}
              for _ in range(count)]
    queue = iter(bodies)
    outcomes: list[Outcome] = []

    async def client() -> None:
        for body in queue:
            outcomes.append(await _request(session, f"{args.url.rstrip('/')}/v1/completions", body))

    started = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(min(concurrency, count))))
    elapsed = time.perf_counter() - started
    good = [o for o in outcomes if o.error is None]
    result = {"concurrency": concurrency, "requests": count, "failed": count - len(good), "seconds": elapsed,
              "errors": sorted({o.error for o in outcomes if o.error})[:3]}
    if good:
        output = sum(o.output_tokens for o in good)
        ttft = [1e3 * (o.first - o.started) for o in good]
        tpot = [1e3 * (o.finished - o.first) / (o.output_tokens - 1) for o in good if o.output_tokens > 1]
        gaps = [1e3 * gap for o in good for gap in o.gaps] or [0.0]
        result.update(
            output_tokens=output, output_tokens_per_s=output / elapsed,
            total_tokens_per_s=(output + len(good) * args.input_tokens) / elapsed,
            requests_per_s=len(good) / elapsed, cached_share=sum(o.cached_tokens for o in good) / (
                len(good) * args.input_tokens),
            ttft_ms={"mean": statistics.fmean(ttft), "p50": percentile(ttft, 0.5), "p99": percentile(ttft, 0.99)},
            tpot_ms={"mean": statistics.fmean(tpot or [0.0]), "p50": percentile(tpot or [0.0], 0.5),
                     "p99": percentile(tpot or [0.0], 0.99)},
            gap_ms={"p50": percentile(gaps, 0.5), "p99": percentile(gaps, 0.99), "max": max(gaps)})
    return result


async def _bench(args: argparse.Namespace) -> dict:
    import aiohttp

    key = os.environ.get("SAGRADA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {key.split(',')[0]}"} if key else {}
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(headers=headers, timeout=timeout, connector=connector,
                                     read_bufsize=2**20) as session:
        base = args.url.rstrip("/")
        try:
            async with session.get(f"{base}/v1/models") as response:
                if response.status != 200:
                    raise ConfigError(f"{base}/v1/models answered HTTP {response.status}: "
                                      f"{(await response.text())[:200]}")
                model = args.model or (await response.json())["data"][0]["id"]
        except aiohttp.ClientError as error:
            raise ConfigError(f"{base} cannot be reached: {error}") from error
        print(f"{base}, model {model}: {args.input_tokens} tokens in ({args.shared_prefix} shared), "
              f"{args.output_tokens} out")
        # One request first, so the run does not measure a cold connection or a lazily built graph.
        warm = await _run(args, model, session, 1, 1, seed=-1)
        if warm["failed"]:
            raise ConfigError(f"the test request failed: {warm['errors'][0]}")
        print(f"\n{'conc.':>6} {'req.':>5} {'fail':>4} {'out tok/s':>10} {'all tok/s':>10} {'req/s':>7} "
              f"{'TTFT p50/p99 ms':>19} {'TPOT p50/p99 ms':>17} {'gap p99 ms':>10} {'cached':>7}")
        runs = []
        for number, concurrency in enumerate(args.concurrency):
            count = args.requests or max(16, 4 * concurrency)
            run = await _run(args, model, session, concurrency, count, seed=number)
            runs.append(run)
            if run["failed"] == run["requests"]:
                print(f"{concurrency:>6} {count:>5} {run['failed']:>4} {run['errors'][0]}")
                continue
            print(f"{concurrency:>6} {count:>5} {run['failed']:>4} {run['output_tokens_per_s']:>10.1f} "
                  f"{run['total_tokens_per_s']:>10.1f} {run['requests_per_s']:>7.2f} "
                  f"{run['ttft_ms']['p50']:>10.0f}/{run['ttft_ms']['p99']:<8.0f} "
                  f"{run['tpot_ms']['p50']:>8.1f}/{run['tpot_ms']['p99']:<8.1f} {run['gap_ms']['p99']:>10.1f} "
                  f"{run['cached_share']:>7.0%}", flush=True)
    return {"url": base, "model": model, "input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
            "shared_prefix": args.shared_prefix, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": runs}


def main(args: argparse.Namespace) -> int:
    if args.shared_prefix >= args.input_tokens:
        raise ConfigError("--shared-prefix must be shorter than --input-tokens")
    result = asyncio.run(_bench(args))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
        print(f"\nresults written to {args.json}")
    return 1 if any(run["failed"] for run in result["runs"]) else 0
