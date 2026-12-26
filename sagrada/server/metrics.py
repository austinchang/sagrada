"""Prometheus metrics of the API process, under Sagrada's own names and under those of vLLM."""
from __future__ import annotations

from collections.abc import Iterator

from prometheus_client import (CollectorRegistry, Counter, Gauge, Histogram, disable_created_metrics,
                               generate_latest)
from prometheus_client.core import Metric

_LATENCY = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
_PER_TOKEN = (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1, 2)
_LENGTH = (1, 16, 64, 256, 1024, 4096, 16384, 65536, 262144)

# What dashboards, alerts and autoscalers made for vLLM ask for. The first part is the name here.
_VLLM_NAMES = (
    ("requests_running", "num_requests_running"),
    ("requests_waiting", "num_requests_waiting"),
    ("kv_cache_usage_ratio", "kv_cache_usage_perc"),  # a share in vLLM as well, in spite of the name
    ("preemptions", "num_preemptions"),
    ("prompt_tokens", "prompt_tokens"),
    ("prompt_tokens_cached", "prompt_tokens_cached"),
    ("prompt_tokens", "prefix_cache_queries"),
    ("prompt_tokens_cached", "prefix_cache_hits"),
    ("generated_tokens", "generation_tokens"),
    ("requests", "request_success"),
    ("time_to_first_token_seconds", "time_to_first_token_seconds"),
    ("token_gap_seconds", "inter_token_latency_seconds"),
    ("time_per_output_token_seconds", "request_time_per_output_token_seconds"),
    ("request_latency_seconds", "e2e_request_latency_seconds"),
    ("queue_time_seconds", "request_queue_time_seconds"),
    ("prefill_time_seconds", "request_prefill_time_seconds"),
    ("decode_time_seconds", "request_decode_time_seconds"),
    ("request_prompt_tokens", "request_prompt_tokens"),
    ("request_output_tokens", "request_generation_tokens"),
)


class _VllmNames:
    """Repeats metrics of a registry under vLLM's names and labels when they are read."""

    def __init__(self, registry: CollectorRegistry):
        self._registry = registry

    def collect(self) -> Iterator[Metric]:
        own = {family.name: family for family in self._registry.collect()}
        for name, theirs in _VLLM_NAMES:
            family = own[f"sagrada_{name}"]
            copy = Metric(f"vllm:{theirs}", family.documentation, "counter" if name == "preemptions" else family.type)
            suffix = "_total" if name == "preemptions" else None  # a value the engine reports, but it only ever grows
            for sample in family.samples:
                labels = {"engine": "0", "model_name": sample.labels["model"]}
                if "le" in sample.labels:
                    labels["le"] = sample.labels["le"]
                if "reason" in sample.labels:
                    labels["finished_reason"] = sample.labels["reason"]
                copy.add_sample(copy.name + (suffix or sample.name[len(family.name):]), labels, sample.value)
            yield copy


class Metrics:

    def __init__(self, model: str):
        disable_created_metrics()  # one extra time series per metric that nobody reads
        self.registry = CollectorRegistry()
        self._vllm = CollectorRegistry()
        self._model = model

        def gauge(name: str, text: str):
            return Gauge(f"sagrada_{name}", text, ["model"], registry=self.registry).labels(model)

        def counter(name: str, text: str):
            return Counter(f"sagrada_{name}", text, ["model"], registry=self.registry).labels(model)

        def histogram(name: str, text: str, buckets: tuple):
            return Histogram(f"sagrada_{name}", text, ["model"], registry=self.registry,
                             buckets=buckets).labels(model)

        self.running = gauge("requests_running", "Sequences being processed")
        self.waiting = gauge("requests_waiting", "Sequences waiting for admission")
        self.kv_usage = gauge("kv_cache_usage_ratio", "Share of KV blocks in use")
        self.padding = gauge("batch_efficiency_ratio", "Useful share of the tokens processed since start")
        self.late_compiles = gauge("graphs_compiled_after_warmup", "Should be 0; each one stalls the server")
        self.stalled = gauge("engine_stalled_seconds", "Time without progress although there is work; should be ~0")
        self.preemptions = gauge("preemptions", "Sequences preempted since start")
        self.drafted = gauge("drafted_tokens", "Drafted tokens checked since start")
        self.accepted = gauge("accepted_tokens", "Drafted tokens that were right")
        self.prompt_tokens = counter("prompt_tokens", "Prompt tokens processed")
        self.cached_tokens = counter("prompt_tokens_cached", "Prompt tokens served from the prefix cache")
        self.generated_tokens = counter("generated_tokens", "Tokens generated")
        self.ttft = histogram("time_to_first_token_seconds", "Arrival to first token", _LATENCY)
        self.gap = histogram("token_gap_seconds", "Time between two tokens of an answer", _PER_TOKEN)
        self.tpot = histogram("time_per_output_token_seconds", "Average gap between tokens of a request", _PER_TOKEN)
        self.latency = histogram("request_latency_seconds", "Arrival to last token", _LATENCY)
        self.queue_time = histogram("queue_time_seconds", "Arrival to first scheduling", _LATENCY)
        self.prefill_time = histogram("prefill_time_seconds", "First scheduling to first token", _LATENCY)
        self.decode_time = histogram("decode_time_seconds", "First token to last token", _LATENCY)
        self.prompt_length = histogram("request_prompt_tokens", "Prompt length", _LENGTH)
        self.output_length = histogram("request_output_tokens", "Output length", _LENGTH)
        self._memory = Gauge("sagrada_host_memory_bytes", "Private memory of the server's processes",
                             ["model", "process"], registry=self.registry)
        self._finished = Counter("sagrada_requests", "Finished requests", ["model", "reason"],
                                 registry=self.registry)
        for reason in ("stop", "length"):  # a rate needs the zero it starts from
            self._finished.labels(model, reason)
        self._vllm.register(_VllmNames(self.registry))

    def finished(self, reason: str) -> None:
        self._finished.labels(self._model, reason).inc()

    def render(self, stats, stalled: float = 0.0, memory: dict[str, int] | None = None) -> bytes:
        self.stalled.set(stalled)
        for process, size in (memory or {}).items():
            self._memory.labels(self._model, process).set(size)
        if stats is not None:
            self.running.set(stats.running)
            self.waiting.set(stats.waiting)
            self.kv_usage.set(stats.kv_usage)
            self.preemptions.set(stats.preemptions)
            self.late_compiles.set(stats.late_compiles)
            self.drafted.set(stats.drafted_tokens)
            self.accepted.set(stats.accepted_tokens)
            if stats.padded_tokens:
                self.padding.set(stats.scheduled_tokens / stats.padded_tokens)
        return generate_latest(self.registry) + generate_latest(self._vllm)
