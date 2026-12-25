"""OpenAI-compatible HTTP server."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import random
import resource
import socket
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException

from sagrada import __version__
from sagrada.config import ConfigError, EngineConfig
from sagrada.core.params import RequestError, SamplingParams
from sagrada.core.plan import TokenLogprobs
from sagrada.core.sequence import EngineRequest, FinishReason
from sagrada.guides import parse_guide
from sagrada.images import image_processor
from sagrada.log import get_logger
from sagrada.model.spec import load_spec
from sagrada.server.chat import Prompter, Rendered
from sagrada.server.client import EngineClient, EngineDead
from sagrada.server.metrics import Metrics
from sagrada.server.parsers import (CALL_START, HARMONY_ANSWER, OUTPUT_MARKS, REASONING_ALIASES, THINK_END,
                                    THINK_START, TOOL_ALIASES, HarmonyParser, OutputParser, ToolCall)
from sagrada.server.protocol import ChatRequest, CompletionRequest, DetokenizeRequest, SamplingFields, TokenizeRequest
from sagrada.server.text import IncrementalDetokenizer, StopChecker

logger = get_logger(__name__)

KEEP_ALIVE_S = 15.0
STALLED_AFTER_S = 60.0
GUIDE_TIMEOUT_S = 20.0
GUIDE_THREADS = 4
TEXT_THREADS = 8
PICTURE_THREADS = 2
MAX_CHOICES = 16
MAX_PROMPTS = 256
# A client that takes nothing more for this long has hung or is gone without a word, and its connection is closed.
CLIENT_TIMEOUT_S = 300
_EVENT_JSON = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
_GENERATION_DEFAULTS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    served_model_names: tuple[str, ...] = ()
    api_keys: tuple[str, ...] = ()
    reasoning_parser: str = "auto"
    tool_parser: str = "auto"
    chat_template: str | None = None
    chat_template_defaults: dict[str, Any] = field(default_factory=dict)
    trust_request_chat_template: bool = False
    use_generation_config: bool = True
    generation_overrides: dict[str, Any] = field(default_factory=dict)
    allow_priority: bool = False
    allowed_origins: tuple[str, ...] = ()
    max_body_mb: int = 32
    max_images: int | None = None  # pictures per request; the context length limits them anyway
    shutdown_timeout_s: float = 60.0
    root_path: str = ""
    show_docs: bool = True


class GenerationFailed(RuntimeError):
    """The engine gave up on this request."""


@dataclass
class Piece:
    """What one or more new tokens of a choice add to the response."""
    text: str
    tokens: int
    logprobs: list[TokenLogprobs]
    finish_reason: str | None = None


@dataclass
class Choice:
    """Accumulated state of one of the ``n`` answers."""
    index: int
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str | None = None


def _usage(choices: list[Choice]) -> dict:
    prompt = choices[0].prompt_tokens
    output = sum(choice.output_tokens for choice in choices)
    usage = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output,
             "prompt_tokens_details": {"cached_tokens": choices[0].cached_tokens}}
    reasoning = sum(choice.reasoning_tokens for choice in choices)
    if reasoning:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return usage


class ApiServer:

    def __init__(self, engine: EngineConfig, server: ServerConfig):
        self.config = server
        self.engine_config = engine
        self.model_names = server.served_model_names or (os.path.basename(engine.model),)
        path = engine.tokenizer or engine.model
        eyes = None
        if os.path.isfile(os.path.join(engine.model, "config.json")):
            eyes = image_processor(engine, load_spec(engine.model))
        self.prompter = Prompter(path, engine.trust_remote_code, server.chat_template, server.chat_template_defaults,
                                 eyes, server.max_images)
        template = self.prompter.tokenizer.chat_template or ""
        template = template if isinstance(template, str) else json.dumps(template)
        self.reasoning = self._parser(server.reasoning_parser, REASONING_ALIASES,
                                      "harmony" if self.prompter.harmony else
                                      "think" if THINK_START in template or THINK_END in template else "none")
        self.tools = self._parser(server.tool_parser, TOOL_ALIASES,
                                  "harmony" if self.prompter.harmony else
                                  "qwen_xml" if "<function=" in template else
                                  "glm" if "<arg_key>" in template else
                                  "hermes" if CALL_START in template else "none")
        if self.prompter.harmony != (self.reasoning == "harmony") or self.prompter.harmony != (self.tools == "harmony"):
            logger.warning("%s", "this model writes its answers in GPT-OSS's format, which only the parsers "
                           "openai_gptoss and openai can read" if self.prompter.harmony else
                           "the parsers for GPT-OSS's format do not fit the chat template of this model")
        self._marks = self.prompter.harmony_marks() if self.reasoning == "harmony" else self.prompter.output_marks()
        self._marked = [name for name, mark in OUTPUT_MARKS.items() if mark in self._marks.values()]
        self.defaults = self._generation_defaults(engine.model) if server.use_generation_config else {}
        self.defaults.update(server.generation_overrides)
        self.metrics = Metrics(self.model_names[0])
        self.client = EngineClient(engine, on_death=self._engine_died)
        # Reading an output constraint can take very long and cannot be interrupted. With threads of their own, the
        # worst constraints only keep other constraints waiting, not the tokenisation of every request. Those are few
        # as well: every thread that tokenises keeps a cache of words, some 5 MB large.
        self._guide_threads = ThreadPoolExecutor(GUIDE_THREADS, thread_name_prefix="constraints")
        self._text_threads = ThreadPoolExecutor(TEXT_THREADS, thread_name_prefix="text")
        # Unpacked, a large photo takes hundreds of megabytes, so only a few are worked on at a time.
        self._picture_threads = ThreadPoolExecutor(PICTURE_THREADS, thread_name_prefix="pictures")
        self.started = int(time.time())
        self.exit_code = 0
        self.shut_down: Callable[[], None] = lambda: None
        logger.info("reasoning parser: %s, tool parser: %s, sampling defaults: %s", self.reasoning, self.tools,
                    self.defaults or "none")

    @staticmethod
    def _parser(requested: str, aliases: dict[str, str], detected: str) -> str:
        if requested == "auto":
            return detected
        if requested not in aliases:
            raise ConfigError(f"unknown parser {requested!r}; known: auto, {', '.join(sorted(aliases))}")
        return aliases[requested]

    @staticmethod
    def _generation_defaults(model: str) -> dict[str, Any]:
        path = os.path.join(model, "generation_config.json")
        if not os.path.isfile(path):
            return {}
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        defaults = {key: data[key] for key in _GENERATION_DEFAULTS if data.get(key) is not None}
        if data.get("do_sample") is False:
            defaults["temperature"] = 0.0
        return defaults

    def _engine_died(self) -> None:
        """Ends the whole server, so that the container runtime restarts it. A half-alive server helps nobody."""
        self.exit_code = 1
        self.shut_down()

    def with_texts(self, work: Callable, *arguments) -> Awaitable:
        """Runs what may take long because a text is long, without stopping the tokens of everybody else."""
        return asyncio.get_running_loop().run_in_executor(self._text_threads, work, *arguments)

    # --- requests ------------------------------------------------------------------------------------------------

    def check_model(self, name: str | None) -> None:
        if name and name not in self.model_names:
            raise HTTPException(404, f"The model `{name}` does not exist. Available: {', '.join(self.model_names)}")

    async def admit(self, work: Callable[[Any, Request], Awaitable[Response]], body: SamplingFields, request: Request,
                    prompts: int = 1) -> Response:
        """Checks what every request has in common and holds its places in the queue until its answer is complete."""
        self.check_model(body.model)
        if not 1 <= body.n <= MAX_CHOICES:
            raise RequestError(f"n must be between 1 and {MAX_CHOICES}")
        if body.priority and not self.config.allow_priority:
            raise RequestError("priority needs a server started with --scheduling-policy priority")
        places = self.client.reserve(body.n * prompts)
        response = None
        try:
            response = await work(body, request)
        finally:
            if isinstance(response, _EventStream):
                response.on_end = places.release
            else:
                places.release()
        return response

    async def _guided(self, params: SamplingParams, guide: tuple[str, object] | None, state: str) -> None:
        """Checks the constraint. On a reasoning model it only applies to the answer."""
        if guide is None:
            return
        parsing = asyncio.get_running_loop().run_in_executor(self._guide_threads, parse_guide, *guide)
        try:
            params.guide = await asyncio.wait_for(parsing, GUIDE_TIMEOUT_S)
        except asyncio.TimeoutError as error:  # not the built-in TimeoutError before Python 3.11
            raise RequestError(f"the output constraint took more than {GUIDE_TIMEOUT_S:.0f} s to parse") from error
        if self.reasoning == "harmony":
            if HARMONY_ANSWER not in state:
                params.think = ("open", None, tuple(self.prompter.encode(HARMONY_ANSWER, add_special_tokens=False)))
        elif self.reasoning == "think" and state != "closed":
            start, end = self.prompter.marker_id(THINK_START), self.prompter.marker_id(THINK_END)
            if start is not None and end is not None:
                params.think = (state, start, (end,))

    def _max_tokens(self, requested: int | None, prompt_tokens: int, name: str) -> int:
        if not prompt_tokens:
            raise RequestError("the prompt is empty")
        limit = self.client.info["max_model_len"]
        room = limit - prompt_tokens
        if room < 1:
            raise RequestError(f"This model's maximum context length is {limit} tokens, but the prompt has "
                               f"{prompt_tokens}. At least one token must be left for the answer.")
        if requested is None:
            return room
        if requested < 1:
            raise RequestError(f"{name} must be at least 1")
        return min(requested, room)

    async def prompt_of(self, prepare: Callable[[], tuple[list[int], Rendered]]) -> tuple[list[int], list, str]:
        """Tokens, pictures and state of the prompt that ``prepare`` makes."""
        tokens, prompt = await self.with_texts(prepare)
        images: list = []
        if prompt.pictures or self.prompter.eyes is not None:
            tokens, images = await asyncio.get_running_loop().run_in_executor(
                self._picture_threads, self.prompter.with_pictures, tokens, prompt.pictures)
        return tokens, images, prompt.state

    async def _generate(self, request_id: str, prompt_ids: list[int], params: SamplingParams, seed: int,
                        body: SamplingFields, choice: Choice, marks: dict[int, str] | None = None,
                        images: list | None = None) -> AsyncIterator[Piece]:
        """Runs one sequence and yields text that is final. Closing the iterator aborts the sequence.

        ``marks`` are tokens to be represented by something else than their text, for the parser.
        """
        eos = self.client.info["eos_token_ids"]
        tokenizer_eos = self.prompter.tokenizer.eos_token_id
        if tokenizer_eos is not None and tokenizer_eos not in eos:
            eos = (*eos, tokenizer_eos)
        request = EngineRequest(request_id, np.asarray(prompt_ids, dtype=np.int32), params, seed, tuple(eos),
                                body.priority, body.cache_salt or "", images=images or [])
        detokenizer = IncrementalDetokenizer(self.prompter.tokenizer, prompt_ids, params.skip_special_tokens)
        stops = StopChecker(params.stop, params.include_stop_str)
        choice.prompt_tokens = len(prompt_ids)
        first_token = last_token = None
        reason = "abort"
        try:
            async with contextlib.aclosing(self.client.generate(request)) as stream:
                async for events in stream:
                    now = time.time()
                    if first_token is not None:
                        self.metrics.gap.observe(max(0.0, now - last_token))
                    elif events[0].error is None:
                        first_token = now
                        self._account_start(request, choice, events[0], now)
                    last_token = now
                    text, logprobs, finish, hit = "", [], None, False
                    count = 0
                    for event in events:
                        if event.error is not None:
                            reason = "error"
                            raise RequestError(event.error) if event.refused else GenerationFailed(event.error)
                        count += 1
                        choice.output_tokens += 1
                        if event.logprobs is not None:
                            logprobs.append(event.logprobs)
                        hidden = (event.finish_reason is FinishReason.STOP and not params.include_stop_str
                                  and (event.token in params.stop_token_ids or event.token in eos))
                        mark = marks.get(event.token) if marks else None
                        part, hit = stops.push("" if hidden else detokenizer.push(event.token) if mark is None
                                               else detokenizer.mark(event.token, mark))
                        text += part
                        if hit:
                            finish = "stop"
                            break
                        if event.finish_reason is not None:
                            finish = event.finish_reason.value
                    self.metrics.generated_tokens.inc(count)
                    if finish is not None and not hit:
                        part, hit = stops.push(detokenizer.flush())
                        text += part
                        if hit:
                            finish = "stop"
                        else:
                            text += stops.flush()
                    if finish is not None:
                        reason = choice.finish_reason = finish
                    yield Piece(text, count, logprobs, finish)
                    if finish is not None:
                        return
        finally:
            self._account_end(request, choice, reason, first_token, last_token)

    def _account_start(self, request: EngineRequest, choice: Choice, event, now: float) -> None:
        metrics = self.metrics
        metrics.ttft.observe(max(0.0, now - request.arrival))
        if event.first_scheduled is not None:
            choice.cached_tokens = event.cached_tokens
            metrics.queue_time.observe(max(0.0, event.first_scheduled - request.arrival))
            metrics.prefill_time.observe(max(0.0, now - event.first_scheduled))
        metrics.prompt_tokens.inc(choice.prompt_tokens)
        metrics.cached_tokens.inc(choice.cached_tokens)

    def _account_end(self, request: EngineRequest, choice: Choice, reason: str, first: float | None,
                     last: float | None) -> None:
        metrics = self.metrics
        metrics.finished(reason)
        if first is None:
            return
        metrics.prompt_length.observe(choice.prompt_tokens)
        metrics.output_length.observe(choice.output_tokens)
        metrics.latency.observe(max(0.0, last - request.arrival))
        metrics.decode_time.observe(max(0.0, last - first))
        if choice.output_tokens > 1:
            metrics.tpot.observe(max(0.0, last - first) / (choice.output_tokens - 1))

    @staticmethod
    def _seeds(params: SamplingParams, n: int) -> list[int]:
        if params.seed is None:
            return [random.getrandbits(63) for _ in range(n)]
        return [params.seed + index for index in range(n)]

    # --- chat ----------------------------------------------------------------------------------------------------

    def _tool_setup(self, body: ChatRequest):
        """Returns (tools shown to the model, parser, constraint, name forced by the client)."""
        tools = body.tools or None
        choice = body.tool_choice
        if tools is None or choice == "none":
            if tools is None and choice not in (None, "none", "auto"):
                raise RequestError("tool_choice needs tools")
            return None, "none", None, None
        schemas = {}
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise RequestError("every tool needs a function with a name")
            schemas[function["name"]] = function.get("parameters") or {"type": "object", "properties": {}}
        if choice in (None, "auto"):
            return tools, self.tools, None, None
        if choice == "required":
            options = [{"type": "object", "properties": {"name": {"type": "string", "enum": [name]},
                                                         "parameters": schema},
                        "required": ["name", "parameters"], "additionalProperties": False}
                       for name, schema in schemas.items()]
            most = {} if body.parallel_tool_calls in (None, True) else {"maxItems": 1}
            return tools, "none", ("json_schema", {"type": "array", "minItems": 1, **most,
                                                   "items": {"anyOf": options}}), ""
        name = (choice.get("function") or {}).get("name") if isinstance(choice, dict) else None
        if name not in schemas:
            raise RequestError(f"tool_choice names the unknown tool {name!r}")
        return tools, "none", ("json_schema", schemas[name]), name

    @staticmethod
    def _forced_calls(text: str, name: str) -> list[ToolCall]:
        """The calls in constrained output. None if a stop string has cut it off half-way."""
        try:
            data = json.loads(text)
        except ValueError:
            return []
        if name:
            return [ToolCall(name, text)]
        return [ToolCall(item["name"], json.dumps(item["parameters"], ensure_ascii=False)) for item in data]

    async def chat(self, body: ChatRequest, request: Request) -> Response:
        if not body.messages:
            raise RequestError("messages must not be empty")
        if body.top_logprobs is not None and not body.logprobs:
            raise RequestError("top_logprobs needs logprobs to be true")
        if body.chat_template is not None and not self.config.trust_request_chat_template:
            raise RequestError("chat templates in requests are disabled; start the server with "
                               "--trust-request-chat-template to allow them")
        tools, tool_parser, forced_guide, forced_name = self._tool_setup(body)
        options = dict(body.chat_template_kwargs or {})
        if body.reasoning_effort is not None:
            options.setdefault("reasoning_effort", body.reasoning_effort)

        def prepare() -> tuple[list[int], Rendered]:
            prompt = self.prompter.render(body.messages, tools=tools, add_generation_prompt=body.add_generation_prompt,
                                          continue_final_message=body.continue_final_message,
                                          chat_template=body.chat_template, options=options)
            return self.prompter.encode_prompt(prompt, body.add_special_tokens), prompt

        prompt_ids, images, state = await self.prompt_of(prepare)
        requested = body.max_completion_tokens if body.max_completion_tokens is not None else body.max_tokens
        params = body.sampling_params(self._max_tokens(requested, len(prompt_ids), "max_tokens"),
                                      (body.top_logprobs or 0) if body.logprobs else None, self.defaults)
        guide = body.guide()
        if forced_guide is not None:
            if guide is not None:
                raise RequestError("a forced tool call cannot be combined with another output constraint")
            guide = forced_guide
        await self._guided(params, guide, state)

        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        seeds = self._seeds(params, body.n)
        choices = [Choice(index) for index in range(body.n)]
        schemas = {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools or ()}

        def parser() -> OutputParser | HarmonyParser:
            single = body.parallel_tool_calls is False
            if self.reasoning == "harmony":
                return HarmonyParser(state, bool(tools), single)
            return OutputParser(self.reasoning, tool_parser, state, schemas, single_call=single, marked=self._marked)

        def pieces(choice: Choice) -> AsyncIterator[Piece]:
            return self._generate(f"{response_id}-{choice.index}", prompt_ids, params, seeds[choice.index], body,
                                  choice, self._marks, images)

        head = {"id": response_id, "created": int(time.time()), "model": body.model or self.model_names[0]}
        if body.stream:
            return self._stream(self._chat_events(body, choices, pieces, parser, forced_name, head))

        async def answer(choice: Choice) -> dict:
            splitter, reasoning, content, calls, logprobs = parser(), "", "", [], []
            async with contextlib.aclosing(pieces(choice)) as stream:
                async for piece in stream:
                    delta = splitter.push(piece.text)
                    if delta.reasoning and not delta.content:
                        choice.reasoning_tokens += piece.tokens
                    if piece.finish_reason is not None:
                        tail = splitter.finish()
                        delta.reasoning += tail.reasoning
                        delta.content += tail.content
                        delta.tool_calls += tail.tool_calls
                    reasoning, content = reasoning + delta.reasoning, content + delta.content
                    calls += delta.tool_calls
                    logprobs += piece.logprobs
            if forced_name is not None and choice.finish_reason == "stop" and not calls:
                calls = self._forced_calls(content, forced_name)
                content = "" if calls else content
            message: dict[str, Any] = {"role": "assistant", "content": content if content or not calls else None}
            if self.reasoning != "none" and body.include_reasoning:
                message["reasoning_content"] = message["reasoning"] = reasoning or None
            if calls:
                message["tool_calls"] = [_tool_call_json(call) for call in calls]
            finish = "tool_calls" if calls and choice.finish_reason == "stop" else choice.finish_reason
            return {"index": choice.index, "message": message, "finish_reason": finish,
                    "logprobs": self._chat_logprobs(logprobs) if body.logprobs else None}

        answers = await _until_disconnect(request, _all(answer(choice) for choice in choices))
        return JSONResponse({**head, "object": "chat.completion", "choices": answers, "usage": _usage(choices)})

    async def _chat_events(self, body: ChatRequest, choices: list[Choice], pieces, parser, forced_name: str | None,
                           head: dict) -> AsyncIterator[dict]:
        head = {**head, "object": "chat.completion.chunk"}
        options = body.stream_options

        def chunk(index: int, delta: dict, finish: str | None = None, logprobs: list | None = None) -> dict:
            entry: dict[str, Any] = {"index": index, "delta": delta, "finish_reason": finish}
            if body.logprobs:
                entry["logprobs"] = self._chat_logprobs(logprobs or [])
            event = {**head, "choices": [entry]}
            if options is not None and options.continuous_usage_stats:
                event["usage"] = _usage(choices)
            return event

        splitters = {choice.index: parser() for choice in choices}
        held: dict[int, str] = {choice.index: "" for choice in choices}
        sent_calls = {choice.index: 0 for choice in choices}
        for choice in choices:
            yield chunk(choice.index, {"role": "assistant", "content": ""})
        async for choice, piece in _merge({choice.index: (choice, pieces(choice)) for choice in choices}):
            splitter = splitters[choice.index]
            delta = splitter.push(piece.text)
            if delta.reasoning and not delta.content:
                choice.reasoning_tokens += piece.tokens
            if piece.finish_reason is not None:
                tail = splitter.finish()
                delta.reasoning += tail.reasoning
                delta.content += tail.content
                delta.tool_calls += tail.tool_calls
            if forced_name is not None:  # the constrained JSON is a tool call and only complete at the end
                held[choice.index] += delta.content
                delta.content = ""
                called = sent_calls[choice.index] or delta.tool_calls  # GPT-OSS also has a way of its own
                if piece.finish_reason == "stop" and not called:
                    delta.tool_calls = self._forced_calls(held[choice.index], forced_name)
                if piece.finish_reason is not None and not (delta.tool_calls or called):
                    delta.content = held[choice.index]  # cut off half-way: show what there is
            fields: dict[str, Any] = {}
            if delta.reasoning and body.include_reasoning:
                fields["reasoning_content"] = fields["reasoning"] = delta.reasoning
            if delta.content:
                fields["content"] = delta.content
            if delta.tool_calls:
                first = sent_calls[choice.index]
                fields["tool_calls"] = [{"index": first + i, **_tool_call_json(call)}
                                        for i, call in enumerate(delta.tool_calls)]
                sent_calls[choice.index] += len(delta.tool_calls)
            if fields or piece.logprobs:
                yield chunk(choice.index, fields, logprobs=piece.logprobs)
            if piece.finish_reason is not None:
                finish = piece.finish_reason
                yield chunk(choice.index, {}, "tool_calls" if sent_calls[choice.index] and finish == "stop" else finish)
        if options is not None and options.include_usage:
            yield {**head, "choices": [], "usage": _usage(choices)}

    # --- completions ---------------------------------------------------------------------------------------------

    async def completion(self, body: CompletionRequest, request: Request) -> Response:
        if body.suffix:
            raise RequestError("suffix is not supported")
        if body.best_of not in (None, body.n):
            raise RequestError("best_of is not supported; it must equal n")
        if body.echo and body.logprobs is not None:
            raise RequestError("echo cannot be combined with logprobs: logprobs of the prompt are not supported")
        prompts = await self.with_texts(self._prompts, body.prompt)
        guide = body.guide()
        response_id = f"cmpl-{uuid.uuid4().hex}"
        jobs = []
        base: SamplingParams | None = None
        for number, prompt_ids in enumerate(prompts):
            params = body.sampling_params(self._max_tokens(body.max_tokens, len(prompt_ids), "max_tokens"),
                                          body.logprobs, self.defaults)
            if base is None:
                await self._guided(params, guide, "closed")
                base = params
            params.guide = base.guide
            for index, seed in enumerate(self._seeds(params, body.n)):
                choice = Choice(number * body.n + index)
                jobs.append((choice, prompt_ids, params, seed))

        def pieces(job) -> AsyncIterator[Piece]:
            choice, prompt_ids, params, seed = job
            return self._generate(f"{response_id}-{choice.index}", prompt_ids, params, seed, body, choice)

        choices = [job[0] for job in jobs]
        echoes = [self.prompter.tokenizer.decode(job[1]) if body.echo else "" for job in jobs]
        head = {"id": response_id, "object": "text_completion", "created": int(time.time()),
                "model": body.model or self.model_names[0]}

        def usage() -> dict:
            total = _usage(choices)
            total["prompt_tokens"] = sum(len(ids) for ids in prompts)
            total["total_tokens"] = total["prompt_tokens"] + total["completion_tokens"]
            return total

        if body.stream:
            async def events() -> AsyncIterator[dict]:
                offsets = [len(echo) for echo in echoes]
                for index, echo in enumerate(echoes):
                    if echo:
                        yield {**head, "choices": [{"index": index, "text": echo, "finish_reason": None,
                                                    "logprobs": None}]}
                async for choice, piece in _merge({job[0].index: (job[0], pieces(job)) for job in jobs}):
                    logprobs = None
                    if body.logprobs is not None:
                        logprobs = self._completion_logprobs(piece.logprobs, offsets[choice.index])
                    offsets[choice.index] += len(piece.text)
                    if piece.text or piece.finish_reason or piece.logprobs:
                        yield {**head, "choices": [{"index": choice.index, "text": piece.text,
                                                    "finish_reason": piece.finish_reason, "logprobs": logprobs}]}
                if body.stream_options is not None and body.stream_options.include_usage:
                    yield {**head, "choices": [], "usage": usage()}

            return self._stream(events())

        async def answer(job) -> dict:
            choice, text, logprobs = job[0], echoes[job[0].index], []
            async with contextlib.aclosing(pieces(job)) as stream:
                async for piece in stream:
                    text += piece.text
                    logprobs += piece.logprobs
            return {"index": choice.index, "text": text, "finish_reason": choice.finish_reason,
                    "logprobs": self._completion_logprobs(logprobs, len(echoes[choice.index]))
                    if body.logprobs is not None else None}

        answers = await _until_disconnect(request, _all(answer(job) for job in jobs))
        return JSONResponse({**head, "choices": answers, "usage": usage()})

    @staticmethod
    def prompt_list(prompt) -> list:
        """One text or one list of tokens is the same as a list that contains just that."""
        prompts = [prompt] if isinstance(prompt, str) or (prompt and isinstance(prompt[0], int)) else prompt
        if not prompts:
            raise RequestError("the prompt is empty")
        if len(prompts) > MAX_PROMPTS:
            raise RequestError(f"at most {MAX_PROMPTS} prompts can be sent in one request")
        return prompts

    def _prompts(self, prompt) -> list[list[int]]:
        result = []
        for item in self.prompt_list(prompt):
            ids = self.prompter.encode(item, add_special_tokens=True) if isinstance(item, str) else list(item)
            self.check_tokens(ids)
            result.append(ids)
        return result

    def check_tokens(self, ids: list[int]) -> None:
        vocab = self.client.info["vocab_size"]
        if not all(0 <= token < vocab for token in ids):
            raise RequestError(f"token ids must be between 0 and {vocab - 1}")

    # --- logprobs ------------------------------------------------------------------------------------------------

    def _chat_logprobs(self, entries: list[TokenLogprobs]) -> dict:
        def describe(token: int, logprob: float) -> dict:
            text = self.prompter.token_text(token)
            return {"token": text, "logprob": max(logprob, -9999.0), "bytes": list(text.encode())}

        return {"content": [{**describe(entry.token, entry.logprob),
                             "top_logprobs": [describe(*item) for item in entry.top]} for entry in entries]}

    def _completion_logprobs(self, entries: list[TokenLogprobs], offset: int) -> dict:
        tokens = [self.prompter.token_text(entry.token) for entry in entries]
        offsets = []
        for token in tokens:
            offsets.append(offset)
            offset += len(token)
        alternatives = []
        for entry in entries:
            top: dict[str, float] = {}
            for token, logprob in entry.top:  # best first; different ids can have the same text
                top.setdefault(self.prompter.token_text(token), max(logprob, -9999.0))
            alternatives.append(top)
        return {"tokens": tokens, "token_logprobs": [max(entry.logprob, -9999.0) for entry in entries],
                "top_logprobs": alternatives, "text_offset": offsets}

    # --- transport -----------------------------------------------------------------------------------------------

    def _stream(self, events: AsyncIterator[dict]) -> _EventStream:
        async def body() -> AsyncIterator[bytes]:
            async with contextlib.aclosing(events):
                try:
                    async for event in events:
                        yield b"data: " + _EVENT_JSON.encode(event).encode() + b"\n\n"
                except Exception as error:  # noqa: BLE001 - headers are out, so the error travels in the stream
                    status, payload = describe_error(error)
                    if status >= 500:
                        logger.error("stream failed: %s", error)
                    yield b"data: " + _EVENT_JSON.encode(payload).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"

        return _EventStream(body(), media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class _EventStream(StreamingResponse):
    """A stream that shows signs of life while it waits, and reports its end even if the client left before it began."""

    on_end: Callable[[], None] = staticmethod(lambda: None)

    async def __call__(self, scope, receive, send) -> None:
        last_sent = None

        async def noted(message) -> None:
            nonlocal last_sent
            await send(message)
            last_sent = time.monotonic() if message.get("more_body", True) else None

        async def keep_alive() -> None:
            """Keeps proxies from closing the connection of a request that waits its turn."""
            with contextlib.suppress(OSError):  # the client left
                while True:
                    await asyncio.sleep(KEEP_ALIVE_S)  # one timer for each stream, not for each token
                    if last_sent is not None and time.monotonic() - last_sent > KEEP_ALIVE_S / 2:
                        await send({"type": "http.response.body", "body": b": keep-alive\n\n", "more_body": True})

        keeper = asyncio.ensure_future(keep_alive())
        try:
            await super().__call__(scope, receive, noted)
        finally:
            keeper.cancel()
            self.on_end()


def _tool_call_json(call: ToolCall) -> dict:
    return {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}


async def _merge(streams: dict[int, tuple[Choice, AsyncIterator[Piece]]]) -> AsyncIterator[tuple[Choice, Piece]]:
    """Interleaves several streams in order of arrival; closes all of them if the consumer stops."""
    if len(streams) == 1:
        choice, stream = next(iter(streams.values()))
        async with contextlib.aclosing(stream):
            async for piece in stream:
                yield choice, piece
        return
    queue: asyncio.Queue = asyncio.Queue()

    async def pump(choice: Choice, stream: AsyncIterator[Piece]) -> None:
        try:
            async with contextlib.aclosing(stream):
                async for piece in stream:
                    queue.put_nowait((choice, piece))
            queue.put_nowait(None)
        except Exception as error:  # noqa: BLE001 - handed to the consumer
            queue.put_nowait(error)

    tasks = [asyncio.create_task(pump(*entry)) for entry in streams.values()]
    try:
        remaining = len(tasks)
        while remaining:
            item = await queue.get()
            if item is None:
                remaining -= 1
            elif isinstance(item, Exception):
                raise item
            else:
                yield item
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _all(coroutines: Iterable[Awaitable]) -> list:
    """Like gather, but if one fails the others are stopped instead of running on unobserved."""
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _until_disconnect(request: Request, answer: Awaitable):
    """Waits for the answer, but stops generating when the client has gone away."""
    async def watch() -> None:
        while not await request.is_disconnected():
            await asyncio.sleep(0.5)

    work, watcher = asyncio.ensure_future(answer), asyncio.ensure_future(watch())
    try:
        await asyncio.wait({work, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            return work.result()
        raise HTTPException(499, "the client closed the connection")
    finally:
        for task in (work, watcher):
            task.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)


def describe_error(error: Exception) -> tuple[int, dict]:
    """HTTP status and OpenAI-style error body."""
    status, kind = 500, "internal_error"
    message = "internal server error"
    if isinstance(error, RequestError):
        status, message = error.status, str(error)
        kind = "invalid_request_error" if status == 400 else "overloaded_error"
    elif isinstance(error, EngineDead):
        status, kind, message = 503, "service_unavailable", str(error).strip().splitlines()[-1]
    elif isinstance(error, GenerationFailed):
        message = str(error)
    elif isinstance(error, HTTPException):
        status, message = error.status_code, str(error.detail)
        kind = {401: "authentication_error", 404: "not_found_error"}.get(status, "invalid_request_error")
    elif isinstance(error, RequestValidationError):
        first = error.errors()[0] if error.errors() else {}
        where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        status, kind, message = 400, "invalid_request_error", f"{where or 'body'}: {first.get('msg', 'invalid')}"
    return status, {"error": {"message": message, "type": kind, "param": None, "code": status}}


class _Guard:
    """Checks the API key and the size of the body before anything is parsed."""

    # Everything else needs a key, also paths nobody has thought of.
    PUBLIC = frozenset({"/health", "/metrics", "/version", "/docs", "/openapi.json"})

    def __init__(self, app, api_keys: tuple[str, ...], max_body: int, root_path: str = ""):
        self.app = app
        self.keys = [key.encode() for key in api_keys]
        self.max_body = max_body
        self.root_path = root_path

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"].removeprefix(self.root_path) in self.PUBLIC:
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        send = self._identified(headers.get(b"x-request-id", b""), send)
        if self.keys and scope["method"] != "OPTIONS":
            scheme, _, supplied = headers.get(b"authorization", b"").partition(b" ")
            # Every key is compared, so the time taken says nothing about which one was close.
            known = [hmac.compare_digest(supplied.strip(), key) for key in self.keys]
            if scheme.lower() != b"bearer" or not any(known):
                await self._refuse(401, "invalid or missing API key", scope, receive, send)
                return
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > self.max_body:
            await self._refuse(413, "the request body is too large", scope, receive, send)
            return
        received = 0

        async def limited():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body:  # sent in chunks, without announcing its length
                raise HTTPException(413, "the request body is too large")
            return message

        await self.app(scope, limited, send)

    @staticmethod
    def _identified(supplied: bytes, send):
        """Every answer names its request: with the id the client or a proxy gave it, or else with a new one."""
        usable = 0 < len(supplied) <= 128 and all(33 <= byte < 127 for byte in supplied)
        name = supplied if usable else uuid.uuid4().hex.encode()

        async def named(message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", ()), (b"x-request-id", name)]}
            await send(message)

        return named

    @staticmethod
    async def _refuse(status: int, message: str, scope, receive, send) -> None:
        status, payload = describe_error(HTTPException(status, message))
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        await JSONResponse(payload, status, headers=headers)(scope, receive, send)


def create_app(api: ApiServer) -> FastAPI:

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        api.client.start()
        yield
        await api.client.stop()

    app = FastAPI(title="Sagrada", version=__version__, lifespan=lifespan, redoc_url=None,
                  docs_url="/docs" if api.config.show_docs else None,
                  openapi_url="/openapi.json" if api.config.show_docs else None, root_path=api.config.root_path)
    app.add_middleware(_Guard, api_keys=api.config.api_keys, max_body=api.config.max_body_mb * 2**20,
                       root_path=api.config.root_path)
    if api.config.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(api.config.allowed_origins), allow_methods=["*"],
                           allow_headers=["*"])

    async def on_error(_: Request, error: Exception) -> JSONResponse:
        status, payload = describe_error(error)
        if status == 500:
            logger.error("request failed", exc_info=error)
        return JSONResponse(payload, status, headers={"Retry-After": "5"} if status == 503 else None)

    for kind in (RequestError, EngineDead, GenerationFailed, HTTPException, RequestValidationError, Exception):
        app.add_exception_handler(kind, on_error)

    @app.get("/health")
    async def health() -> Response:
        """200 once the model answers; 503 while it is loading, when it makes no progress, or after a failure."""
        client = api.client
        state = "failed" if client.failure else "loading" if not client.ready else (
            "stalled" if client.stalled_for > STALLED_AFTER_S else "ok")
        return JSONResponse({"status": state}, 200 if state == "ok" else 503)

    @app.get("/version")
    async def version() -> dict:
        return {"version": __version__, "engine": "sagrada", "device": (api.client.info or {}).get("device")}

    @app.get("/metrics")
    async def metrics() -> Response:
        client = api.client
        return Response(api.metrics.render(client.stats, client.stalled_for, client.memory()),
                        media_type="text/plain; version=0.0.4")

    def describe_model(name: str) -> dict:
        return {"id": name, "object": "model", "created": api.started, "owned_by": "sagrada",
                "root": api.engine_config.model, "max_model_len": (api.client.info or {}).get("max_model_len")}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [describe_model(name) for name in api.model_names]}

    @app.get("/v1/models/{name:path}")
    async def model(name: str) -> dict:
        api.check_model(name)
        return describe_model(name)

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        return await api.admit(api.chat, body, request)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        return await api.admit(api.completion, body, request, len(api.prompt_list(body.prompt)))

    # The response is made in the thread as well: from a dict, FastAPI would walk over millions of numbers on the loop.
    def tokenised(body: TokenizeRequest) -> Response:
        if (body.prompt is None) == (body.messages is None):
            raise RequestError("exactly one of prompt and messages is needed")
        if body.messages is not None:
            prompt = api.prompter.render(body.messages, tools=body.tools, options=body.chat_template_kwargs,
                                         add_generation_prompt=body.add_generation_prompt)
            tokens, _ = api.prompter.with_pictures(api.prompter.encode_prompt(prompt), prompt.pictures)
        else:
            tokens = api.prompter.encode(body.prompt, body.add_special_tokens)
        result = {"count": len(tokens), "tokens": tokens,
                  "max_model_len": (api.client.info or {}).get("max_model_len")}
        if body.return_token_strs:
            result["token_strs"] = [api.prompter.token_text(token) for token in tokens]
        return JSONResponse(result)

    def detokenised(body: DetokenizeRequest) -> Response:
        api.check_tokens(body.tokens)
        return JSONResponse({"prompt": api.prompter.tokenizer.decode(body.tokens)})

    @app.post("/tokenize")
    async def tokenize(body: TokenizeRequest) -> Response:
        return await api.with_texts(tokenised, body)

    @app.post("/detokenize")
    async def detokenize(body: DetokenizeRequest) -> Response:
        api.client.check_ready()
        return await api.with_texts(detokenised, body)

    @app.post("/reset_prefix_cache")
    async def reset_prefix_cache() -> dict:
        api.client.check_ready()
        api.client.reset_prefix_cache()
        return {"status": "ok"}

    return app


def _allow_many_connections() -> None:
    """Every connection takes a file descriptor, and the usual limit of 1024 is reached before the queue is full."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _drop_dead_clients(listener) -> None:
    """Lets the kernel end connections nobody is on any more; accepted connections inherit this from the listener.

    Otherwise a computer that was switched off, or a program that hangs without reading, keeps its place in the queue
    for good: nothing on this side ever fails.
    """
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for option, value in ((socket.TCP_KEEPIDLE, CLIENT_TIMEOUT_S // 5), (socket.TCP_KEEPINTVL, CLIENT_TIMEOUT_S // 5),
                          (socket.TCP_KEEPCNT, 4), (socket.TCP_USER_TIMEOUT, CLIENT_TIMEOUT_S * 1000)):
        listener.setsockopt(socket.IPPROTO_TCP, option, value)


def serve(config: EngineConfig, options: ServerConfig) -> int:
    """Runs until a signal arrives or the engine is lost; returns the exit code of the process."""
    import uvicorn

    _allow_many_connections()
    api = ApiServer(config, options)

    class Server(uvicorn.Server):

        async def startup(self, sockets=None) -> None:
            await super().startup(sockets)
            for listener in (listener for one in getattr(self, "servers", ()) for listener in one.sockets):
                _drop_dead_clients(listener)

        async def shutdown(self, sockets=None) -> None:
            """No new requests from here on. The ones in progress may finish, but not take forever."""
            loop = asyncio.get_running_loop()
            loop.call_later(options.shutdown_timeout_s, api.client.end_streams, "the server is shutting down")
            await super().shutdown(sockets)

    # Not uvloop, which uvicorn would pick if the image happened to contain it: untested. The HTTP parser is
    # httptools where it is installed, which saves a quarter of the work for each streamed token.
    server = Server(uvicorn.Config(create_app(api), host=options.host, port=options.port, log_level="warning",
                                   access_log=False, timeout_keep_alive=75, loop="asyncio",
                                   timeout_graceful_shutdown=int(options.shutdown_timeout_s) + 5))

    def shut_down() -> None:
        server.should_exit = True

    api.shut_down = shut_down
    logger.info("listening on %s:%d; /health answers 200 once the model is ready", options.host, options.port)
    server.run()
    if api.client.failure is not None:
        # The interpreter would wait for every child process before it ends, and one that hangs in a driver never does.
        logging.shutdown()
        sys.stderr.flush()
        os._exit(api.exit_code or 1)
    return api.exit_code
