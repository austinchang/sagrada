"""Constrained output: from request options to token masks.

The work is split in two. The API process parses the constraint, so an invalid one is reported to the client right
away, and sends the resulting grammar on. Next to the sampler the grammar is compiled against the vocabulary, which
takes a tenth of a second for large vocabularies. That happens on a background thread while the request waits in the
queue, so nobody else's tokens are delayed.

There are constraints that take minutes to compile: a list of 20,000 allowed strings is enough. They cannot be
interrupted. So several threads work side by side, and the engine gives up on a request after ``COMPILE_LIMIT_S``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

from sagrada.core.params import RequestError

# White space allowed between two JSON tokens: enough for pretty-printing. Without a limit a model can get stuck
# emitting line breaks until it runs out of tokens.
MAX_WHITESPACE = 40
MAX_SOURCE = 256 * 1024
COMPILE_LIMIT_S = 30.0


def load_tokenizer(path: str, trust_remote_code: bool):
    from transformers import AutoTokenizer
    # Qwen4 comes with a tokenizer of its own, which is a program. The same one in the usual form is next to it.
    usual = os.path.join(path, "tokenizer-compat")
    if not os.path.isfile(os.path.join(path, "tokenizer.json")) and os.path.isfile(
            os.path.join(usual, "tokenizer.json")):
        path = usual
    return AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)


def _choice_grammar(choices: list[str]) -> str:
    if not choices or not all(isinstance(choice, str) and choice for choice in choices):
        raise RequestError("a choice constraint needs a list of non-empty strings")

    def quote(text: str) -> str:
        return '"' + re.sub(r'([\\"])', r"\\\1", text).replace("\n", "\\n").replace("\r", "\\r").replace(
            "\t", "\\t") + '"'

    return "root ::= " + " | ".join(quote(choice) for choice in choices)


def _strict_strings(grammar):
    """JSON strings must not contain control characters. For strings of limited length the library only excludes line
    breaks, so a tab from the model would make the whole answer unreadable for every JSON parser."""
    from xgrammar import Grammar

    text = str(grammar)
    lax, strict = r'[^\"\\\r\n]', r'[^\0-\x1f\"\\]'
    return Grammar.from_ebnf(text.replace(lax, strict)) if lax in text else grammar


def parse_guide(kind: str, source: object) -> tuple[str, str]:
    """Returns (key, grammar). Raises RequestError if the constraint is invalid."""
    from xgrammar import Grammar

    if kind == "json":
        kind, source = "json_schema", {"type": "object"}
    if kind == "choice":
        kind, source = "grammar", _choice_grammar(source)
    if kind == "json_schema" and isinstance(source, (dict, list, bool)):
        source = json.dumps(source)
    if not isinstance(source, str):
        raise RequestError(f"the {kind} constraint must be a string")
    if len(source) > MAX_SOURCE:
        raise RequestError("the output constraint is too large")
    try:
        if kind == "json_schema":
            grammar = _strict_strings(Grammar.from_json_schema(source, max_whitespace_cnt=MAX_WHITESPACE))
        elif kind == "regex":
            grammar = Grammar.from_regex(source)
        elif kind == "grammar":
            grammar = Grammar.from_ebnf(source)
        else:
            raise RequestError(f"unknown output constraint {kind!r}")
        text = grammar.serialize_json()
    except RequestError:
        raise
    except Exception as error:  # noqa: BLE001 - the library raises several unrelated types for bad input
        raise RequestError(f"invalid {kind} constraint: {error}") from error
    return hashlib.sha256(text.encode()).hexdigest(), text


class GuideCompiler:
    """Compiles grammars in the background and hands out matchers."""

    MAX_KEPT = 64
    THREADS = 4
    CACHE_BYTES = 128 * 2**20  # per thread

    def __init__(self, tokenizer_path: str, trust_remote_code: bool, vocab_size: int):
        self._args = (tokenizer_path, trust_remote_code, vocab_size)
        self._pool = ThreadPoolExecutor(max_workers=self.THREADS, thread_name_prefix="guides")
        self._vocabulary = None
        self._lock = threading.Lock()
        self._local = threading.local()
        self._compiled: OrderedDict[str, Future] = OrderedDict()

    def load(self) -> None:
        """Reads the vocabulary ahead of time. It takes seconds, and the first constraint would have to wait for it."""
        self._pool.submit(self._load)

    def _load(self):
        from xgrammar import TokenizerInfo

        with self._lock:
            if self._vocabulary is None:
                path, trust, vocab_size = self._args
                self._vocabulary = TokenizerInfo.from_huggingface(load_tokenizer(path, trust), vocab_size=vocab_size)
            return self._vocabulary

    def _compile(self, grammar: str):
        from xgrammar import Grammar, GrammarCompiler

        vocabulary = self._load()
        compiler = getattr(self._local, "compiler", None)
        if compiler is None:
            compiler = GrammarCompiler(vocabulary, max_threads=4, cache_limit_bytes=self.CACHE_BYTES)
            self._local.compiler = compiler
        return compiler.compile_grammar(Grammar.deserialize_json(grammar))

    def _future(self, guide: tuple[str, str]) -> Future:
        key, grammar = guide
        future = self._compiled.pop(key, None)
        if future is None or (future.done() and future.exception() is not None):
            future = self._pool.submit(self._compile, grammar)
        self._compiled[key] = future
        while len(self._compiled) > self.MAX_KEPT:
            self._compiled.popitem(last=False)
        return future

    def prepare(self, guide: tuple[str, str], done: Callable[[str], None]) -> None:
        """Starts compiling. ``done`` is called with the key, possibly on another thread, also after a failure."""
        self._future(guide).add_done_callback(lambda _: done(guide[0]))

    def matcher(self, guide: tuple[str, str], stop_token_ids: list[int]):
        from xgrammar import GrammarMatcher
        return GrammarMatcher(self._future(guide).result(), override_stop_tokens=stop_token_ids or None)
