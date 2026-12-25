"""Request bodies of the OpenAI-compatible API, including the extra fields vLLM clients send."""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sagrada.core.params import RequestError, SamplingParams


def _whole_characters(value: Any) -> Any:
    """Replaces halves of characters, which nothing can encode, by U+FFFD.

    Programs that count in UTF-16 (JavaScript, Java, C#) leave them behind when they cut a text inside an emoji.
    """
    if isinstance(value, str):
        try:
            value.encode()
            return value
        except UnicodeEncodeError:
            return re.sub("[\ud800-\udfff]", "\ufffd", value)
    if isinstance(value, list):
        return value if value and isinstance(value[0], int) else [_whole_characters(item) for item in value]
    if isinstance(value, dict):
        return {_whole_characters(key): _whole_characters(item) for key, item in value.items()}
    return value


class _Body(BaseModel):
    # Clients send all kinds of optional fields; an unknown one is not a reason to refuse the request.
    model_config = ConfigDict(extra="ignore")


class _Request(_Body):

    @model_validator(mode="before")
    @classmethod
    def _clean(cls, data: Any) -> Any:
        try:
            return _whole_characters(data)
        except RecursionError:
            raise ValueError("the body is nested too deeply") from None


class StreamOptions(_Body):
    include_usage: bool = False
    continuous_usage_stats: bool = False


class StructuredOutputs(_Body):
    json_: Any = Field(default=None, alias="json")
    json_object: bool | None = None
    regex: str | None = None
    grammar: str | None = None
    choice: list[str] | None = None


class SamplingFields(_Request):
    model: str | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = 1
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None
    ignore_eos: bool = False
    min_tokens: int = 0
    include_stop_str_in_output: bool = False
    skip_special_tokens: bool = True
    priority: int = 0
    cache_salt: str | None = None
    response_format: dict[str, Any] | None = None
    structured_outputs: StructuredOutputs | None = None
    guided_json: Any = None
    guided_regex: str | None = None
    guided_choice: list[str] | None = None
    guided_grammar: str | None = None

    def guide(self) -> tuple[str, object] | None:
        found: list[tuple[str, object]] = []
        if self.response_format is not None:
            kind = self.response_format.get("type")
            if kind == "json_object":
                found.append(("json", None))
            elif kind == "json_schema":
                schema = (self.response_format.get("json_schema") or {}).get("schema")
                if schema is None:
                    raise RequestError("response_format of type 'json_schema' needs json_schema.schema")
                found.append(("json_schema", schema))
            elif kind not in (None, "text"):
                raise RequestError(f"response_format type {kind!r} is not supported")
        options = [("json_schema", self.guided_json), ("regex", self.guided_regex), ("choice", self.guided_choice),
                   ("grammar", self.guided_grammar)]
        if self.structured_outputs is not None:
            s = self.structured_outputs
            options += [("json_schema", s.json_), ("regex", s.regex), ("choice", s.choice), ("grammar", s.grammar)]
            if s.json_object:
                found.append(("json", None))
        found += [(kind, value) for kind, value in options if value is not None]
        if len(found) > 1:
            raise RequestError("only one output constraint can be used per request")
        return found[0] if found else None

    def sampling_params(self, max_tokens: int, logprobs: int | None, defaults: dict[str, Any]) -> SamplingParams:
        """Request values first, then the model's generation_config.json, then neutral values."""

        def pick(name: str, neutral):
            value = getattr(self, name)
            return value if value is not None else defaults.get(name, neutral)

        try:
            bias = {int(token): float(value) for token, value in (self.logit_bias or {}).items()}
        except ValueError as error:
            raise RequestError("logit_bias keys must be token ids") from error
        stop = (self.stop,) if isinstance(self.stop, str) else tuple(self.stop or ())
        return SamplingParams(
            max_tokens=max_tokens,
            min_tokens=self.min_tokens,
            temperature=pick("temperature", 1.0),
            top_p=pick("top_p", 1.0),
            top_k=pick("top_k", 0),
            min_p=pick("min_p", 0.0),
            seed=self.seed,
            presence_penalty=pick("presence_penalty", 0.0),
            frequency_penalty=pick("frequency_penalty", 0.0),
            repetition_penalty=pick("repetition_penalty", 1.0),
            logit_bias=bias,
            logprobs=logprobs,
            stop=stop,
            stop_token_ids=tuple(self.stop_token_ids or ()),
            ignore_eos=self.ignore_eos,
            include_stop_str=self.include_stop_str_in_output,
            skip_special_tokens=self.skip_special_tokens,
        ).validate()


class CompletionRequest(SamplingFields):
    prompt: str | list[str] | list[int] | list[list[int]]
    max_tokens: int | None = 16
    logprobs: int | None = None
    echo: bool = False
    best_of: int | None = None
    suffix: str | None = None


class ChatRequest(SamplingFields):
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: str | None = None
    include_reasoning: bool = True
    chat_template: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    add_generation_prompt: bool = True
    continue_final_message: bool = False
    add_special_tokens: bool = False


class TokenizeRequest(_Request):
    model: str | None = None
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    add_special_tokens: bool = True
    add_generation_prompt: bool = True
    chat_template_kwargs: dict[str, Any] | None = None
    return_token_strs: bool = False


class DetokenizeRequest(_Request):
    model: str | None = None
    tokens: list[int]
