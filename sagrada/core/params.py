"""Per-request sampling parameters. Shared by the API process and the engine, so no torch import here."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

MAX_LOGPROBS = 20


class RequestError(ValueError):
    """The request cannot be served as it is; reported to the client as HTTP 400."""
    status = 400


class OverloadedError(RequestError):
    """The waiting queue is full; the same request may succeed later."""
    status = 503


@dataclass
class SamplingParams:
    max_tokens: int = 16
    min_tokens: int = 0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 or -1: no limit
    min_p: float = 0.0
    seed: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    logit_bias: dict[int, float] = field(default_factory=dict)
    logprobs: int | None = None  # None: off, otherwise number of alternatives
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    include_stop_str: bool = False
    skip_special_tokens: bool = True
    # Constrained output: (key, grammar) from sagrada.guides.parse_guide.
    guide: tuple[str, str] | None = None
    # With a guide on a reasoning model: (state of the prompt, token that opens the reasoning, tokens after which the
    # answer begins). The guide constrains the answer only, so it waits for those.
    think: tuple[str, int | None, tuple[int, ...]] | None = None

    def validate(self) -> "SamplingParams":
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise RequestError(message)

        def finite(value: float) -> bool:
            return isinstance(value, (int, float)) and math.isfinite(value)

        check(self.max_tokens >= 1, "max_tokens must be at least 1")
        check(0 <= self.min_tokens <= self.max_tokens, "min_tokens must be between 0 and max_tokens")
        check(finite(self.temperature) and 0.0 <= self.temperature <= 100.0, "temperature must be between 0 and 100")
        check(finite(self.top_p) and 0.0 < self.top_p <= 1.0, "top_p must be in (0, 1]")
        check(self.top_k >= -1, "top_k must be -1 or 0 (no limit), or positive")
        check(finite(self.min_p) and 0.0 <= self.min_p <= 1.0, "min_p must be between 0 and 1")
        check(finite(self.presence_penalty) and -2.0 <= self.presence_penalty <= 2.0,
              "presence_penalty must be between -2 and 2")
        check(finite(self.frequency_penalty) and -2.0 <= self.frequency_penalty <= 2.0,
              "frequency_penalty must be between -2 and 2")
        check(finite(self.repetition_penalty) and 0.01 <= self.repetition_penalty <= 10.0,
              "repetition_penalty must be between 0.01 and 10")
        check(self.logprobs is None or 0 <= self.logprobs <= MAX_LOGPROBS,
              f"at most {MAX_LOGPROBS} logprobs can be returned")
        check(all(finite(v) and -100.0 <= v <= 100.0 for v in self.logit_bias.values()),
              "logit_bias values must be between -100 and 100")
        check(len(self.stop) <= 16 and all(self.stop), "stop accepts at most 16 non-empty strings")
        check(self.seed is None or -(2**63) <= self.seed < 2**64, "seed is out of range")
        if self.top_k == -1 or self.top_k >= 2**31 - 1:  # what several programs send for "no limit"
            self.top_k = 0
        return self

    @property
    def needs_host(self) -> bool:
        """True if this request's logits must be processed on the host before sampling."""
        return bool(self.guide or self.logit_bias or self.logprobs is not None or self.min_tokens
                    or self.presence_penalty or self.frequency_penalty or self.repetition_penalty != 1.0)
