"""The step plan: what the scheduler sends to the cards.

A plan contains plain integers and numpy arrays only. It is pickled once and sent to every worker process.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sagrada.core.params import SamplingParams
from sagrada.images import ImageInput

# Reported for a row whose logits contain NaN or infinity.
NOT_FINITE = "the model produced non-finite logits"


@dataclass
class HostRequest:
    """Registers a request whose tokens are sampled on the host (penalties, constrained output, logprobs)."""
    request_id: str
    params: SamplingParams
    seed: int
    prompt_ids: np.ndarray
    output_ids: np.ndarray
    eos_token_ids: tuple[int, ...]


@dataclass
class StepBatch:
    """One forward pass. All arrays are already padded to the bucket."""
    kind: str  # "prefill", "decode" or "image"
    bucket: tuple[int, ...]
    ints: np.ndarray
    image: ImageInput | None = None
    # Sampling. ``mode`` is None when no row of the batch needs a token.
    mode: int | None = None
    floats: np.ndarray | None = None
    top_k: np.ndarray | None = None
    board_rows: np.ndarray | None = None
    host_rows: list[tuple[int, str]] = field(default_factory=list)
    # In a prefill step of a model that drafts tokens: see draft_prefill_inputs in sagrada.model.decoder.
    following: np.ndarray | None = None
    # Recurrent state snapshots, as (snapshot slot, sequence row) pairs.
    restore: list[tuple[int, int]] = field(default_factory=list)
    save: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class StepPlan:
    step: int
    batches: list[StepBatch]
    # KV blocks to clear before anything else, because NaN may have been written to them.
    scrub: list[int] = field(default_factory=list)
    host_requests: list[HostRequest] = field(default_factory=list)
    host_release: list[str] = field(default_factory=list)


@dataclass
class TokenLogprobs:
    token: int
    logprob: float
    top: list[tuple[int, float]]


@dataclass
class BatchResult:
    """Tokens of one batch, by bucket row. Rows that did not sample hold an arbitrary value."""
    step: int
    index: int
    tokens: np.ndarray | None
    drafts: np.ndarray | None = None  # guesses for the tokens after those
    logprobs: dict[int, TokenLogprobs] = field(default_factory=dict)
    # Rows whose constrained output is complete.
    guide_done: list[int] = field(default_factory=list)
    # Rows that could not be sampled, with the reason, and those among them whose request asks for the impossible.
    errors: dict[int, str] = field(default_factory=dict)
    refused: list[int] = field(default_factory=list)
