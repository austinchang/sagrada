"""State of one request inside the engine."""
from __future__ import annotations

import enum
import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

from sagrada.core.block_pool import chain_hash
from sagrada.core.modes import choose_mode
from sagrada.core.params import SamplingParams
from sagrada.images import ImageInput, decoder_positions


class FinishReason(str, enum.Enum):
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"
    ERROR = "error"


@dataclass
class EngineRequest:
    """What the API process sends to the engine."""
    request_id: str
    prompt_ids: list[int]
    params: SamplingParams
    seed: int
    eos_token_ids: tuple[int, ...] = ()
    priority: int = 0
    cache_salt: str = ""
    arrival: float = field(default_factory=time.time)
    images: list[ImageInput] = field(default_factory=list)  # in the order in which they appear in the prompt


class Sequence:

    def __init__(self, request: EngineRequest, order: int, block_size: int, max_tokens: int):
        self.request = request
        self.request_id = request.request_id
        self.params = request.params
        self.order = order
        self.block_size = block_size
        self.max_tokens = max_tokens
        self.prompt_len = len(request.prompt_ids)
        self._tokens = np.empty(self.prompt_len + min(max_tokens, 1024), dtype=np.int32)
        self._tokens[:self.prompt_len] = request.prompt_ids
        self.num_tokens = self.prompt_len
        # Tokens the device has sampled but the host has not seen yet.
        self.in_flight = 0
        # Tokens whose KV entries (and recurrent state) exist on the device.
        self.computed = 0
        self.prefill_target = 0
        self._blocks = np.empty(8, dtype=np.int32)
        self.num_blocks = 0
        self.registered = 0
        self.row = -1
        # With drafted tokens: the guess for the token after the last one (-1 if there is none), the guess that the
        # running step checks, and which of its two sets of recurrent states the sequence continues from.
        self.draft = self.checked = -1
        self.state_half = 0
        self.finish_reason: FinishReason | None = None
        self.stop_token: int | None = None
        self.preemptions = 0
        self.blocked = False  # its output constraint is still being compiled
        self.cached_tokens = 0
        self.first_scheduled: float | None = None
        # Prepared here, once: a value the arrays for the card cannot hold then only fails this request.
        params = request.params
        self.mode = choose_mode(params.temperature, params.top_k, params.top_p, params.min_p)
        self.sampling = np.array((params.temperature, params.top_p, params.min_p), dtype=np.float32)
        self.top_k = np.array(params.top_k, dtype=np.int32)
        self._hashes: list[bytes] = []
        self._root = chain_hash(request.cache_salt.encode(), np.empty(0, dtype=np.int32))
        # What the encoder makes of a picture is shared as far as the prefix cache is.
        self.images = [(hashlib.blake2b(image.digest, digest_size=16, key=self._root).digest(), image)
                       for image in request.images]
        self._positions, self._turn = None, 0
        if self.images:
            self._positions, self._turn = decoder_positions(self.prompt_len, request.images)
        self._stop_ids = frozenset(request.params.stop_token_ids) | (
            frozenset() if request.params.ignore_eos else frozenset(request.eos_token_ids))

    # --- tokens --------------------------------------------------------------------------------------------------

    @property
    def tokens(self) -> np.ndarray:
        return self._tokens[:self.num_tokens]

    @property
    def num_outputs(self) -> int:
        return self.num_tokens - self.prompt_len

    @property
    def total(self) -> int:
        """Length including tokens the host does not know yet."""
        return self.num_tokens + self.in_flight

    def append(self, token: int) -> None:
        if self.num_tokens == len(self._tokens):
            grown = np.empty(2 * len(self._tokens), dtype=np.int32)
            grown[:self.num_tokens] = self._tokens
            self._tokens = grown
        self._tokens[self.num_tokens] = token
        self.num_tokens += 1

    def check_finished(self) -> bool:
        """Called after each appended token."""
        token = int(self._tokens[self.num_tokens - 1])
        if token in self._stop_ids and self.num_outputs > self.params.min_tokens:
            self.finish_reason, self.stop_token = FinishReason.STOP, token
        elif self.num_outputs >= self.max_tokens:
            self.finish_reason = FinishReason.LENGTH
        return self.finish_reason is not None

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    # --- pictures ------------------------------------------------------------------------------------------------

    def images_in(self, start: int, stop: int) -> list[tuple[bytes, ImageInput]]:
        """Pictures with at least one token among those from ``start`` to ``stop``."""
        return [(key, image) for key, image in self.images if image.start < stop and image.stop > start]

    def position(self, index: int) -> int:
        """Position of a generated token for the rotary embedding. A picture counts less than its number of tokens."""
        return index + self._turn

    def positions(self, start: int, stop: int) -> np.ndarray:
        """Positions [3, stop - start] for the rotary embedding: time, row and column."""
        positions = np.tile(np.arange(start, stop, dtype=np.int32) + self._turn, (3, 1))
        if self._positions is not None:
            known = self._positions[:, start:stop]
            positions[:, :known.shape[1]] = known
        return positions

    # --- KV blocks -----------------------------------------------------------------------------------------------

    @property
    def blocks(self) -> np.ndarray:
        return self._blocks[:self.num_blocks]

    def add_block(self, block: int) -> None:
        if self.num_blocks == len(self._blocks):
            self._blocks = np.concatenate((self._blocks, np.empty_like(self._blocks)))
        self._blocks[self.num_blocks] = block
        self.num_blocks += 1

    def take_blocks(self) -> list[int]:
        """Hands the blocks back to the caller, who has to release them."""
        blocks = self.blocks.tolist()
        self.num_blocks = self.registered = self.computed = self.prefill_target = 0
        self.draft, self.state_half = -1, 0
        return blocks

    # --- progress ------------------------------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.row >= 0

    @property
    def prefilling(self) -> bool:
        return self.computed < self.prefill_target

    @property
    def can_decode(self) -> bool:
        """Prefill is done, exactly one token is waiting to be fed, and more output is allowed."""
        return (not self.prefilling and self.total - self.computed == 1
                and self.num_outputs + self.in_flight < self.max_tokens)

    @property
    def uses_draft(self) -> bool:
        """Whether the next step can check the draft. What it leads to must still be allowed, and be sampled on the
        card."""
        return self.draft >= 0 and not self.params.needs_host and self.num_outputs + 2 <= self.max_tokens

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    # --- prefix cache --------------------------------------------------------------------------------------------

    def hashes(self, count: int) -> list[bytes]:
        """Hash chain of the first ``count`` full blocks of known tokens."""
        while len(self._hashes) < count:
            start = len(self._hashes) * self.block_size
            parent = self._hashes[-1] if self._hashes else self._root
            block = self._tokens[start:start + self.block_size]
            pictures = b"".join(image.digest + (image.start - start).to_bytes(8, "little", signed=True)
                                for _, image in self.images_in(start, start + self.block_size))
            self._hashes.append(chain_hash(parent, block, pictures))
        return self._hashes[:count]
