"""Static shapes.

A Gaudi graph is compiled for exact tensor shapes and compiling takes seconds, so every batch is padded to one of a
fixed set of shapes that were all compiled during warm-up. This module decides that set. Two properties matter:

* closed: whatever the scheduler may produce fits a bucket that exists, so nothing compiles while serving;
* tight: neighbouring sizes are at most ``padding`` apart (or one step, whichever is larger), which bounds the
  share of a batch that is wasted on padding.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass


def spaced_sizes(first: int, last: int, step: int, padding: float) -> list[int]:
    """Multiples of ``step`` from ``first`` to ``last``; each at most ``padding`` larger than its predecessor."""
    if last < first:
        raise ValueError(f"empty range: {first}..{last}")
    sizes = [first]
    while sizes[-1] < last:
        previous = sizes[-1]
        grown = int(previous * (1.0 + padding)) // step * step
        sizes.append(min(last, max(previous + step, grown)))
    return sizes


def own_keys(tokens: int, budget: int) -> bool:
    """Whether the queries of a prefill step over so many tokens, context included, get only the keys their index has
    chosen. In a shorter context one masked table for all of them is quicker."""
    return tokens > 14 * budget


def batch_sizes(largest: int) -> list[int]:
    """1, 2, 4, 8, then in steps of a quarter to a half of the size: 12, 16, 24, 32, 48, 64, ..."""
    sizes, size = [], 1
    while size < largest:
        sizes.append(size)
        if size >= 8 and size * 3 // 2 < largest:
            sizes.append(size * 3 // 2)
        size *= 2
    sizes.append(largest)
    return sizes


@dataclass(frozen=True, order=True)
class PrefillBucket:
    batch: int
    tokens: int
    context: int  # KV blocks already computed, per row
    window_context: int = 0

    @property
    def key(self) -> tuple[int, int, int, int]:
        return self.batch, self.tokens, self.context, self.window_context


@dataclass(frozen=True, order=True)
class DecodeBucket:
    batch: int
    blocks: int  # KV blocks of all rows together

    @property
    def key(self) -> tuple[int, int]:
        return self.batch, self.blocks


@dataclass(frozen=True, order=True)
class ImageBucket:
    patches: int

    @property
    def key(self) -> tuple[int]:
        return (self.patches,)


def _round_up(sizes: list[int], value: int, what: str) -> int:
    index = bisect.bisect_left(sizes, value)
    if index == len(sizes):
        raise ValueError(f"{what} {value} exceeds the largest bucket {sizes[-1]}")
    return sizes[index]


class Buckets:

    # The largest graphs decide how much memory has to stay free. A prefill step compares every query with every token
    # before it, and a decode step reads all blocks of its sequences, so both are kept at the size that 4096 queries and
    # 32 sequences have with a context of 32K. With a longer context the steps get smaller instead. An index spares the
    # queries that comparison, so there the prefill steps keep their size.
    MAX_PAIRS = 160 * 2**20
    MAX_DECODE_TOKENS = 2**20

    def __init__(self, *, block_size: int, max_model_len: int, max_num_seqs: int, max_prefill_chunk: int,
                 max_prefill_seqs: int, num_blocks: int, padding: float, context_padding: float,
                 window: int | None = None, max_image_patches: int = 0, lanes: int = 1, plain_blocks: int = 0):
        """``lanes`` is the number of rows every sequence has in a decode step, and ``plain_blocks`` the number of blocks
        up to which a sequence of a model with an index attends to everything (0: there is no such limit)."""
        if max_prefill_chunk % block_size:
            raise ValueError("the prefill chunk must be a whole number of blocks")
        self.block_size = block_size
        self.max_model_len = max_model_len
        self.blocks_per_seq = -(-max_model_len // block_size)
        chunk_blocks = min(max_prefill_chunk // block_size, self.blocks_per_seq)
        self.max_prefill_tokens = chunk_blocks * block_size
        self.token_sizes = [n * block_size for n in spaced_sizes(1, chunk_blocks, 1, padding)]
        # With context there is a second dimension to cover, so both use the coarser spacing.
        self.context_token_sizes = [n * block_size for n in spaced_sizes(1, chunk_blocks, 1, context_padding)]
        max_context = self.blocks_per_seq - 1
        self.context_sizes = [0] + (spaced_sizes(1, max_context, 1, context_padding) if max_context else [])
        self.prefill_batches = batch_sizes(max(1, min(max_prefill_seqs, max_num_seqs)))
        self.lanes = lanes
        self.decode_batches = [lanes * size for size in batch_sizes(max_num_seqs)]
        # Blocks a windowed layer can reach: a query sees itself and window - 1 earlier tokens.
        self.window = window
        self.window_context = -(-(window - 1) // block_size) if window else 0
        self.window_blocks = (window - 1 + block_size - 1) // block_size + 1 if window else 0
        # Shared prefixes let the rows of one batch refer to more blocks than physically exist. The scheduler splits
        # such a batch, so the largest decode bucket only has to hold one full-length sequence plus one block for
        # every other row.
        self.max_decode_blocks = max(lanes * (self.blocks_per_seq + max_num_seqs - 1),
                                     min(lanes * num_blocks, lanes * max_num_seqs * self.blocks_per_seq,
                                         self.MAX_DECODE_TOKENS // block_size))
        self.plain_blocks = plain_blocks if self.blocks_per_seq > plain_blocks else 0
        if self.plain_blocks:
            self.max_decode_blocks = max(self.max_decode_blocks, self.decode_batches[-1] * plain_blocks + 1)
        self._decode_sizes: dict[int, list[int]] = {}
        for batch in self.decode_batches:
            top = max(batch, min(self.max_decode_blocks, batch * self.blocks_per_seq))
            self._decode_sizes[batch] = spaced_sizes(batch, top, 1, padding) if batch >= 8 else self._small(
                batch, top, padding)
        self.prefill = self._prefill_buckets()
        self.decode = [DecodeBucket(batch, blocks) for batch, sizes in self._decode_sizes.items() for blocks in sizes]
        # The encoder is quick, so its shapes may lie far apart: 256, 384, 512, 768, 1024, ...
        self.images = [ImageBucket(256 * size) for size in batch_sizes(-(-max_image_patches // 256))
                       ] if max_image_patches else []

    @staticmethod
    def _small(batch: int, top: int, padding: float) -> list[int]:
        """Short lists start with doublings: with a handful of blocks per batch padding costs next to nothing."""
        sizes, size = [], batch
        while size < min(16, top):
            sizes.append(size)
            size *= 2
        return sizes + spaced_sizes(min(size, top), top, 1, padding)

    def _prefill_buckets(self) -> list[PrefillBucket]:
        buckets = []
        for batch in self.prefill_batches:
            for tokens in self.token_sizes:
                if batch == 1 or batch * tokens <= self.max_prefill_tokens:
                    buckets.append(PrefillBucket(batch, tokens, 0))
        for i, tokens in enumerate(self.context_token_sizes):
            fewest_tokens = (self.context_token_sizes[i - 1] if i else 0) + 1
            for j, context in enumerate(self.context_sizes[1:], start=1):
                fewest_context = self.context_sizes[j - 1] + 1
                if tokens <= self.longest_chunk(context) and fewest_context * self.block_size + fewest_tokens <= self.max_model_len:
                    buckets.append(PrefillBucket(1, tokens, context, min(context, self.window_context)))
        return buckets

    # --- lookup --------------------------------------------------------------------------------------------------

    def find_prefill(self, batch: int, tokens: int, context_blocks: int) -> PrefillBucket:
        if context_blocks:
            if batch != 1:
                raise ValueError("prefill with context runs one sequence at a time")
            token_size = _round_up(self.context_token_sizes, tokens, "prefill chunk")
            context = _round_up(self.context_sizes, context_blocks, "context")
            return PrefillBucket(1, token_size, context, min(context, self.window_context))
        token_size = _round_up(self.token_sizes, tokens, "prefill chunk")
        return PrefillBucket(_round_up(self.prefill_batches, batch, "prefill batch"), token_size, 0)

    def longest_chunk(self, context_blocks: int) -> int:
        """How many tokens a prefill step may have behind so many blocks of context."""
        if not context_blocks:
            return self.max_prefill_tokens
        blocks = _round_up(self.context_sizes, context_blocks, "context")
        context = blocks * self.block_size
        fitting = [size for size in self.context_token_sizes
                   if size * (size + context) <= self.MAX_PAIRS or self.own_keys(size, blocks)]
        return fitting[-1] if fitting else self.context_token_sizes[0]

    def own_keys(self, tokens: int, context_blocks: int) -> bool:
        """See the function of the same name."""
        block = self.block_size
        return bool(self.plain_blocks and context_blocks) and own_keys(tokens + context_blocks * block,
                                                                       self.plain_blocks * block)

    def largest_chunk(self, limit: int, with_context: bool) -> int:
        """The largest prefill size up to ``limit``; 0 if there is none. Such a chunk needs no padding."""
        sizes = self.context_token_sizes if with_context else self.token_sizes
        index = bisect.bisect_right(sizes, limit)
        return sizes[index - 1] if index else 0

    def fits_prefill(self, batch: int, tokens: int) -> bool:
        """Whether ``batch`` context-free rows of up to ``tokens`` tokens share one warmed-up bucket."""
        if batch > self.prefill_batches[-1] or tokens > self.token_sizes[-1]:
            return False
        bucket = self.find_prefill(batch, tokens, 0)
        return bucket.batch == 1 or bucket.batch * bucket.tokens <= self.max_prefill_tokens

    def find_decode(self, batch: int, blocks: int, longest: int = 0) -> DecodeBucket:
        """``blocks`` counts the real rows only; every padding row needs one block of its own. ``longest`` is the number of
        blocks of the longest row. The graphs of a model with an index leave out the selection up to ``plain_blocks``
        per row, so as soon as one row has more, the bucket has to be larger than that."""
        size = _round_up(self.decode_batches, batch, "decode batch")
        needed = blocks + size - batch
        if self.plain_blocks and longest > self.plain_blocks:
            needed = max(needed, size * self.plain_blocks + 1)
        return DecodeBucket(size, _round_up(self._decode_sizes[size], needed, "decode blocks"))

    def fits_decode(self, batch: int, blocks: int) -> bool:
        if batch > self.decode_batches[-1]:
            return False
        size = _round_up(self.decode_batches, batch, "decode batch")
        return blocks + size - batch <= self._decode_sizes[size][-1]

    def find_image(self, patches: int) -> ImageBucket:
        return ImageBucket(_round_up([bucket.patches for bucket in self.images], patches, "image patches"))

    def summary(self) -> dict:
        images = {"image_patches": [bucket.patches for bucket in self.images]} if self.images else {}
        return {
            **images,
            "prefill_graphs": len(self.prefill),
            "decode_graphs": len(self.decode),
            "prefill_tokens": self.token_sizes,
            "prefill_context_blocks": self.context_sizes,
            "prefill_batches": self.prefill_batches,
            "decode_batches": self.decode_batches,
            "max_decode_blocks": self.max_decode_blocks,
        }
