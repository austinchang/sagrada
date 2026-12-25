"""Host-side bookkeeping of the KV cache.

The cache on the card is one array of equally sized blocks. This module only tracks who owns which block. A block is

* in use   - its reference count is positive; several sequences may share it,
* idle     - nobody uses it, but it still holds the KV of a known token prefix and can be picked up again,
* empty    - neither.

Idle and empty blocks together form the free list, ordered by how soon they should be overwritten: empty blocks
first, then idle blocks from least to most recently used.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from sagrada.images import FIRST_ROW

# Never handed out: padding rows read from it and write into it.
SCRATCH_BLOCK = 0


def chain_hash(parent: bytes, tokens: np.ndarray, pictures: bytes = b"") -> bytes:
    """Identity of a block: its own tokens plus everything before them.

    All tokens of a picture have the same number, so ``pictures`` has to say which picture it is and which part of it.
    A cryptographic hash, because a collision would serve one user the KV of another user's text.
    """
    digest = hashlib.blake2b(parent, digest_size=16)
    digest.update(np.asarray(tokens, dtype=np.int32).tobytes())
    digest.update(pictures)
    return digest.digest()


class OutOfBlocks(RuntimeError):
    """No free block is left; the scheduler has to preempt a sequence."""


class BlockPool:

    def __init__(self, num_blocks: int, enable_prefix_caching: bool):
        if num_blocks < 2:
            raise ValueError("the KV cache needs at least two blocks")
        self.num_blocks = num_blocks
        self.enable_prefix_caching = enable_prefix_caching
        self._references = [0] * num_blocks
        self._hash_of: list[bytes | None] = [None] * num_blocks
        self._cached: dict[bytes, int] = {}
        self._free: OrderedDict[int, None] = OrderedDict((block, None) for block in range(1, num_blocks))
        self.evictions = 0

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_usable(self) -> int:
        return self.num_blocks - 1

    @property
    def usage(self) -> float:
        return 1.0 - len(self._free) / self.num_usable

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks
        block, _ = self._free.popitem(last=False)
        old = self._hash_of[block]
        if old is not None:
            del self._cached[old]
            self._hash_of[block] = None
            self.evictions += 1
        self._references[block] = 1
        return block

    def acquire(self, block: int) -> None:
        """Adds a user to a cached block, taking it off the free list if it was idle."""
        if self._references[block] == 0:
            del self._free[block]
        self._references[block] += 1

    def release(self, blocks: list[int]) -> None:
        """Drops one reference per block. Pass them in sequence order: the tail of a prefix is evicted before its head."""
        for block in reversed(blocks):
            count = self._references[block] - 1
            if count < 0:
                raise RuntimeError(f"block {block} was released more often than it was acquired")
            self._references[block] = count
            if count == 0:
                self._free[block] = None
                if self._hash_of[block] is None:
                    self._free.move_to_end(block, last=False)

    def register(self, block: int, block_hash: bytes) -> None:
        """Publishes a completely filled block for reuse. The first block with a given content wins."""
        if self.enable_prefix_caching and self._hash_of[block] is None and block_hash not in self._cached:
            self._hash_of[block] = block_hash
            self._cached[block_hash] = block

    def forget(self, blocks: list[int]) -> None:
        """Takes blocks out of the prefix cache, because their contents cannot be trusted. Users keep them."""
        for block in blocks:
            old = self._hash_of[block]
            if old is not None:
                del self._cached[old]
                self._hash_of[block] = None
                if self._references[block] == 0:
                    self._free.move_to_end(block, last=False)

    def lookup(self, hashes: list[bytes]) -> list[int]:
        """Blocks holding the longest cached prefix of the given hash chain."""
        if not self.enable_prefix_caching:
            return []
        found = []
        for block_hash in hashes:
            block = self._cached.get(block_hash)
            if block is None:
                break
            found.append(block)
        return found

    def is_idle(self, block: int) -> bool:
        return self._references[block] == 0

    def reset_prefix_cache(self) -> None:
        """Forgets all cached prefixes. Blocks in use stay valid for their sequences."""
        for block in self._cached.values():
            self._hash_of[block] = None
        self._cached.clear()

    def check(self) -> None:
        """Raises if the bookkeeping is inconsistent (used by the tests and by ``sagrada doctor``)."""
        for block in range(1, self.num_blocks):
            if (self._references[block] == 0) != (block in self._free):
                raise AssertionError(f"block {block}: references {self._references[block]}, free {block in self._free}")
        if SCRATCH_BLOCK in self._free or self._references[SCRATCH_BLOCK]:
            raise AssertionError("the scratch block was handed out")
        for block_hash, block in self._cached.items():
            if self._hash_of[block] != block_hash:
                raise AssertionError(f"block {block} is cached under a stale hash")


class SnapshotPool:
    """Saved recurrent states, keyed by the hash of the prefix they summarise.

    KV blocks can be shared at any block boundary, but a recurrent state exists only for the exact prefix it was
    computed from. Models with such a state can therefore resume only where a snapshot was taken.
    """

    def __init__(self, size: int):
        self.size = size
        self._slot_of: OrderedDict[bytes, int] = OrderedDict()
        self._empty = list(range(size))

    def __contains__(self, key: bytes) -> bool:
        return key in self._slot_of

    def find(self, key: bytes) -> int | None:
        slot = self._slot_of.get(key)
        if slot is not None:
            self._slot_of.move_to_end(key)
        return slot

    def store(self, key: bytes) -> int | None:
        """Slot to save a new snapshot in, or None if there is nothing to do."""
        if self.size == 0:
            return None
        if key in self._slot_of:
            self._slot_of.move_to_end(key)
            return None
        slot = self._empty.pop() if self._empty else self._slot_of.popitem(last=False)[1]
        self._slot_of[key] = slot
        return slot

    def forget(self, keys: list[bytes]) -> None:
        for key in keys:
            slot = self._slot_of.pop(key, None)
            if slot is not None:
                self._empty.append(slot)

    def clear(self) -> None:
        self._slot_of.clear()
        self._empty = list(range(self.size))


class ImagePool:
    """Which rows of the table on the card hold which picture. The one that was not used for longest goes first."""

    def __init__(self, rows: int):
        self._empty = list(range(rows - 1, FIRST_ROW - 1, -1))
        self._rows: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self.encoded = 0
        self.reused = 0

    def find(self, key: bytes) -> np.ndarray | None:
        rows = self._rows.get(key)
        if rows is not None:
            self._rows.move_to_end(key)
        return rows

    def place(self, key: bytes, tokens: int, keep: set[bytes]) -> np.ndarray:
        """Finds rows for a new picture, at the expense of others, but not of those in ``keep``."""
        while len(self._empty) < tokens:
            oldest = next((other for other in self._rows if other not in keep), None)
            if oldest is None:
                raise RuntimeError(f"no room for a picture of {tokens} tokens")
            self.forget([oldest])
        rows = np.array(self._empty[-tokens:][::-1], dtype=np.int32)
        del self._empty[-tokens:]
        self._rows[key] = rows
        return rows

    def forget(self, keys: list[bytes]) -> None:
        for key in keys:
            rows = self._rows.pop(key, None)
            if rows is not None:
                self._empty.extend(rows.tolist())
