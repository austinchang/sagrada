"""Which rows of the n-gram tables belong to a token (Qwen4's per-layer embedding).

A row number is a hash of the last two or three tokens: products with 45-bit numbers, combined by exclusive or, modulo a
prime number. The hash has to be right to the last bit, because its neighbours are the vectors of some other text, and
the cards have no 64-bit integers. So the host computes it wherever it knows the tokens, which is always the case in a
prefill step. In a decode step the newest token may still be on its way from the card. There the host sends what it
knows, and the card finishes the hash with small pieces of the numbers and tables (see :meth:`NgramHash.tables`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sagrada.model.spec import NgramSpec

# The products have at most 63 bits. The card handles them in pieces of 9 bits.
PIECE_BITS, PIECES = 9, 7

_MASK = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix(value: int) -> int:
    value = (value + _GAMMA) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return value ^ (value >> 31)


def _multipliers(vocab_size: int, order: int, table: int, seed: int) -> list[int]:
    """Odd numbers whose product with any token number fits into 63 bits."""
    bound = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    start = seed + 10007 * table
    return [2 * (_splitmix((start + _GAMMA * (index + 1)) & _MASK) % bound) + 1 for index in range(order)]


def _primes_from(start: int, count: int) -> list[int]:
    found, value = [], start
    while len(found) < count:
        if value > 1 and all(value % divisor for divisor in range(2, math.isqrt(value) + 1)):
            found.append(value)
        value += 1
    return found


def split_pieces(values: np.ndarray) -> np.ndarray:
    """[..., PIECES] int32, the lowest bits first."""
    shifts = np.arange(PIECES, dtype=np.int64) * PIECE_BITS
    return ((values[..., None] >> shifts) & ((1 << PIECE_BITS) - 1)).astype(np.int32)


@dataclass(frozen=True)
class NgramHash:
    """The hash of one n-gram layer."""
    spec: NgramSpec
    vocab_size: int
    multipliers: tuple[int, ...]  # one per position, the newest token first
    sizes: tuple[int, ...]  # rows of the table of every head

    @classmethod
    def create(cls, spec: NgramSpec, vocab_size: int, table: int) -> NgramHash:
        """``table`` counts the n-gram layers of the model from 0. No two heads of a model share a table size."""
        primes = _primes_from(spec.table_size, (table + 1) * spec.heads)
        return cls(spec, vocab_size, tuple(_multipliers(vocab_size, spec.order, table, spec.seed)),
                   tuple(primes[table * spec.heads:]))

    def _products(self, history: np.ndarray) -> np.ndarray:
        """history is [tokens, order], the newest token first. Returns the hash before the division, [tokens, order - 1]:
        for the last two tokens, the last three, ..."""
        products = history.astype(np.int64) * np.array(self.multipliers, dtype=np.int64)
        return np.bitwise_xor.accumulate(products, axis=1)[:, 1:]

    def _history(self, tokens: np.ndarray, start: int, stop: int) -> np.ndarray:
        """The last ``order`` tokens at every position from ``start`` to ``stop``. What lies before the beginning of the
        text or on the other side of a boundary counts as a boundary."""
        order, boundary = self.spec.order, self.spec.boundary
        first = max(0, start - order + 1)
        known = tokens[first:stop].astype(np.int64)
        missing = order - 1 - (start - first)
        padded = np.concatenate((np.full(missing, boundary, dtype=np.int64), known))
        return self._cut(np.lib.stride_tricks.sliding_window_view(padded, order)[:, ::-1].copy())

    def _cut(self, history: np.ndarray) -> np.ndarray:
        """Hides what lies on the other side of a boundary."""
        crossed = np.zeros(len(history), dtype=bool)
        for shift in range(1, self.spec.order):
            history[crossed, shift] = self.spec.boundary
            crossed |= history[:, shift] == self.spec.boundary
        return history

    def rows(self, tokens: np.ndarray, start: int, stop: int) -> np.ndarray:
        """Row of every head's table for the tokens from ``start`` to ``stop``: int32, [stop - start, heads]."""
        products = self._products(self._history(tokens, start, stop))
        sizes = np.array(self.sizes, dtype=np.int64).reshape(-1, self.spec.heads_per_order)
        return (products[:, :, None] % sizes).reshape(stop - start, -1).astype(np.int32)

    def before(self, recent: np.ndarray) -> np.ndarray:
        """What earlier tokens contribute to the hash of the next one: int32, [rows, order - 1, PIECES]. ``recent`` is
        [rows, order - 1], the newest token first, with a boundary where there is none."""
        own = np.zeros((len(recent), 1), dtype=np.int64)  # leaves no trace in a product
        return split_pieces(self._products(self._cut(np.concatenate((own, recent), axis=1))))

    # --- for the card --------------------------------------------------------------------------------------------

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        """What the card needs to finish a hash with additions only.

        The first table has the pieces of every token's own product, [vocab, PIECES]. A division distributes over a sum,
        so the second one holds what each value of each piece leaves over, [heads, PIECES, 2 ** PIECE_BITS].
        """
        own = split_pieces(np.arange(self.vocab_size, dtype=np.int64) * self.multipliers[0])
        weights = [pow(2, PIECE_BITS * piece) for piece in range(PIECES)]
        values = np.arange(1 << PIECE_BITS, dtype=np.int64)
        rest = np.array([[values * (weight % size) % size for weight in weights] for size in self.sizes])
        return own, rest.astype(np.int32)
