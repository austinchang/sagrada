"""Sampling decisions made on the host. Kept free of torch so the scheduler can be tested on its own."""
from __future__ import annotations

# From cheapest to most general; each is a separate graph on the device.
GREEDY, PLAIN, TOP_K, FULL = range(4)
MODE_NAMES = ("greedy", "plain", "top_k", "full")
# Requests with 1 <= top_k <= this limit avoid sorting the whole vocabulary.
TOP_K_LIMIT = 64


def choose_mode(temperature: float, top_k: int, top_p: float, min_p: float) -> int:
    if temperature == 0.0:
        return GREEDY
    if 0 < top_k <= TOP_K_LIMIT:
        return TOP_K
    if top_k == 0 and top_p >= 1.0 and min_p <= 0.0:
        return PLAIN
    return FULL


def merge_modes(modes: set[int]) -> int:
    """The cheapest single mode that is exact for every row of a batch."""
    modes = modes - {GREEDY}
    if not modes:
        return GREEDY
    return modes.pop() if len(modes) == 1 else FULL


def uniform(seed: int, position: int) -> float:
    """The random number for output token ``position`` of a request, in [0, 1). A stateless 64-bit mix."""
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + (position + 1) * 0xD1B54A32D192ED03) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return (x >> 40) / float(1 << 24)
