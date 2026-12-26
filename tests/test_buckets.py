import random

import pytest

from sagrada.core.buckets import Buckets, batch_sizes, spaced_sizes


def make(**overrides):
    defaults = dict(block_size=128, max_model_len=32768, max_num_seqs=32, max_prefill_chunk=4096, max_prefill_seqs=4,
                    num_blocks=6000, padding=0.25, context_padding=0.5)
    return Buckets(**{**defaults, **overrides})


def test_spacing_is_tight_and_covers_the_range():
    for first, last, step, padding in ((1, 256, 1, 0.25), (1, 32, 1, 0.5), (8, 999, 1, 0.1), (4, 4, 1, 0.25)):
        sizes = spaced_sizes(first, last, step, padding)
        assert sizes[0] == first and sizes[-1] == last and sizes == sorted(set(sizes))
        for a, b in zip(sizes, sizes[1:]):
            assert b <= max(a + step, a * (1 + padding))
    for largest in range(1, 130):
        sizes = batch_sizes(largest)
        assert sizes[0] == 1 and sizes[-1] == largest and sizes == sorted(set(sizes))


@pytest.mark.parametrize("window", (None, 128, 4096))
@pytest.mark.parametrize("shape", ({}, dict(max_model_len=1000, block_size=16, max_prefill_chunk=48, num_blocks=70),
                                   dict(max_num_seqs=1, max_prefill_seqs=1), dict(max_model_len=100, num_blocks=2),
                                   dict(max_num_seqs=48, max_model_len=131072, num_blocks=2000)))
def test_every_reachable_shape_has_a_warmed_bucket(shape, window):
    buckets = make(window=window, **shape)
    prefill, decode = set(buckets.prefill), set(buckets.decode)
    assert len(prefill) == len(buckets.prefill) and len(decode) == len(buckets.decode)
    bs, limit = buckets.block_size, buckets.max_model_len
    rng = random.Random(0)
    for _ in range(3000):
        done = rng.randrange(0, buckets.blocks_per_seq)
        room = min(limit - 1 - done * bs, buckets.longest_chunk(done))
        if room >= 1:
            assert buckets.find_prefill(1, rng.randint(1, room), done) in prefill
        batch, tokens = rng.randint(1, buckets.prefill_batches[-1]), rng.randint(1, buckets.max_prefill_tokens)
        if buckets.fits_prefill(batch, tokens):
            assert buckets.find_prefill(batch, tokens, 0) in prefill
        rows = rng.randint(1, buckets.decode_batches[-1])
        blocks = rng.randint(rows, rows * buckets.blocks_per_seq)
        if buckets.fits_decode(rows, blocks):
            bucket = buckets.find_decode(rows, blocks)
            assert bucket in decode and bucket.batch >= rows and bucket.blocks >= blocks + bucket.batch - rows
    # The scheduler relies on this to make progress: a single sequence of any length can always be decoded.
    assert buckets.fits_decode(1, buckets.blocks_per_seq)


def test_steps_get_smaller_with_a_longer_context():
    """The memory of the largest graphs must not grow with the context length."""
    short, long = make(max_model_len=32768), make(max_model_len=262144, max_num_seqs=16)
    assert short.longest_chunk(short.blocks_per_seq - 1) == short.max_prefill_tokens
    assert long.longest_chunk(0) == long.max_prefill_tokens > long.longest_chunk(1000) > long.longest_chunk(2000) > 0
    for bucket in long.prefill:
        assert bucket.tokens * (bucket.tokens + bucket.context * long.block_size) <= long.MAX_PAIRS
    assert max(bucket.blocks for bucket in long.decode) <= long.MAX_DECODE_TOKENS // long.block_size


@pytest.mark.parametrize("shape", ({}, dict(num_blocks=70), dict(max_num_seqs=16, max_model_len=8192, lanes=2),
                                   dict(max_model_len=2048), dict(max_num_seqs=3, max_model_len=2049)))
def test_a_row_above_the_budget_gets_a_graph_that_selects(shape):
    """The layers select groups in all graphs with more than ``plain_blocks`` blocks per row, and in no other."""
    buckets, rng = make(plain_blocks=16, **shape), random.Random(0)
    warmed = set(buckets.decode)
    for _ in range(3000):
        rows = rng.randint(1, buckets.decode_batches[-1])
        lengths = [rng.randint(1, rng.choice((16, buckets.blocks_per_seq))) for _ in range(rows)]
        lengths = [min(length, buckets.blocks_per_seq) for length in lengths]
        if buckets.fits_decode(rows, sum(lengths)):
            bucket = buckets.find_decode(rows, sum(lengths), max(lengths))
            assert bucket in warmed
            assert max(lengths) <= 16 or bucket.blocks > 16 * bucket.batch
