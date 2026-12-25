import random

import numpy as np
import pytest

from sagrada.core.block_pool import SCRATCH_BLOCK, BlockPool, OutOfBlocks, SnapshotPool, chain_hash


def test_empty_blocks_are_used_before_cached_ones_and_oldest_cache_goes_first():
    pool = BlockPool(6, True)
    first = [pool.allocate() for _ in range(3)]
    for index, block in enumerate(first):
        pool.register(block, bytes([index]))
    pool.release(first)
    assert SCRATCH_BLOCK not in first and pool.num_free == 5
    fresh = [pool.allocate(), pool.allocate()]
    assert not set(fresh) & set(first)
    # The tail of the released prefix is evicted before its head.
    assert pool.allocate() == first[2]
    assert pool.lookup([bytes([0]), bytes([1]), bytes([2])]) == first[:2]
    pool.check()


def test_shared_blocks_survive_until_the_last_user_leaves():
    pool = BlockPool(4, True)
    block = pool.allocate()
    pool.register(block, b"x")
    pool.acquire(block)
    pool.release([block])
    assert not pool.is_idle(block)
    pool.release([block])
    assert pool.is_idle(block) and pool.lookup([b"x"]) == [block]
    with pytest.raises(RuntimeError):
        pool.release([block])


def test_out_of_blocks():
    pool = BlockPool(3, True)
    pool.allocate(), pool.allocate()
    with pytest.raises(OutOfBlocks):
        pool.allocate()


def test_hash_covers_content_order_and_history():
    a, b = np.arange(4), np.arange(4, 8)
    root = chain_hash(b"", np.empty(0))
    assert chain_hash(chain_hash(root, a), b) != chain_hash(chain_hash(root, b), a)
    assert chain_hash(root, a) != chain_hash(chain_hash(b"tenant", np.empty(0)), a)


def test_random_operations_keep_the_books_balanced():
    rng = random.Random(1)
    pool = BlockPool(40, True)
    owned: list[list[int]] = []
    for step in range(20000):
        action = rng.random()
        if action < 0.45 and pool.num_free:
            size = rng.randint(1, min(6, pool.num_free))
            blocks = [pool.allocate() for _ in range(size)]
            for block in blocks:
                if rng.random() < 0.7:
                    pool.register(block, rng.randbytes(2))
            owned.append(blocks)
        elif action < 0.6:
            hits = pool.lookup([rng.randbytes(2)])
            for block in hits:
                pool.acquire(block)
            if hits:
                owned.append(hits)
        elif action < 0.99 and owned:
            pool.release(owned.pop(rng.randrange(len(owned))))
        elif action >= 0.99:
            pool.reset_prefix_cache()
        if step % 500 == 0:
            pool.check()
    for blocks in owned:
        pool.release(blocks)
    pool.check()
    assert pool.num_free == pool.num_usable


def test_snapshots_evict_the_least_recently_used():
    pool = SnapshotPool(2)
    a, b = pool.store(b"a"), pool.store(b"b")
    assert {a, b} == {0, 1} and pool.store(b"a") is None
    assert pool.store(b"c") == b and b"b" not in pool and pool.find(b"a") == a
    assert SnapshotPool(0).store(b"a") is None
