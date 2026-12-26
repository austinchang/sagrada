"""Scheduler behaviour with a fake device, so thousands of steps run in seconds."""
import random

import numpy as np
import pytest

from sagrada.core.block_pool import SCRATCH_BLOCK, BlockPool, SnapshotPool
from sagrada.core.buckets import Buckets, DecodeBucket, PrefillBucket
from sagrada.core.params import OverloadedError, RequestError, SamplingParams
from sagrada.core.plan import BatchResult
from sagrada.core.scheduler import NeedResults, Scheduler
from sagrada.core.sequence import EngineRequest, FinishReason
from sagrada.model.decoder import decode_sizes, prefill_sizes
from sagrada.model.spec import NgramSpec
from sagrada.ngrams import PIECE_BITS, NgramHash

NGRAMS = NgramSpec(layers=(0, 2), dim=16, order=3, heads_per_order=2, table_size=1000, seed=1234, conv_kernel=4,
                   boundary=5)
HASHES = [NgramHash.create(NGRAMS, 200, table) for table in range(2)]


def ngram_products(hashing: NgramHash, tokens: list[int], index: int) -> list[int]:
    """One product per token that counts at ``index``, the newest first, with nothing but Python's own integers."""
    recent = [int(tokens[i]) if i >= 0 else NGRAMS.boundary for i in range(index, index - NGRAMS.order, -1)]
    if recent[1] == NGRAMS.boundary:
        recent[2] = NGRAMS.boundary
    return [token * factor for token, factor in zip(recent, hashing.multipliers)]


def ngram_rows(tokens: list[int], index: int) -> list[int]:
    """The rows of all tables of both layers."""
    rows = []
    for hashing in HASHES:
        own, first, second = ngram_products(hashing, tokens, index)
        for head, size in enumerate(hashing.sizes):
            rows.append((own ^ first if head < NGRAMS.heads_per_order else own ^ first ^ second) % size)
    return rows


class FakeDevice:
    """Checks every plan against the rules the real graphs depend on, and mirrors the KV cache as token ids.

    A decode step may only read positions that hold exactly the tokens of its own sequence. That catches any block
    that is reused, shared or skipped wrongly.
    """

    def __init__(self, scheduler: Scheduler, num_blocks: int, stateful: bool):
        self.s, self.bs, self.stateful = scheduler, scheduler.block_size, stateful
        self.kv = np.full((num_blocks, self.bs), -1, dtype=np.int64)
        self.prefix = np.zeros((num_blocks, self.bs), dtype=np.int64)  # hash of the whole prefix up to a position
        self.board = np.zeros(scheduler.max_num_seqs + 1, dtype=np.int64)
        self.state = [0] * (scheduler.max_num_seqs + 1)
        self.saved: dict[int, int] = {}
        self.prefill_buckets, self.decode_buckets = set(scheduler.buckets.prefill), set(scheduler.buckets.decode)

    @staticmethod
    def mix(history: int, token: int) -> int:
        return (history * 1000003 + int(token) + 7) % (2**61 - 1)

    def next_token(self, history: int) -> int:
        return history % 97 + 3

    def run(self, plan) -> list[BatchResult]:
        return [self._batch(plan.step, i, batch) for i, batch in enumerate(plan.batches)]

    def _batch(self, step, index, batch):
        for slot, row in batch.restore:
            self.state[row] = self.saved[slot]
        histories = self._prefill(batch) if batch.kind == "prefill" else self._decode(batch)
        for slot, row in batch.save:
            self.saved[slot] = self.state[row]
        if batch.mode is None:
            return BatchResult(step, index, None)
        tokens = np.array([self.next_token(h) for h in histories], dtype=np.int64)
        for row, token in zip(batch.board_rows, tokens):
            self.board[row] = token
        return BatchResult(step, index, tokens)

    def _prefill(self, batch):
        bucket = PrefillBucket(*batch.bucket)
        assert bucket in self.prefill_buckets
        size, tokens, context, window = bucket.key
        tables = NGRAMS.tables if self.s.ngrams else 0
        sizes = prefill_sizes(size, tokens, context, window, self.bs, ngram_tables=tables)
        ids, past, lengths, rows, writes, reads, w_reads, ngrams = np.split(batch.ints, np.cumsum(sizes)[:-1])
        ids, writes, ngrams = ids.reshape(size, tokens), writes.reshape(size, -1), ngrams.reshape(size, tokens, tables)
        reads, w_reads = reads.reshape(size, context), w_reads.reshape(size, window)
        histories = []
        for lane in range(size):
            done = past[lane] // self.bs
            assert past[lane] % self.bs == 0 and done <= context
            history = 0
            if done:
                last = reads[lane, done - 1]
                history = int(self.prefix[last, -1])
                expected = 0
                for block in reads[lane, :done]:
                    for offset in range(self.bs):
                        expected = self.mix(expected, self.kv[block, offset])
                assert expected == history, "the context blocks do not form one prefix"
                if window:
                    count = min(window, done)
                    assert list(w_reads[lane, window - count:]) == list(reads[lane, done - count:done])
                if self.stateful and rows[lane] != self.s.max_num_seqs:
                    assert self.state[rows[lane]] == history, "the recurrent state belongs to a different prefix"
            if tables and rows[lane] != self.s.max_num_seqs:
                known = [*self.kv[reads[lane, :done]].ravel(), *ids[lane, :lengths[lane]]]
                for offset in range(lengths[lane]):
                    assert list(ngrams[lane, offset]) == ngram_rows(known, past[lane] + offset)
            for offset in range(lengths[lane]):
                block = writes[lane, offset // self.bs]
                history = self.mix(history, ids[lane, offset])
                if rows[lane] != self.s.max_num_seqs:
                    assert block != SCRATCH_BLOCK
                    self.kv[block, offset % self.bs] = ids[lane, offset]
                    self.prefix[block, offset % self.bs] = history
            self.state[rows[lane]] = history
            histories.append(history)
        return histories

    def _decode(self, batch):
        bucket = DecodeBucket(*batch.bucket)
        assert bucket in self.decode_buckets
        size, blocks = bucket.key
        width = self.s.buckets.window_blocks
        extra = (self.s.group, *((len(HASHES), NGRAMS.order - 1) if self.s.ngrams else (0, 0)))
        (ids, use_host, rows, positions, places, current, reads, groups, usage, w_reads, w_first, w_last, group_slots,
         ngrams, _) = np.split(batch.ints, np.cumsum(decode_sizes(size, blocks, width, *extra))[:-1])
        assert list(places) == list(positions), "without pictures, a token's place is its position"
        assert groups.min() == 0 and set(range(size)) <= set(groups.tolist()), "every row needs a block"
        histories = []
        for lane in range(size):
            if rows[lane] == self.s.max_num_seqs:
                histories.append(0)
                continue
            token = ids[lane] if use_host[lane] else self.board[rows[lane]]
            position, bs = positions[lane], self.bs
            mine = reads[groups == lane]
            used = usage[groups == lane]
            assert len(mine) == position // bs + 1 and mine[-1] == current[lane]
            assert list(used) == [bs] * (len(mine) - 1) + [position % bs + 1]
            history = 0
            for p in range(position):
                history = self.mix(history, self.kv[mine[p // bs], p % bs])
            if position:
                before = position - 1
                assert history == self.prefix[mine[before // bs], before % bs], "read KV of another sequence"
            if self.stateful:
                assert self.state[rows[lane]] == history
            if self.s.group:
                assert group_slots[lane] * self.s.group <= current[lane] * bs + position % bs < (
                    group_slots[lane] + 1) * self.s.group
            if self.s.ngrams:
                known = [*(self.kv[mine[p // bs], p % bs] for p in range(position)), 0]
                pieces = ngrams.reshape(size, len(HASHES), NGRAMS.order - 1, -1)[lane]
                for hashing, of_layer in zip(HASHES, pieces):
                    _, first, second = ngram_products(hashing, known, position)
                    told = [sum(int(piece) << (PIECE_BITS * i) for i, piece in enumerate(row)) for row in of_layer]
                    assert told == [first, first ^ second]
            history = self.mix(history, token)
            self.kv[current[lane], position % bs] = token
            self.prefix[current[lane], position % bs] = history
            self.state[rows[lane]] = history
            if width:
                seen = []
                for block, first, last in zip(w_reads.reshape(size, width)[lane], w_first.reshape(size, width)[lane],
                                              w_last.reshape(size, width)[lane]):
                    seen += [(int(block), o) for o in range(first, last)]
                lowest = max(0, position - self.s.buckets.window + 1)
                assert seen == [(int(mine[p // bs]), p % bs) for p in range(lowest, position + 1)]
            histories.append(history)
        return histories


def build(num_blocks=60, max_num_seqs=6, window=None, stateful=False, caching=True, max_model_len=120, chunk=32,
          block_size=8, **kwargs):
    buckets = Buckets(block_size=block_size, max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                      max_prefill_chunk=chunk, max_prefill_seqs=3, num_blocks=num_blocks, padding=0.25,
                      context_padding=0.5, window=window)
    scheduler = Scheduler(buckets=buckets, pool=BlockPool(num_blocks, caching), max_num_seqs=max_num_seqs,
                          snapshots=SnapshotPool(4) if stateful else None, **kwargs)
    return scheduler, FakeDevice(scheduler, num_blocks, stateful)


def expected_output(device: FakeDevice, prompt, count):
    history = 0
    for token in prompt:
        history = device.mix(history, token)
    out = []
    for _ in range(count):
        out.append(device.next_token(history))
        history = device.mix(history, out[-1])
    return out


def drive(scheduler, device, arrivals, depth=2, abort_rate=0.0, seed=0):
    """Runs the scheduler like the engine does, with up to ``depth`` steps outstanding."""
    rng = random.Random(seed)
    outputs, reasons, pipeline, steps = {}, {}, [], 0
    arrivals = list(arrivals)
    while arrivals or scheduler.has_work or pipeline:
        for _ in range(rng.randint(0, 2)):
            if arrivals:
                sequence = scheduler.add(arrivals.pop(0))
                sequence.blocked = rng.random() < 0.15
        for sequence in scheduler.waiting:
            sequence.blocked = sequence.blocked and rng.random() < 0.8
        if abort_rate and scheduler.sequences and rng.random() < abort_rate:
            victim = rng.choice(list(scheduler.sequences))
            scheduler.abort(victim)
            reasons[victim] = FinishReason.ABORT
        while len(pipeline) < depth and (not pipeline or scheduler.allows_overlap):
            try:
                step = scheduler.schedule()
            except NeedResults:
                break
            if step is None:
                break
            pipeline.append((step, device.run(step.plan)))
        if pipeline:
            step, results = pipeline.pop(0)
            for result in results:
                for event in scheduler.complete(step, result):
                    outputs.setdefault(event.request_id, []).append(event.token)
                    if event.finish_reason:
                        reasons[event.request_id] = event.finish_reason
        steps += 1
        assert steps < 200_000, "no progress"
        if steps % 50 == 0:
            scheduler.pool.check()
    scheduler.pool.check()
    assert scheduler.pool.num_free == scheduler.pool.num_usable
    assert len(scheduler._free_rows) == scheduler.max_num_seqs
    return outputs, reasons


def requests(count, seed, longest=100, most=30, shared=0.5):
    rng = random.Random(seed)
    common = [rng.randint(3, 90) for _ in range(longest)]
    result = []
    for index in range(count):
        length = rng.randint(1, longest)
        keep = rng.randint(0, length) if rng.random() < shared else 0
        prompt = common[:keep] + [rng.randint(3, 90) for _ in range(length - keep)]
        result.append(EngineRequest(f"r{index}", prompt, SamplingParams(max_tokens=rng.randint(1, most),
                                                                        temperature=0.0), 0,
                                    priority=rng.choice((0, 0, 0, 1))))
    return result


@pytest.mark.parametrize("depth", (1, 2))
@pytest.mark.parametrize("options", (dict(), dict(window=20), dict(stateful=True), dict(caching=False),
                                     dict(group=4), dict(stateful=True, group=4, ngrams=HASHES),
                                     dict(num_blocks=17), dict(num_blocks=18, stateful=True),
                                     dict(num_blocks=20, window=9), dict(max_num_seqs=1), dict(chunk=8),
                                     dict(chunk=256, max_model_len=600, num_blocks=200, longest=590),
                                     dict(chunk=256, max_model_len=600, num_blocks=200, longest=590, stateful=True),
                                     dict(chunk=320, max_model_len=600, num_blocks=100, longest=400, window=100),
                                     dict(block_size=16, chunk=16, max_model_len=100, num_blocks=9)))
def test_random_load_produces_exact_outputs(options, depth):
    options = dict(options)
    longest = options.pop("longest", 100)
    for seed in range(6):
        scheduler, device = build(**options)
        load = requests(60, seed, longest=min(longest, scheduler.buckets.max_model_len - 1))
        outputs, reasons = drive(scheduler, device, load, depth, seed=seed)
        for request in load:
            count = min(request.params.max_tokens, scheduler.buckets.max_model_len - len(request.prompt_ids))
            assert outputs[request.request_id] == expected_output(device, request.prompt_ids, count)
            assert reasons[request.request_id] is FinishReason.LENGTH


def test_chunks_of_a_long_prompt_need_no_padding():
    """Only the last chunk of a prompt has a size the scheduler cannot choose."""
    scheduler, device = build(chunk=256, max_model_len=1000, num_blocks=300)
    prompt = [3 + i % 80 for i in range(900)]
    outputs, _ = drive(scheduler, device, [EngineRequest("a", prompt, SamplingParams(max_tokens=1), 0)], depth=1)
    assert outputs["a"] == expected_output(device, prompt, 1)
    assert scheduler.stats.steps == 4 and scheduler.stats.padded_tokens < 1000


def test_small_cache_forces_preemption_and_still_answers_correctly():
    scheduler, device = build(num_blocks=17)
    load = requests(40, 3, longest=60, most=60, shared=0.0)
    outputs, _ = drive(scheduler, device, load)
    assert scheduler.stats.preemptions > 0
    for request in load:
        count = min(request.params.max_tokens, 120 - len(request.prompt_ids))
        assert outputs[request.request_id] == expected_output(device, request.prompt_ids, count)


@pytest.mark.parametrize("stateful", (False, True))
def test_aborts_at_any_time_leak_nothing(stateful):
    for seed in range(8):
        scheduler, device = build(num_blocks=30, stateful=stateful)
        load = requests(80, seed)
        outputs, reasons = drive(scheduler, device, load, abort_rate=0.15, seed=seed)
        assert set(reasons) == {r.request_id for r in load}
        for request in load:
            got = outputs.get(request.request_id, [])
            assert got == expected_output(device, request.prompt_ids, len(got))


def test_prefix_cache_is_used_and_respects_the_salt():
    scheduler, device = build(num_blocks=100)
    prompt = list(range(3, 83))
    params = SamplingParams(max_tokens=2, temperature=0.0)
    drive(scheduler, device, [EngineRequest("a", prompt, params, 0)])
    drive(scheduler, device, [EngineRequest("b", prompt, params, 0)])
    assert scheduler.stats.cached_prompt_tokens == 72  # nine of ten blocks; the last one yields the logits
    drive(scheduler, device, [EngineRequest("c", prompt, params, 0, cache_salt="other")])
    assert scheduler.stats.cached_prompt_tokens == 72


def test_multi_turn_reuses_the_previous_answer():
    scheduler, device = build(num_blocks=100)
    prompt = list(range(3, 35))
    out, _ = drive(scheduler, device, [EngineRequest("a", prompt, SamplingParams(max_tokens=17, temperature=0.0), 0)])
    follow_up = prompt + out["a"] + [5, 6, 7]
    drive(scheduler, device, [EngineRequest("b", follow_up, SamplingParams(max_tokens=1, temperature=0.0), 0)])
    assert scheduler.stats.cached_prompt_tokens == 48


def test_state_snapshots_allow_reuse_only_where_a_state_was_saved():
    scheduler, device = build(num_blocks=100, stateful=True)
    params = SamplingParams(max_tokens=2, temperature=0.0)
    prompt = list(range(3, 63))  # 60 tokens: chunks end at 32 and, for the snapshot, at 56
    drive(scheduler, device, [EngineRequest("a", prompt, params, 0)])
    drive(scheduler, device, [EngineRequest("b", prompt + [9] * 20, params, 0)])
    assert scheduler.stats.cached_prompt_tokens == 56
    drive(scheduler, device, [EngineRequest("c", prompt[:45] + [9] * 20, params, 0)])
    assert scheduler.stats.cached_prompt_tokens == 56 + 32


def test_decoding_continues_while_a_long_prompt_is_prefilled():
    scheduler, device = build(num_blocks=100, chunk=16)
    scheduler.add(EngineRequest("short", [5, 6], SamplingParams(max_tokens=50, temperature=0.0), 0))
    step = scheduler.schedule()
    for result in device.run(step.plan):
        scheduler.complete(step, result)
    scheduler.add(EngineRequest("long", [7] * 100, SamplingParams(max_tokens=1, temperature=0.0), 0))
    while scheduler.sequences.get("long"):
        step = scheduler.schedule()
        assert step.plan.batches[0].kind == "decode"
        assert sum(PrefillBucket(*b.bucket).tokens for b in step.plan.batches[1:]) <= 16
        for result in device.run(step.plan):
            scheduler.complete(step, result)


def test_admission_errors():
    scheduler, _ = build(max_waiting=1)
    params = SamplingParams(max_tokens=1)
    for prompt in ([], [3] * 120):
        with pytest.raises(RequestError):
            scheduler.add(EngineRequest("x", prompt, params, 0))
    scheduler.add(EngineRequest("a", [3], params, 0))
    with pytest.raises(RequestError, match="already in use"):
        scheduler.add(EngineRequest("a", [3], params, 0))
    for index in range(scheduler.max_num_seqs):  # all places plus one in the queue
        scheduler.add(EngineRequest(str(index), [3], params, 0))
    with pytest.raises(OverloadedError, match="overloaded"):
        scheduler.add(EngineRequest("b", [3], params, 0))


def test_a_blocked_sequence_does_not_hold_up_the_queue():
    scheduler, _ = build()
    params = SamplingParams(max_tokens=1)
    first = scheduler.add(EngineRequest("first", [3], params, 0))
    first.blocked = True
    assert scheduler.schedule() is None and scheduler.has_work
    scheduler.add(EngineRequest("second", [4], params, 0))
    assert [s.request_id for s in scheduler.schedule().members[0] if s] == ["second"]
    first.blocked = False
    assert [s.request_id for s in scheduler.schedule().members[0] if s] == ["first"]
