"""Continuous batching.

Every step advances all decoding sequences by one token and spends a bounded token budget on prefill, so long prompts
are worked off in chunks next to ongoing generations. When the KV cache runs out, the most recently admitted sequence
is preempted: its blocks are released and it is computed again later, normally straight from the prefix cache.

All decisions are made on the host's view of *scheduled* work. The device executes plans strictly in order, so a block
or a row released here can be handed out again at once: whatever an earlier plan still writes to it lands before
anything a later plan writes.
"""
from __future__ import annotations

import bisect
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from sagrada.core.block_pool import SCRATCH_BLOCK, BlockPool, ImagePool, SnapshotPool
from sagrada.core.buckets import Buckets, DecodeBucket, PrefillBucket
from sagrada.core.modes import merge_modes, uniform
from sagrada.core.params import OverloadedError, RequestError
from sagrada.core.plan import NOT_FINITE, BatchResult, HostRequest, StepBatch, StepPlan, TokenLogprobs
from sagrada.core.sequence import EngineRequest, FinishReason, Sequence
from sagrada.images import SCRATCH_ROW, ImageInput
from sagrada.ngrams import NgramHash


@dataclass
class TokenEvent:
    """Progress of one request, as reported to the API process."""
    request_id: str
    token: int | None
    finish_reason: FinishReason | None = None
    logprobs: TokenLogprobs | None = None
    error: str | None = None
    refused: bool = False  # the error is the request's own fault
    prompt_tokens: int = 0
    cached_tokens: int = 0
    # Seconds since the epoch, for latency metrics.
    first_scheduled: float | None = None


@dataclass
class ScheduledStep:
    plan: StepPlan
    # For every batch: the sequence behind each real row, or None where the row does not sample.
    members: list[list[Sequence | None]]
    scheduled_tokens: int = 0
    padded_tokens: int = 0


@dataclass
class SchedulerStats:
    preemptions: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    generated_tokens: int = 0
    scheduled_tokens: int = 0
    padded_tokens: int = 0
    steps: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0


@dataclass
class _Group:
    """Context-free prefill rows that will share one forward pass."""
    rows: list[tuple[Sequence, int]] = field(default_factory=list)

    @property
    def longest(self) -> int:
        return max((chunk for _, chunk in self.rows), default=0)


class NeedResults(Exception):
    """Scheduling cannot continue before the outstanding steps have reported their tokens."""


class Scheduler:

    def __init__(self, *, buckets: Buckets, pool: BlockPool, max_num_seqs: int, max_waiting: int = 0,
                 snapshots: SnapshotPool | None = None, images: ImagePool | None = None, max_image_tokens: int = 0,
                 group: int = 0, ngrams: list[NgramHash] | None = None):
        """``group`` tokens share an entry of the model's index, if it has one. ``ngrams`` are the hashes of its layers
        with n-gram tables."""
        self.buckets = buckets
        self.block_size = buckets.block_size
        self.drafts = buckets.lanes > 1  # every sequence has a second row in decode steps, for a drafted token
        self.pool = pool
        self.snapshots = snapshots
        self.images = images
        self.max_image_tokens = max_image_tokens
        self.group = group
        self.ngrams = ngrams or []
        self.max_num_seqs = max_num_seqs
        self.max_waiting = max_waiting
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in admission order
        self.sequences: dict[str, Sequence] = {}
        self.stats = SchedulerStats()
        self._free_rows = list(range(max_num_seqs - 1, -1, -1))
        # State restores (snapshot slot, row) waiting for the next batch. They run before that batch, so no snapshot
        # taken later in the same plan can overwrite the slot first.
        self._restores: list[tuple[int, int]] = []
        self._host_known: set[str] = set()
        self._host_release: list[str] = []
        self._scrub: list[int] = []
        self._arrivals = 0
        self._steps = 0

    # --- requests ------------------------------------------------------------------------------------------------

    def add(self, request: EngineRequest) -> Sequence:
        if request.request_id in self.sequences:
            raise RequestError(f"request id {request.request_id!r} is already in use")
        length, limit = len(request.prompt_ids), self.buckets.max_model_len
        if length == 0:
            raise RequestError("the prompt is empty")
        if length >= limit:
            raise RequestError(f"the prompt has {length} tokens, but the context length is {limit} and at least one "
                               "token must be left for the answer")
        if request.images:
            self._check_images(request.images, length)
        # Counted against all sequences: a burst arrives in the queue as a whole, also when there are free places.
        if self.max_waiting and len(self.sequences) >= self.max_num_seqs + self.max_waiting:
            raise OverloadedError(f"the server is overloaded: {len(self.sequences)} requests are in progress")
        max_tokens = min(request.params.max_tokens, limit - length)
        sequence = Sequence(request, self._arrivals, self.block_size, max_tokens)
        self._arrivals += 1
        self.sequences[request.request_id] = sequence
        self._enqueue(sequence)
        return sequence

    def _check_images(self, images: list[ImageInput], length: int) -> None:
        if self.images is None:
            raise RequestError("this server handles text only")
        done = 0
        for image in images:
            if image.start < done or image.stop > length:
                raise RequestError("the pictures do not lie one after the other within the prompt")
            if image.tokens > self.max_image_tokens:
                raise RequestError(f"a picture takes {image.tokens} tokens; at most {self.max_image_tokens} are possible")
            done = image.stop

    def _enqueue(self, sequence: Sequence) -> None:
        """Lower priority value first, then arrival order. A preempted sequence keeps its place by arrival."""
        key = (sequence.request.priority, sequence.order)
        if not self.waiting or key > self._key(self.waiting[-1]):
            self.waiting.append(sequence)
            return
        position = bisect.bisect_left([self._key(s) for s in self.waiting], key)
        self.waiting.insert(position, sequence)

    @staticmethod
    def _key(sequence: Sequence) -> tuple[int, int]:
        return sequence.request.priority, sequence.order

    def abort(self, request_id: str, reason: FinishReason = FinishReason.ABORT) -> bool:
        sequence = self.sequences.get(request_id)
        if sequence is None:
            return False
        if not sequence.running:
            self.waiting.remove(sequence)
        sequence.finish_reason = reason
        self._retire(sequence)
        return True

    def _retire(self, sequence: Sequence) -> None:
        if sequence.running:
            self._stop_running(sequence)
        del self.sequences[sequence.request_id]
        if sequence.request_id in self._host_known:
            self._host_known.discard(sequence.request_id)
            self._host_release.append(sequence.request_id)

    def _stop_running(self, sequence: Sequence) -> None:
        self.running.remove(sequence)
        self._restores = [entry for entry in self._restores if entry[1] != sequence.row]
        self._free_rows.append(sequence.row)
        sequence.row = -1
        self.pool.release(sequence.take_blocks())

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    @property
    def in_flight(self) -> bool:
        return any(sequence.in_flight for sequence in self.running)

    @property
    def allows_overlap(self) -> bool:
        """Host-side sampling needs each token before the next step, so such requests force lock-step execution."""
        return not any(sequence.params.needs_host for sequence in self.running)

    # --- scheduling ----------------------------------------------------------------------------------------------

    def schedule(self) -> ScheduledStep | None:
        """Plans the next step. Raises NeedResults if outstanding tokens are needed to decide."""
        while True:
            step = ScheduledStep(StepPlan(self._steps, []), [])
            self._schedule_decode(step)
            self._schedule_prefill(step)
            if step.plan.batches:
                break
            if self.in_flight:
                raise NeedResults
            if not self.running:
                return None
            # Everything admitted is stuck half-way through its prefill. Give up one sequence and try again.
            self._preempt(self.running[-1])
        step.plan.host_release, self._host_release = self._host_release, []
        step.plan.scrub, self._scrub = self._scrub, []
        self._steps += 1
        self.stats.steps += 1
        self.stats.scheduled_tokens += step.scheduled_tokens
        self.stats.padded_tokens += step.padded_tokens
        return step

    def _preempt(self, sequence: Sequence) -> None:
        if sequence.in_flight:
            raise NeedResults
        self._stop_running(sequence)
        sequence.preemptions += 1
        self.stats.preemptions += 1
        self._enqueue(sequence)

    def _victim(self) -> Sequence:
        return max(self.running, key=self._key)

    # --- decode --------------------------------------------------------------------------------------------------

    def _schedule_decode(self, step: ScheduledStep) -> None:
        ready: list[Sequence] = []
        for sequence in sorted(self.running, key=self._key):
            if not sequence.running or not sequence.can_decode:
                continue
            while sequence.running and sequence.num_blocks < sequence.blocks_for(sequence.computed + 1
                                                                                 + sequence.uses_draft):
                if self.pool.num_free:
                    sequence.add_block(self.pool.allocate())
                    continue
                if any(s.in_flight for s in self.running):
                    self._undo(ready)
                    raise NeedResults
                victim = self._victim()
                if victim in ready:
                    ready.remove(victim)
                self._preempt(victim)
            if sequence.running:
                ready.append(sequence)

        batch: list[Sequence] = []
        blocks = 0
        for sequence in ready:
            used = sequence.blocks_for(sequence.computed + 1)
            if self.drafts:  # without a draft the second row is padding, which has one block
                used += sequence.blocks_for(sequence.computed + 2) if sequence.uses_draft else 1
            if batch and not self.buckets.fits_decode(self.buckets.lanes * (len(batch) + 1), blocks + used):
                self._emit_decode(step, batch, blocks)
                batch, blocks = [], 0
            batch.append(sequence)
            blocks += used
        if batch:
            self._emit_decode(step, batch, blocks)

    @staticmethod
    def _undo(ready: list[Sequence]) -> None:
        """Nothing to roll back: a block added ahead of time stays with its sequence and is used by the next step."""
        ready.clear()

    def _emit_decode(self, step: ScheduledStep, batch: list[Sequence], blocks: int) -> None:
        longest = max(sequence.blocks_for(sequence.computed + 1 + sequence.uses_draft) for sequence in batch)
        bucket = self.buckets.find_decode(self.buckets.lanes * len(batch), blocks, longest)
        # The sequence and the index of the token in every row that is not padding.
        lanes = {lane: (sequence, sequence.computed) for lane, sequence in enumerate(batch)}
        if self.drafts:
            half = bucket.batch // 2
            for lane, sequence in enumerate(batch):
                sequence.checked = sequence.draft if sequence.uses_draft else -1
                if sequence.uses_draft:
                    lanes[half + lane] = (sequence, sequence.computed + 1)
                    self.stats.drafted_tokens += 1
        arrays = self._decode_arrays(bucket, lanes)
        for sequence in batch:
            sequence.computed += 1
        self._emit(step, StepBatch("decode", bucket.key, arrays), batch, bucket.batch)
        step.scheduled_tokens += len(lanes)
        step.padded_tokens += bucket.batch

    def _decode_arrays(self, bucket: DecodeBucket, lanes: dict[int, tuple[Sequence, int]]) -> np.ndarray:
        size, blocks, width = bucket.batch, bucket.blocks, self.buckets.window_blocks
        bs = self.block_size
        host_ids = np.zeros(size, dtype=np.int32)
        use_host = np.ones(size, dtype=np.int32)
        rows = np.full(size, self.max_num_seqs, dtype=np.int32)
        indices = np.zeros(size, dtype=np.int32)
        positions = np.zeros(size, dtype=np.int32)
        current = np.full(size, SCRATCH_BLOCK, dtype=np.int32)
        reads = np.full(blocks, SCRATCH_BLOCK, dtype=np.int32)
        groups = np.full(blocks, size, dtype=np.int32)
        usage = np.ones(blocks, dtype=np.int32)
        w_reads = np.full((size, width), SCRATCH_BLOCK, dtype=np.int32)
        w_first = np.zeros((size, width), dtype=np.int32)
        w_last = np.zeros((size, width), dtype=np.int32)
        group_slots = np.zeros(size if self.group else 0, dtype=np.int32)
        reach = self.ngrams[0].spec.order - 1 if self.ngrams else 0
        recent = np.full((size, reach), self.ngrams[0].spec.boundary if reach else 0, dtype=np.int64)
        half = size // 2 if self.drafts else size
        rows[half:] += self.max_num_seqs + 1  # the second set of states
        sources = np.full(half if self.drafts else 0, self.max_num_seqs, dtype=np.int32)
        offset = 0
        for lane in range(size):
            if lane not in lanes:
                # A padding row reads one scratch token, which keeps its softmax well defined.
                groups[offset] = lane
                offset += 1
                if width:
                    w_last[lane, 0] = 1
                continue
            sequence, index = lanes[lane]
            last = index // bs
            if index < sequence.num_tokens:
                host_ids[lane] = sequence.tokens[index]
            elif lane >= half:
                host_ids[lane] = sequence.draft
            else:
                use_host[lane] = 0
            rows[lane], indices[lane], current[lane] = sequence.row, index, sequence.blocks[last]
            if lane >= half:
                rows[lane] += self.max_num_seqs + 1
            elif self.drafts:
                sources[lane] = sequence.row + sequence.state_half * (self.max_num_seqs + 1)
            positions[lane] = sequence.position(index)
            if self.group:
                group_slots[lane] = (sequence.blocks[last] * bs + index % bs) // self.group
            known = min(reach, index)
            recent[lane, :known] = sequence.tokens[index - known:index][::-1]
            stop = offset + last + 1
            reads[offset:stop] = sequence.blocks[:last + 1]
            groups[offset:stop] = lane
            usage[offset:stop] = bs
            usage[stop - 1] = index % bs + 1
            offset = stop
            if width:
                lowest = max(0, index - self.buckets.window + 1)
                first = lowest // bs
                count = last - first + 1
                starts = np.arange(first, last + 1, dtype=np.int32) * bs
                w_reads[lane, :count] = sequence.blocks[first:last + 1]
                w_first[lane, :count] = np.maximum(lowest - starts, 0)
                w_last[lane, :count] = np.minimum(index + 1 - starts, bs)
        # In the order [row, n-gram layer, number of tokens, piece].
        before = np.stack([hashing.before(recent) for hashing in self.ngrams], axis=1) if reach else recent
        return np.concatenate((host_ids, use_host, rows, indices, positions, current, reads, groups, usage,
                               w_reads.ravel(), w_first.ravel(), w_last.ravel(), group_slots,
                               before.astype(np.int32).ravel(), sources))

    # --- prefill -------------------------------------------------------------------------------------------------

    def _schedule_prefill(self, step: ScheduledStep) -> None:
        budget = self.buckets.max_prefill_tokens
        group = _Group()
        for sequence in [s for s in self.running if s.prefilling]:
            budget = self._prefill(step, sequence, budget, group)
        while self._free_rows and budget - self._cost(group) >= self.block_size:
            candidate = next((s for s in self.waiting if not s.blocked), None)
            if candidate is None or not self._admit(candidate):
                break
            budget = self._prefill(step, self.running[-1], budget, group)
        self._flush(step, group)

    def _cost(self, group: _Group) -> int:
        if not group.rows:
            return 0
        bucket = self.buckets.find_prefill(len(group.rows), group.longest, 0)
        return bucket.batch * bucket.tokens

    def _admit(self, sequence: Sequence) -> bool:
        """Moves a waiting sequence to the running set if its whole prompt fits next to what is already planned."""
        cached = self._cached_prefix(sequence)
        revived = sum(self.pool.is_idle(block) for block in cached)
        needed = sequence.blocks_for(sequence.num_tokens + 1) - len(cached)
        promised = sum(s.blocks_for(s.prefill_target) - s.num_blocks for s in self.running if s.prefilling)
        # Every running sequence may need another block soon; keep one in hand for each.
        reserve = len(self.running)
        if needed + revived + promised + reserve > self.pool.num_free:
            return False
        self.waiting.remove(sequence)
        for block in cached:
            self.pool.acquire(block)
            sequence.add_block(block)
        sequence.registered = len(cached)
        sequence.computed = len(cached) * self.block_size
        sequence.prefill_target = sequence.num_tokens
        sequence.row = self._free_rows.pop()
        self.running.append(sequence)
        if self.snapshots is not None and cached:
            self._restores.append((self.snapshots.find(sequence.hashes(len(cached))[-1]), sequence.row))
        if sequence.first_scheduled is None:
            sequence.first_scheduled = time.time()
            sequence.cached_tokens = sequence.computed
            self.stats.prompt_tokens += sequence.prompt_len
            self.stats.cached_prompt_tokens += sequence.computed
        return True

    def _cached_prefix(self, sequence: Sequence) -> list[int]:
        """Reusable blocks. At least one token is always left to compute, because sampling needs its logits."""
        if not self.pool.enable_prefix_caching:
            return []
        hashes = sequence.hashes((sequence.num_tokens - 1) // self.block_size)
        cached = self.pool.lookup(hashes)
        if self.snapshots is not None:
            while cached and hashes[len(cached) - 1] not in self.snapshots:
                cached.pop()
        return cached

    def _prefill(self, step: ScheduledStep, sequence: Sequence, budget: int, group: _Group) -> int:
        """Schedules as much of the sequence's prefill as the budget allows; returns the budget left."""
        while sequence.prefilling:
            chunk = self._chunk(sequence, budget - self._cost(group))
            if chunk == 0 or not self._reserve(sequence, sequence.computed + chunk):
                break
            if sequence.computed == 0 and chunk == sequence.prefill_target:
                if group.rows and not self._joins(group, chunk, budget):
                    budget -= self._cost(group)
                    self._flush(step, group)
                    if chunk > budget:
                        continue
                group.rows.append((sequence, chunk))
                # Counts as scheduled from here on; the forward pass itself is emitted with the group.
                sequence.computed = chunk
                break
            budget -= self._cost(group)
            self._flush(step, group)
            budget -= self._emit_prefill(step, [(sequence, chunk)])
            if sequence.prefill_target - sequence.computed >= self.block_size:
                break  # the budget is as good as used up; more tiny chunks would cost more than they bring
        return budget

    def _joins(self, group: _Group, chunk: int, budget: int) -> bool:
        rows, longest = len(group.rows) + 1, max(group.longest, chunk)
        if not self.buckets.fits_prefill(rows, longest):
            return False
        bucket = self.buckets.find_prefill(rows, longest, 0)
        # Padding a short prompt to the length of a much longer one costs more than a second pass.
        alone = self.buckets.find_prefill(1, chunk, 0).tokens + self._cost(group)
        return bucket.batch * bucket.tokens <= min(budget, max(alone * 3 // 2, 4 * self.block_size * bucket.batch))

    def _chunk(self, sequence: Sequence, budget: int) -> int:
        """Size of the next chunk. Every chunk but the last ends on a block boundary.

        Padding may have taken a little more than the budget, so ``budget`` can be negative here.
        """
        remaining = sequence.prefill_target - sequence.computed
        limit = min(budget, self.buckets.longest_chunk(sequence.computed // self.block_size))
        chunk = remaining if remaining <= limit else self.buckets.largest_chunk(limit, sequence.computed > 0)
        if self.snapshots is not None and chunk == remaining:
            # Stop once at the last block boundary, so the state can be saved where it can be found again.
            whole = sequence.prefill_target // self.block_size * self.block_size - sequence.computed
            if 0 < whole < remaining:
                chunk = whole
        return chunk

    def _reserve(self, sequence: Sequence, tokens: int) -> bool:
        needed = sequence.blocks_for(tokens) - sequence.num_blocks
        if needed > self.pool.num_free:
            return False
        for _ in range(needed):
            sequence.add_block(self.pool.allocate())
        return True

    def _flush(self, step: ScheduledStep, group: _Group) -> None:
        if group.rows:
            rows, group.rows = group.rows, []
            for sequence, _ in rows:
                sequence.computed = 0
            self._emit_prefill(step, rows)

    def _emit_prefill(self, step: ScheduledStep, rows: list[tuple[Sequence, int]]) -> int:
        if self.images is not None:
            self._encode_images(step, rows)
        longest = max(chunk for _, chunk in rows)
        context = rows[0][0].computed // self.block_size
        bucket = self.buckets.find_prefill(len(rows), longest, context)
        batch = StepBatch("prefill", bucket.key, self._prefill_arrays(bucket, rows))
        if self.drafts:
            batch.following = self._following(bucket, rows)
        members: list[Sequence | None] = []
        for sequence, chunk in rows:
            sequence.computed += chunk
            self._register(sequence)
            if self.snapshots is not None:
                self._save(batch, sequence)
            members.append(None if sequence.prefilling else sequence)
        self._emit(step, batch, members, bucket.batch)
        step.scheduled_tokens += sum(chunk for _, chunk in rows)
        step.padded_tokens += bucket.batch * bucket.tokens
        return bucket.batch * bucket.tokens

    def _encode_images(self, step: ScheduledStep, rows: list[tuple[Sequence, int]]) -> None:
        """Lets the encoder run for all pictures the next prefill pass needs and whose results are not on the card."""
        needed = {key: image for sequence, chunk in rows
                  for key, image in sequence.images_in(sequence.computed, sequence.computed + chunk)}
        for key, image in needed.items():
            if self.images.find(key) is not None:
                self.images.reused += 1
                continue
            bucket = self.buckets.find_image(image.patches)
            targets = np.full(bucket.patches * image.tokens // image.patches, SCRATCH_ROW, dtype=np.int32)
            targets[:image.tokens] = self.images.place(key, image.tokens, set(needed))
            self.images.encoded += 1
            self._emit(step, StepBatch("image", bucket.key, targets, image=image), [], 0)

    def _prefill_arrays(self, bucket: PrefillBucket, rows: list[tuple[Sequence, int]]) -> np.ndarray:
        size, tokens, context, w_context = bucket.key
        bs = self.block_size
        ids = np.zeros((size, tokens), dtype=np.int32)
        past = np.zeros(size, dtype=np.int32)
        lengths = np.ones(size, dtype=np.int32)
        state_rows = np.full(size, self.max_num_seqs, dtype=np.int32)
        writes = np.full((size, tokens // bs), SCRATCH_BLOCK, dtype=np.int32)
        reads = np.full((size, context), SCRATCH_BLOCK, dtype=np.int32)
        w_reads = np.full((size, w_context), SCRATCH_BLOCK, dtype=np.int32)
        pictures = 1 if self.images is not None else 0
        image_rows = np.zeros((pictures, size, tokens), dtype=np.int32)
        positions = np.zeros((3 * pictures, size, tokens), dtype=np.int32)
        per_layer = self.ngrams[0].spec.heads if self.ngrams else 0
        ngram_rows = np.zeros((size, tokens, len(self.ngrams), per_layer), dtype=np.int32)
        for lane, (sequence, chunk) in enumerate(rows):
            start = sequence.computed
            done = start // bs
            ids[lane, :chunk] = sequence.tokens[start:start + chunk]
            past[lane], lengths[lane], state_rows[lane] = start, chunk, sequence.row
            targets = sequence.blocks[done:sequence.blocks_for(start + chunk)]
            writes[lane, :len(targets)] = targets
            if context:
                reads[lane, :done] = sequence.blocks[:done]
            if w_context:
                recent = sequence.blocks[max(0, done - w_context):done]
                w_reads[lane, w_context - len(recent):] = recent
            for layer, hashing in enumerate(self.ngrams):
                ngram_rows[lane, :chunk, layer] = hashing.rows(sequence.tokens, start, start + chunk)
            if pictures:
                positions[:, lane, :chunk] = sequence.positions(start, start + chunk)
                for key, image in sequence.images_in(start, start + chunk):
                    first, last = max(start, image.start), min(start + chunk, image.stop)
                    known = self.images.find(key)[first - image.start:last - image.start]
                    image_rows[0, lane, first - start:last - start] = known
        return np.concatenate((ids.ravel(), past, lengths, state_rows, writes.ravel(), reads.ravel(),
                               w_reads.ravel(), ngram_rows.ravel(), image_rows.ravel(), positions.ravel()))

    @staticmethod
    def _following(bucket: PrefillBucket, rows: list[tuple[Sequence, int]]) -> np.ndarray:
        """The token after each one of the prompt, as the drafting layer needs it.

        What this layer keeps for the last token of a block depends on the token behind it, which may be another one when
        the block is found in the prefix cache. That can only spoil a guess.
        """
        ids = np.zeros((bucket.batch, bucket.tokens), dtype=np.int32)
        places = np.full(bucket.batch, -1, dtype=np.int32)
        for lane, (sequence, chunk) in enumerate(rows):
            known = sequence.tokens[sequence.computed + 1:sequence.computed + chunk + 1]
            ids[lane, :len(known)] = known
            if len(known) < chunk:  # the last one is about to be sampled
                places[lane] = len(known)
        return np.concatenate((ids.ravel(), places))

    # --- prefix cache --------------------------------------------------------------------------------------------

    def _retire_faulty(self, sequence: Sequence) -> None:
        """Retires a sequence with NaN somewhere in its KV entries or states.

        Nobody may start from them, or the same prompt would fail until its blocks happen to be evicted. And the blocks
        have to be cleared: the next owner fills them bit by bit, and what is still left of the old contents is masked,
        but NaN gets through a mask.
        """
        blocks = sequence.blocks.tolist()
        self.pool.forget(blocks)
        if self.snapshots is not None:
            self.snapshots.forget(sequence.hashes(sequence.num_tokens // self.block_size))
        if self.images is not None:
            self.images.forget([key for key, _ in sequence.images])
        self._retire(sequence)
        self._scrub += [block for block in blocks if self.pool.is_idle(block)]

    def _register(self, sequence: Sequence) -> None:
        """Publishes the blocks that are completely filled with tokens the host knows."""
        if not self.pool.enable_prefix_caching:
            return
        full = min(sequence.computed, sequence.num_tokens) // self.block_size
        if full > sequence.registered:
            hashes = sequence.hashes(full)
            for index in range(sequence.registered, full):
                self.pool.register(int(sequence.blocks[index]), hashes[index])
            sequence.registered = full

    def _save(self, batch: StepBatch, sequence: Sequence) -> None:
        if sequence.computed % self.block_size or not self.pool.enable_prefix_caching:
            return
        slot = self.snapshots.store(sequence.hashes(sequence.computed // self.block_size)[-1])
        if slot is not None:
            batch.save.append((slot, sequence.row))

    # --- sampling ------------------------------------------------------------------------------------------------

    def _emit(self, step: ScheduledStep, batch: StepBatch, members: list[Sequence | None], size: int) -> None:
        """Adds a batch to the plan, with sampling inputs for the rows that produce a token."""
        if any(members):
            floats = np.zeros((size, 4), dtype=np.float32)
            floats[:, 1] = 1.0
            top_k = np.zeros(size, dtype=np.int32)
            board_rows = np.full(size, self.max_num_seqs, dtype=np.int32)
            modes = set()
            for lane, sequence in enumerate(members):
                if sequence is None:
                    continue
                board_rows[lane] = sequence.row
                if sequence.params.needs_host:
                    self._introduce(step, sequence)
                    batch.host_rows.append((lane, sequence.request_id))
                else:
                    modes.add(sequence.mode)
                    floats[lane, :3] = sequence.sampling
                    floats[lane, 3] = uniform(sequence.request.seed, sequence.num_outputs + sequence.in_flight)
                    top_k[lane] = sequence.top_k
                    if batch.kind == "decode" and self.drafts and sequence.checked >= 0:
                        second = size // 2 + lane
                        floats[second] = floats[lane]
                        floats[second, 3] = uniform(sequence.request.seed, sequence.num_outputs + 1)
                        top_k[second] = sequence.top_k
                sequence.in_flight += 1
            batch.mode = merge_modes(modes)
            batch.floats, batch.top_k, batch.board_rows = floats, top_k, board_rows
        batch.restore, self._restores = self._restores, []
        step.plan.batches.append(batch)
        step.members.append(list(members))

    def _introduce(self, step: ScheduledStep, sequence: Sequence) -> None:
        if sequence.request_id in self._host_known:
            return
        self._host_known.add(sequence.request_id)
        step.plan.host_requests.append(
            HostRequest(sequence.request_id, sequence.params, sequence.request.seed,
                        sequence.tokens[:sequence.prompt_len].copy(), sequence.tokens[sequence.prompt_len:].copy(),
                        sequence.request.eos_token_ids))

    # --- results -------------------------------------------------------------------------------------------------

    def complete(self, step: ScheduledStep, result: BatchResult) -> list[TokenEvent]:
        """Applies the sampled tokens of one batch."""
        events = []
        for lane, sequence in enumerate(step.members[result.index]):
            if sequence is None:
                continue
            sequence.in_flight -= 1
            if sequence.finished:  # aborted, or stopped by an earlier token while this step was already running
                continue
            token = int(result.tokens[lane])
            error = result.errors.get(lane)
            if error is None and token < 0:
                error = NOT_FINITE
            if error is not None:
                sequence.finish_reason = FinishReason.ERROR
                if error == NOT_FINITE:
                    self._retire_faulty(sequence)
                else:
                    self._retire(sequence)
                events.append(TokenEvent(sequence.request_id, None, FinishReason.ERROR, error=error,
                                         refused=lane in result.refused))
                continue
            events.append(self._accept(sequence, token, result, lane))
            if not self.drafts or sequence.finished:
                continue
            sequence.draft, sequence.state_half = int(result.drafts[lane]), 0
            if step.plan.batches[result.index].kind == "decode" and sequence.checked == token:
                # The draft was right, so what was sampled after it counts as well.
                second = len(result.tokens) // 2 + lane
                token = int(result.tokens[second])
                if token >= 0:  # otherwise the next step reports the fault
                    sequence.computed += 1
                    sequence.draft, sequence.state_half = int(result.drafts[second]), 1
                    self.stats.accepted_tokens += 1
                    events.append(self._accept(sequence, token, result, second))
        return events

    def _accept(self, sequence: Sequence, token: int, result: BatchResult, lane: int) -> TokenEvent:
        """Adds a token to the output."""
        sequence.append(token)
        self.stats.generated_tokens += 1
        if not sequence.check_finished() and lane in result.guide_done:
            sequence.finish_reason = FinishReason.STOP
        self._register(sequence)
        if sequence.finished:
            self._retire(sequence)
        return TokenEvent(sequence.request_id, token, sequence.finish_reason, result.logprobs.get(lane),
                          prompt_tokens=sequence.prompt_len, cached_tokens=sequence.cached_tokens,
                          first_scheduled=sequence.first_scheduled)
