"""The engine: admits requests, keeps the cards busy, reports tokens."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass

from sagrada import guides
from sagrada.config import EngineConfig
from sagrada.core.block_pool import BlockPool, ImagePool, SnapshotPool
from sagrada.core.executor import create_executor
from sagrada.core.scheduler import NeedResults, ScheduledStep, Scheduler, TokenEvent
from sagrada.core.sequence import EngineRequest, FinishReason, Sequence
from sagrada.images import FIRST_ROW
from sagrada.log import get_logger
from sagrada.model.spec import spec_for
from sagrada.ngrams import NgramHash

logger = get_logger(__name__)


@dataclass
class EngineStats:
    running: int
    waiting: int
    kv_usage: float
    preemptions: int
    prompt_tokens: int
    cached_prompt_tokens: int
    generated_tokens: int
    scheduled_tokens: int
    padded_tokens: int
    steps: int
    late_compiles: int
    drafted_tokens: int = 0
    accepted_tokens: int = 0


class Engine:

    # Two steps in the pipeline hide the host's work behind the card's: while one runs, the next one is prepared.
    PIPELINE_DEPTH = 2

    def __init__(self, config: EngineConfig):
        config.validate()
        self.config = config
        self.spec = spec_for(config)
        self.spec.check_tensor_parallel(config.tensor_parallel_size)  # before any worker is started
        self.max_model_len = config.resolve_max_model_len(self.spec.max_position)
        started = time.monotonic()
        self.executor = create_executor(config)
        self.device = self.executor.start()

        from sagrada.runner.model_runner import make_buckets
        buckets = make_buckets(config, self.spec, self.max_model_len, self.device.num_blocks)
        self.pool = BlockPool(self.device.num_blocks, config.enable_prefix_caching)
        self.snapshots = None
        if self.spec.has_recurrent_state and config.enable_prefix_caching and config.state_snapshots:
            self.snapshots = SnapshotPool(config.state_snapshots)
        elif self.spec.has_recurrent_state:
            self.pool.enable_prefix_caching = False
        self.images = None
        if self.spec.vision is not None and not config.language_model_only:
            self.images = ImagePool(FIRST_ROW + config.image_rows())
        ngrams, index = self.spec.ngrams, self.spec.group_index
        hashes = [NgramHash.create(ngrams, self.spec.vocab_size, table) for table in range(len(ngrams.layers))
                  ] if ngrams else []
        self.scheduler = Scheduler(buckets=buckets, pool=self.pool, max_num_seqs=config.max_num_seqs,
                                   max_waiting=config.max_waiting, snapshots=self.snapshots, images=self.images,
                                   max_image_tokens=config.max_image_tokens, group=index.group if index else 0,
                                   ngrams=hashes)
        # With drafted tokens the length of a sequence, and so the next step, depends on the result of the last one.
        self.depth = self.PIPELINE_DEPTH if config.async_scheduling and not config.speculative_tokens else 1
        # Issued steps with the number of batches still to be reported.
        self._pipeline: deque[list] = deque()
        # Sequences waiting for their output constraint to be compiled, each with the time at which that began.
        self._preparing: dict[str, list[tuple[Sequence, float]]] = {}
        logger.info("engine ready in %.0f s: context %d tokens, %d KV blocks, up to %d sequences",
                    time.monotonic() - started, self.max_model_len, self.device.num_blocks, config.max_num_seqs)

    # --- requests ------------------------------------------------------------------------------------------------

    def add_request(self, request: EngineRequest) -> None:
        """Raises RequestError if the request cannot be served."""
        sequence = self.scheduler.add(request)
        guide = request.params.guide
        if guide is not None:
            sequence.blocked = True
            self._preparing.setdefault(guide[0], []).append((sequence, time.monotonic()))
            self.executor.prepare_guide(guide)

    def abort_request(self, request_id: str, reason: FinishReason = FinishReason.ABORT) -> bool:
        return self.scheduler.abort(request_id, reason)

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work or bool(self._pipeline)

    # --- stepping ------------------------------------------------------------------------------------------------

    def step(self) -> list[TokenEvent]:
        """Issues work until the pipeline is full, then waits for the oldest outstanding batch."""
        given_up = self._release_prepared() if self._preparing else []
        if given_up:
            return given_up
        while len(self._pipeline) < self.depth:
            if self._pipeline and not self.scheduler.allows_overlap:
                break
            try:
                step = self.scheduler.schedule()
            except NeedResults:
                break
            if step is None:
                break
            self.executor.submit(step.plan)
            self._pipeline.append([step, len(step.plan.batches)])
        if not self._pipeline:
            return []
        entry = self._pipeline[0]
        step: ScheduledStep = entry[0]
        result = self.executor.next_result()
        if result.step != step.plan.step:
            raise RuntimeError(f"results out of order: expected step {step.plan.step}, got {result.step}")
        entry[1] -= 1
        if entry[1] == 0:
            self._pipeline.popleft()
        return self.scheduler.complete(step, result)

    def _release_prepared(self) -> list[TokenEvent]:
        """Lets the sequences go whose output constraint is ready, and gives up on those that have waited too long."""
        idle = not self._pipeline and all(s.blocked for s in self.scheduler.sequences.values())
        for key in self.executor.prepared_guides(timeout=0.05 if idle else 0.0):
            for sequence, _ in self._preparing.pop(key, ()):
                sequence.blocked = False
        events, oldest = [], time.monotonic() - guides.COMPILE_LIMIT_S
        for key, entries in list(self._preparing.items()):
            for sequence, since in entries:
                if since < oldest and self.scheduler.abort(sequence.request_id, FinishReason.ERROR):
                    events.append(TokenEvent(sequence.request_id, None, FinishReason.ERROR, refused=True, error=(
                        f"the output constraint was not ready after {guides.COMPILE_LIMIT_S:.0f} s; it is too complex, "
                        "for example because of a very long list of allowed values")))
            kept = [entry for entry in entries if not entry[0].finished]
            if kept:
                self._preparing[key] = kept
            else:
                del self._preparing[key]
        return events

    def reset_prefix_cache(self) -> None:
        self.pool.reset_prefix_cache()
        if self.snapshots is not None:
            self.snapshots.clear()

    def stats(self) -> EngineStats:
        scheduler = self.scheduler
        return EngineStats(running=len(scheduler.running), waiting=len(scheduler.waiting), kv_usage=self.pool.usage,
                           late_compiles=self.executor.late_compiles(), **asdict(scheduler.stats))

    def close(self) -> None:
        self.executor.close()
