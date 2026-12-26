"""Owns the model on one card and executes step plans."""
from __future__ import annotations

import gc
import time

import numpy as np
import torch

from sagrada.backend.distributed import TensorParallel
from sagrada.backend.runtime import HpuRuntime, ProgramCache, Runtime, create_runtime
from sagrada.config import ConfigError, EngineConfig
from sagrada.core.block_pool import SCRATCH_BLOCK
from sagrada.core.buckets import Buckets, DecodeBucket, ImageBucket, PrefillBucket
from sagrada.core.modes import FULL, GREEDY, PLAIN, TOP_K
from sagrada.core.plan import NOT_FINITE, BatchResult, StepBatch, StepPlan
from sagrada.images import FIRST_ROW, SCRATCH_ROW, ImageInput, image_processor
from sagrada.log import get_logger
from sagrada.model import decoder as graphs
from sagrada.model import vision
from sagrada.model.checkpoint import Checkpoint
from sagrada.model.layers import DeltaNet, IndexedAttention
from sagrada.model.spec import ModelSpec, spec_for
from sagrada.model.weights import weight_bytes
from sagrada.runner.host_sampler import ContradictionError, HostSampler
from sagrada.runner.sampling import record_tokens, sample_tokens

logger = get_logger(__name__)


def resolve_dtype(requested: str, spec: ModelSpec, device_type: str) -> torch.dtype:
    if requested != "auto":
        return graphs.TORCH_DTYPES[requested]
    if device_type == "cpu":
        return torch.float32
    return torch.bfloat16


def make_buckets(config: EngineConfig, spec: ModelSpec, max_model_len: int, num_blocks: int) -> Buckets:
    """Every process builds the same buckets from the same inputs."""
    patches = 0
    if spec.vision is not None and not config.language_model_only:
        patches = min(config.max_image_tokens, max_model_len) * spec.vision.patches_per_token
    return Buckets(block_size=config.block_size, max_model_len=max_model_len, max_num_seqs=config.max_num_seqs,
                   max_prefill_chunk=config.max_prefill_chunk, max_prefill_seqs=config.max_prefill_seqs,
                   num_blocks=num_blocks, padding=config.bucket_padding,
                   context_padding=config.context_bucket_padding, window=spec.window, max_image_patches=patches,
                   lanes=1 + config.speculative_tokens,
                   plain_blocks=spec.group_index.budget // config.block_size if spec.group_index else 0)


def copy_rows(target: torch.Tensor, target_rows: torch.Tensor, source: torch.Tensor, source_rows: torch.Tensor):
    """Graph function for saving and restoring recurrent states."""
    target.index_copy_(0, target_rows.to(torch.int64), source.index_select(0, source_rows))


def clear_slots(cache: torch.Tensor, slots: torch.Tensor):
    """Graph function for scrubbing KV blocks."""
    cache.index_copy_(0, slots.to(torch.int64), cache.new_zeros((slots.shape[0], *cache.shape[1:])))


def traced_graphs() -> int:
    """Graphs torch.compile has captured in this process so far."""
    return int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))


class PendingBatch:
    """Result of one batch; the tokens may still be on their way from the card."""

    def __init__(self, result: BatchResult, copy=None, fence=None, drafts=None):
        self._result = result
        self._copy = copy
        self._drafts = drafts
        self._fence = fence

    def wait(self) -> BatchResult:
        if self._fence is not None:  # nothing was sampled, but the caller still has to stay in step with the card
            self._fence()
        if self._copy is not None:
            tokens = self._copy.numpy().copy()
            self._copy = None
            if self._result.tokens is not None:  # rows sampled on the host replace the device's choice
                replaced = self._result.tokens >= 0
                tokens[replaced] = self._result.tokens[replaced]
            self._result.tokens = tokens
        if self._drafts is not None:
            self._result.drafts = self._drafts.numpy().copy()
            self._drafts = None
        return self._result


class ModelRunner:

    SCRUB_BLOCKS = 32  # cleared at a time, so that one graph is enough

    def __init__(self, config: EngineConfig, rank: int = 0, port: int | None = None):
        self.config = config
        self.rank = rank
        self.spec = spec_for(config)
        spec = self.spec
        # What some models need besides the usual: see the arguments of the same name in sagrada.model.decoder.
        self._streams = spec.streams.count if spec.streams else 1
        self._group = spec.group_index.group if spec.group_index else 0
        self._ngram_tables = spec.ngrams.tables if spec.ngrams else 0
        self._ngram_shape = (len(spec.ngrams.layers), spec.ngrams.order - 1) if spec.ngrams else (0, 0)
        self.max_model_len = config.resolve_max_model_len(self.spec.max_position)
        self.spec.check_tensor_parallel(config.tensor_parallel_size)
        self.runtime: Runtime = create_runtime(config)
        if self.runtime.device_type == "cpu" and config.tensor_parallel_size > 1:
            torch.set_num_threads(max(1, torch.get_num_threads() // config.tensor_parallel_size))
        self.tp = TensorParallel(rank, config.tensor_parallel_size)
        self.tp.connect(self.runtime.collective_backend, port or 0)
        self.tp.verify(self.runtime.device)
        self._select_kernels()
        self.dtype = resolve_dtype(config.dtype, self.spec, self.runtime.device_type)
        self.programs = ProgramCache(self.runtime)
        self._compiled_at_start: int | None = None
        self._recompiled = self._retraced = self._traced_at_start = 0
        self._count_again = self._warn_again = 0.0
        self.buckets: Buckets | None = None
        with torch.inference_mode():
            checkpoint = Checkpoint(config.model)
            self._check_weights_fit(checkpoint)
            self.model = graphs.DecoderModel(self.spec, checkpoint, self.runtime.kernels, self.tp,
                                             self.runtime.device, self.dtype, config.block_size, self.max_model_len,
                                             config.quantization, image_processor(config, self.spec))
            checkpoint.close()
        gc.collect()
        self.runtime.synchronize()
        self.host_sampler = HostSampler(config.tokenizer or config.model, config.trust_remote_code,
                                        self.spec.vocab_size)
        if rank == 0:
            logger.info("runtime: %s", self.runtime.describe())

    def _select_kernels(self) -> None:
        """Trusts the card with an operation only after seeing it get the right result."""
        self.sample_on_card = True
        if not isinstance(self.runtime, HpuRuntime):
            return
        from sagrada.backend.selfcheck import (device_sampling_works, features_of, require_working_graphs,
                                               select_kernels)
        require_working_graphs(self.runtime, features_of(self.spec, self.config.quantization), quiet=self.rank > 0)
        if self.config.kernels != "reference":
            self.runtime.kernels = select_kernels(self.runtime, self.config, self.spec, quiet=self.rank > 0)
        # The first card samples for all, but every card has to take part in the same way.
        if self.rank == 0:
            self.sample_on_card = device_sampling_works(self.runtime, self.spec.vocab_size)

    # --- memory --------------------------------------------------------------------------------------------------

    def _check_weights_fit(self, checkpoint: Checkpoint) -> None:
        """Without this, a model that is too large would only be noticed after minutes of loading."""
        cards = self.config.tensor_parallel_size
        needed = weight_bytes(checkpoint, self.spec, cards, self.dtype, self.config.quantization,
                              images=not self.config.language_model_only)
        free, _ = self.runtime.memory()
        if self.rank == 0:
            logger.info("the weights take about %.1f GiB on each card", needed / 2**30)
        if needed > free and self.runtime.device_type != "cpu":
            smaller = "mxfp4" if self.spec.stored_as == "mxfp4" else "fp8"
            ways = ["more cards (--tensor-parallel-size)"] * (cards < 8)
            ways += [f"--quantization {smaller}"] * (self.spec.precision(self.config.quantization) == "plain")
            raise ConfigError(f"the weights need about {needed / 2**30:.0f} GiB on each card, but only "
                              f"{free / 2**30:.0f} GiB are free. Use {' or '.join(ways) or 'a smaller model'}")

    @property
    def kv_block_bytes(self) -> int:
        element = torch.empty(0, dtype=self.dtype).element_size()
        return self.spec.kv_bytes_per_token(element, self.tp.size) * self.config.block_size

    @property
    def snapshots(self) -> int:
        """Number of recurrent state snapshots; zero for models without such a state."""
        usable = self.spec.has_recurrent_state and self.config.enable_prefix_caching
        return self.config.state_snapshots if usable else 0

    @property
    def _state_rows(self) -> int:
        """Rows in the tables of recurrent states. The last row of each half is scratch space for padding; there is a
        second half if tokens are drafted."""
        return (self.config.max_num_seqs + 1) * (1 + self.config.speculative_tokens)

    def _all_layers(self) -> list:
        return [*self.model.layers, *([self.model.drafts.layer] if self.model.drafts is not None else [])]

    def _state_bytes(self) -> int:
        """Memory for the recurrent states of all running sequences, padding and snapshots."""
        element = torch.empty(0, dtype=self.dtype).element_size()
        rows = self._state_rows
        total = 0
        for layer in self._all_layers():
            if isinstance(layer.mixer, DeltaNet):
                size = int(np.prod(layer.mixer.conv_shape)) * element + int(np.prod(layer.mixer.state_shape)) * 4
                total += size * (rows + self.snapshots)
            elif isinstance(layer.mixer, IndexedAttention):
                total += layer.mixer.index.tail_width * 4 * rows
            if layer.ngrams is not None:
                total += int(np.prod(layer.ngrams.conv_shape)) * element * (rows + self.snapshots)
        return total

    def _feature_shapes(self) -> list[tuple[int, int]]:
        """Tables for the results of the image encoder: one for the input of the decoder, and one for each layer behind
        which more is added."""
        if self.model.vision is None:
            return []
        encoder = self.spec.vision
        return [(FIRST_ROW + self.config.image_rows(), encoder.out_size)] * (1 + len(encoder.deep_blocks))

    def available_blocks(self) -> int:
        """KV blocks that fit into this card's free memory (including the scratch block)."""
        if self.config.num_kv_blocks is not None:
            return self.config.num_kv_blocks
        free, total = self.runtime.memory()
        usable = free * self.config.memory_utilization
        if self.config.exec_mode == "compile" and self.runtime.device_type != "cpu":
            usable *= 1.0 - self.config.graph_reserved_memory
        usable -= self._state_bytes()
        usable -= sum(rows * width for rows, width in self._feature_shapes()) * torch.empty(
            0, dtype=self.dtype).element_size()
        blocks = int(usable // self.kv_block_bytes)
        needed = -(-self.max_model_len // self.config.block_size) + 1
        if blocks < needed:
            raise ConfigError(f"only {max(blocks, 0)} KV blocks fit into the {free / 2**30:.1f} GiB left on the card, but "
                              f"one sequence of {self.max_model_len} tokens needs {needed}. Lower --max-model-len, "
                              "raise --gpu-memory-utilization or use more cards")
        # More blocks than all sequences can ever fill only help the prefix cache; four times that is plenty.
        ceiling = 4 * self.config.max_num_seqs * needed + 1
        return min(blocks, max(ceiling, needed))

    @torch.inference_mode()
    def allocate(self, num_blocks: int) -> None:
        needed = -(-self.max_model_len // self.config.block_size) + 1
        if num_blocks < needed:
            raise ConfigError(f"{num_blocks} KV blocks cannot hold one sequence of {self.max_model_len} tokens "
                              f"({needed} blocks)")
        device, bs = self.runtime.device, self.config.block_size
        self.buckets = make_buckets(self.config, self.spec, self.max_model_len, num_blocks)
        rows = self._state_rows
        # Per layer: (keys, values) for attention, followed by (index entries, incomplete groups) if it has an index,
        # (compressed vectors, index keys or None) for latent attention, (convolution inputs, state) for DeltaNet.
        self.caches: list[tuple[torch.Tensor | None, ...]] = []
        self.ngram_states: dict[int, torch.Tensor] = {}
        self._block_caches: list[tuple[torch.Tensor, int]] = []  # with the number of entries per KV block
        self._saved_states: list[tuple[torch.Tensor, torch.Tensor]] = []  # one row per sequence, one per snapshot

        def by_block(width: tuple[int, ...], per_block: int = bs) -> torch.Tensor:
            cache = torch.zeros((num_blocks * per_block, *width), dtype=self.dtype, device=device)
            self._block_caches.append((cache, per_block))
            return cache

        def by_row(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            live = torch.zeros((rows, *shape), dtype=dtype, device=device)
            if self.snapshots:
                self._saved_states.append((live, torch.zeros((self.snapshots, *shape), dtype=dtype, device=device)))
            return live

        for index, (layer, spec) in enumerate(zip(self._all_layers(), self.spec.layers + self.spec.draft_layers)):
            mixer = layer.mixer
            if isinstance(mixer, DeltaNet):
                self.caches.append((by_row(mixer.conv_shape, self.dtype), by_row(mixer.state_shape, torch.float32)))
            elif spec.mixer == "latent":
                self.caches.append(tuple(by_block((width,)) if width else None
                                         for width in self.spec.cache_widths(spec, self.tp.size)))
            else:
                caches = tuple(by_block((mixer.kv_heads, mixer.head_dim)) for _ in range(2))
                if isinstance(mixer, IndexedAttention):  # snapshots are taken where no group is incomplete
                    caches += (by_block((mixer.index.dim,), mixer.index.per_block),
                               torch.zeros((rows, mixer.index.tail_width), dtype=torch.float32, device=device))
                self.caches.append(caches)
            if layer.ngrams is not None:
                self.ngram_states[index] = by_row(layer.ngrams.conv_shape, self.dtype)
        self.features = [torch.zeros(shape, dtype=self.dtype, device=device) for shape in self._feature_shapes()]
        self.board = torch.zeros(rows, dtype=torch.int32, device=device)
        self.runtime.synchronize()
        if self.rank == 0:
            logger.info("KV cache: %d blocks of %d tokens, %.2f GiB per card", num_blocks, bs,
                        num_blocks * self.kv_block_bytes / 2**30)

    # --- forward passes ------------------------------------------------------------------------------------------

    def _forward_prefill(self, bucket: PrefillBucket, packed: torch.Tensor):
        """Returns the hidden states, the flat index of the last token of each row, and what the drafting layer needs."""
        model, get = self.model, self.programs.get
        pictures = (self.features[0], model.axis_share) if self.features else ()
        (h, cos, sin, slots, lengths, real, last, state_rows, resume, reads, mask, w_reads, w_mask, image_rows,
         group_slots, ngram_rows) = get(graphs.prefill_inputs, *bucket.key)(
             model.embedding, model.cos, model.sin, packed, *bucket.key, self.buckets.window or 0,
             self.config.block_size, self._streams, self._group, self._ngram_tables,
             self.buckets.own_keys(bucket.tokens, bucket.context), *pictures)
        chosen = mask  # layers with an index choose from everything, the others take over the last choice
        more, rows = self.features[1:], (bucket.batch, bucket.tokens)
        for index, (layer, spec, caches) in enumerate(zip(model.layers, self.spec.layers, self.caches)):
            whole = not layer.splits_prefill
            if layer.ngrams is not None:
                h = get(graphs.ngram_prefill, *rows)(layer.ngrams, h, ngram_rows, self.ngram_states[index], state_rows,
                                                     resume, lengths)
            if spec.mixer == "deltanet":
                h = get(graphs.deltanet_prefill, *rows, whole)(layer, whole, h, *caches, state_rows, resume, lengths)
            elif spec.mixer == "latent":
                h, chosen = get(graphs.latent_prefill, *bucket.key, whole)(
                    layer, whole, h, cos, sin, *caches, slots, reads, mask if spec.selects else chosen, lengths, real)
            elif spec.mixer == "indexed":
                h = get(graphs.indexed_prefill, *bucket.key, whole)(
                    layer, whole, h, cos, sin, *caches, slots, group_slots, reads, mask, state_rows, lengths, real)
            else:
                near = (reads, mask) if spec.window is None else (w_reads, w_mask)
                h = get(graphs.attention_prefill, *bucket.key, whole)(layer, whole, h, cos, sin, *caches, slots, *near,
                                                                      lengths, real)
            if not whole:
                h = get(graphs.feed_forward, bucket.batch * bucket.tokens)(layer, h)
            if index < len(more):
                h = get(graphs.add_features, bucket.batch, bucket.tokens)(h, more[index], image_rows)
        return h, last, (cos, sin, slots, group_slots, reads, mask, state_rows, lengths, real)

    def _forward_decode(self, bucket: DecodeBucket, packed: torch.Tensor):
        """Returns the hidden states, None, and what the drafting layer needs."""
        model, get, width = self.model, self.programs.get, self.buckets.window_blocks
        h, cos, sin, slots, real, rows, full, windowed, ids, group_slots, before, sources = get(
            graphs.decode_inputs, *bucket.key)(model.embedding, model.cos, model.sin, self.board, packed, *bucket.key,
                                               width, self.config.block_size, self._streams, self._group,
                                               *self._ngram_shape, model.drafts is not None)
        attention = get(graphs.attention_decode, *bucket.key)
        indexed = get(graphs.indexed_decode, *bucket.key) if self._group else None
        near = get(graphs.attention_decode, bucket.batch, "window") if width else None
        deltanet = get(graphs.deltanet_decode, bucket.batch) if self.spec.deltanet else None
        latent = get(graphs.latent_decode, *bucket.key) if self.spec.latent else None
        reads, bias, *owners = full
        chosen = bias  # see _forward_prefill
        for index, (layer, spec, caches) in enumerate(zip(model.layers, self.spec.layers, self.caches)):
            if layer.ngrams is not None:
                h = get(graphs.ngram_decode, bucket.batch)(layer.ngrams, h, ids, before, self.ngram_states[index], rows,
                                                           real, sources)
            if spec.mixer == "deltanet":
                h = deltanet(layer, h, *caches, rows, real, sources)
            elif spec.mixer == "latent":
                h, chosen = latent(layer, h, cos, sin, *caches, slots, real, reads,
                                   bias if spec.selects else chosen, *owners)
            elif spec.mixer == "indexed":
                h = indexed(layer, h, cos, sin, *caches, slots, group_slots, rows, real, *full, sources)
            elif spec.window is None:
                h = attention(layer, h, cos, sin, *caches, slots, real, *full)
            else:
                h = near(layer, h, cos, sin, *caches, slots, real, *windowed)
        return h, None, (cos, sin, slots, group_slots, rows, real, *full, sources)

    def _draft(self, kind: str, bucket, h: torch.Tensor, last: torch.Tensor | None, inputs: tuple,
               tokens: torch.Tensor | None, following: np.ndarray | None) -> torch.Tensor | None:
        """Runs the drafting layer. ``tokens`` were sampled from these hidden states, None if there was nothing to
        sample. Returns a guess for the token after each of them."""
        model, get, caches = self.model, self.programs.get, self.caches[-1]
        drafts, (cos, sin, *places) = model.drafts, inputs
        if kind == "decode":
            h = get(graphs.draft_decode_inputs, bucket.batch)(drafts, model.embedding, h, tokens)
            h = get(graphs.indexed_decode, *bucket.key)(drafts.layer, h, cos, sin, *caches, *places)
            return get(graphs.draft_tokens, kind, bucket.batch)(drafts, model.lm_head, h, None)
        given = tokens
        if given is None:
            given = torch.zeros(bucket.batch, dtype=torch.int32, device=self.runtime.device)
        h = get(graphs.draft_prefill_inputs, bucket.batch, bucket.tokens)(
            drafts, model.embedding, h, self.runtime.to_device(following), given, bucket.batch)
        h = get(graphs.indexed_prefill, *bucket.key, False)(drafts.layer, False, h, cos, sin, *caches, *places)
        if tokens is None:
            return None
        return get(graphs.draft_tokens, kind, bucket.batch, bucket.tokens)(drafts, model.lm_head, h, last)

    def _encode_image(self, bucket: ImageBucket, image: ImageInput | None, rows: torch.Tensor) -> None:
        """Runs the encoder and leaves its results in the tables, in the given rows."""
        encoder, get, patches = self.model.vision, self.programs.get, bucket.patches
        inputs = [self.runtime.to_device(array) for array in encoder.host_inputs(image, patches)]
        h, cos, sin, bias = get(vision.vision_inputs, patches)(encoder, *inputs, patches)
        block_program = get(vision.vision_block, patches)
        deep = iter(self.features[1:])
        for index, block in enumerate(encoder.blocks):
            h = block_program(block, h, cos, sin, bias)
            if index in encoder.deep_mergers:
                get(vision.store_features, patches, "deep")(encoder.deep_mergers[index], h, next(deep), rows)
        get(vision.store_features, patches, "last")(encoder.merger, h, self.features[0], rows)

    def _logits(self, kind: str, bucket, h: torch.Tensor, last: torch.Tensor | None) -> torch.Tensor:
        key = (bucket.batch, bucket.tokens) if kind == "prefill" else (bucket.batch,)
        return self.programs.get(graphs.output_logits, kind, *key)(self.model.norm, self.model.lm_head, h, last)

    def _sample(self, logits: torch.Tensor, floats: np.ndarray, top_k: np.ndarray, rows: np.ndarray,
                mode: int) -> torch.Tensor:
        send, batch = self.runtime.to_device, logits.shape[0]
        if self.sample_on_card:
            tokens = self.programs.get(sample_tokens, batch, mode)(logits, send(floats), send(top_k), mode)
        else:
            tokens = sample_tokens(logits.cpu(), torch.from_numpy(floats), torch.from_numpy(top_k), mode)
            tokens = tokens.to(self.runtime.device)
        tokens = self.tp.broadcast(tokens)
        self.programs.get(record_tokens, batch)(self.board, send(rows), tokens)
        return tokens

    # --- execution -----------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def execute(self, plan: StepPlan) -> list[PendingBatch]:
        """Issues a plan to the card. Only rank 0 returns results."""
        if plan.scrub:
            self._clear_blocks(plan.scrub)
        failed: dict[str, str] = {}
        if self.rank == 0:
            for request_id in plan.host_release:
                self.host_sampler.release(request_id)
            for request in plan.host_requests:
                try:
                    self.host_sampler.register(request)
                except Exception as error:  # noqa: BLE001 - one bad constraint must not stop the engine
                    logger.exception("could not set up host sampling for %s", request.request_id)
                    failed[request.request_id] = f"output constraint failed: {error}"
        pending = []
        for index, batch in enumerate(plan.batches):
            result = self._run_batch(plan.step, index, batch, failed)
            if result is not None:
                pending.append(result)
        return pending

    def _run_batch(self, step: int, index: int, batch: StepBatch, failed: dict[str, str]) -> PendingBatch | None:
        packed = self.runtime.to_device(batch.ints)
        for slot, row in batch.restore:
            self._copy_state(row, slot, save=False)
        if batch.kind == "image":
            self._encode_image(ImageBucket(*batch.bucket), batch.image, packed)
            return PendingBatch(BatchResult(step, index, None), fence=self.runtime.fence()) if self.rank == 0 else None
        if batch.kind == "prefill":
            bucket = PrefillBucket(*batch.bucket)
            h, last, inputs = self._forward_prefill(bucket, packed)
        else:
            bucket = DecodeBucket(*batch.bucket)
            h, last, inputs = self._forward_decode(bucket, packed)
        for slot, row in batch.save:
            self._copy_state(row, slot, save=True)
        if batch.mode is None:
            if self.model.drafts is not None:
                self._draft(batch.kind, bucket, h, last, inputs, None, batch.following)
            return PendingBatch(BatchResult(step, index, None), fence=self.runtime.fence()) if self.rank == 0 else None

        logits = self._logits(batch.kind, bucket, h, last)
        tokens = self._sample(logits, batch.floats, batch.top_k, batch.board_rows, batch.mode)
        drafts = None
        if self.model.drafts is not None:
            drafts = self._draft(batch.kind, bucket, h, last, inputs, tokens, batch.following)
        if self.rank != 0:
            return None
        result = BatchResult(step, index, None)
        if batch.host_rows:
            self._sample_on_host(batch, logits, result, failed)
        return PendingBatch(result, copy=self.runtime.host_copy(tokens),
                            drafts=None if drafts is None else self.runtime.host_copy(drafts))

    def _sample_on_host(self, batch: StepBatch, logits: torch.Tensor, result: BatchResult,
                        failed: dict[str, str]) -> None:
        host_logits = logits.cpu()
        result.tokens = np.full(logits.shape[0], -1, dtype=np.int32)
        for row, request_id in batch.host_rows:
            if request_id in failed:
                result.errors[row] = failed[request_id]
                continue
            try:
                token, logprobs, done = self.host_sampler.sample(request_id, host_logits[row])
            except ContradictionError as error:
                result.errors[row] = str(error)
                result.refused.append(row)
                continue
            except Exception:  # noqa: BLE001 - it concerns this request alone, and a restart takes minutes
                logger.exception("sampling for %s failed", request_id)
                result.errors[row] = "internal error while sampling"
                continue
            if token < 0:
                result.errors[row] = NOT_FINITE
                continue
            result.tokens[row] = token
            if logprobs is not None:
                result.logprobs[row] = logprobs
            if done:
                result.guide_done.append(row)

    def _copy_state(self, row: int, slot: int, save: bool) -> None:
        send = self.runtime.to_device
        row_index, slot_index = send(np.array([row], dtype=np.int32)), send(np.array([slot], dtype=np.int32))
        for live, saved in self._saved_states:
            # Every kind of state has a graph of its own: torch.compile gives up on a function with more than eight.
            copy = self.programs.get(copy_rows, "save" if save else "restore", *live.shape[1:], str(live.dtype)[6:])
            if save:
                copy(saved, slot_index, live, row_index)
            else:
                copy(live, row_index, saved, slot_index)

    def _clear_blocks(self, blocks: list[int]) -> None:
        for start in range(0, len(blocks), self.SCRUB_BLOCKS):
            chosen = np.full((self.SCRUB_BLOCKS, 1), SCRATCH_BLOCK, dtype=np.int32)
            part = blocks[start:start + self.SCRUB_BLOCKS]
            chosen[:len(part), 0] = part
            slots = {count: self.runtime.to_device((chosen * count + np.arange(count, dtype=np.int32)).ravel())
                     for count in {count for _, count in self._block_caches}}
            for cache, count in self._block_caches:
                self.programs.get(clear_slots, self.SCRUB_BLOCKS * count, *cache.shape[1:])(cache, slots[count])

    # --- warm-up -------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def warmup(self) -> dict:
        """Compiles every graph the scheduler can ask for, then checks one real pass."""
        started = time.monotonic()
        if self.runtime.device_type != "cpu":
            # What is left for the host are small tensors, which many threads only slow down. This has to come before the
            # first graph: torch.compile starts over with every graph once the number of threads is another one.
            torch.set_num_threads(min(4, torch.get_num_threads()))
        if self.config.exec_mode == "compile" and self.config.warmup:
            before = self.runtime.graph_compilations()
            with self.runtime.compile_only():
                self.warm_all()
            self.runtime.synchronize()
            self.programs.sealed = True
            after = self.runtime.graph_compilations()
            if self.rank == 0:
                logger.info("warm-up compiled %d programs (%s device graphs) in %.0f s", len(self.programs),
                            "unknown" if before is None or after is None else after - before,
                            time.monotonic() - started)
        self._probe()
        self._settle()
        return {"seconds": time.monotonic() - started, "programs": len(self.programs), **self.buckets.summary()}

    @torch.inference_mode()
    def warm_all(self) -> None:
        """Runs every graph once, on scratch data."""
        # Largest first: if something does not fit into memory, it shows at once and not after ten minutes.
        jobs = [("image", b) for b in reversed(self.buckets.images)]
        jobs += [("prefill", b) for b in sorted(self.buckets.prefill, key=lambda b: (-b.batch * b.tokens, -b.context))]
        jobs += [("decode", b) for b in sorted(self.buckets.decode, key=lambda b: (-b.blocks, -b.batch))]
        last_log = time.monotonic()
        for done, (kind, bucket) in enumerate(jobs):
            self._dummy(kind, bucket)
            if self.rank == 0 and time.monotonic() - last_log > 15:
                last_log = time.monotonic()
                logger.info("warm-up: %d of %d buckets", done, len(jobs))
        vocab, device = self.spec.vocab_size, self.runtime.device
        for batch in sorted({*self.buckets.prefill_batches, *self.buckets.decode_batches}):
            logits = torch.zeros((batch, vocab), dtype=torch.float32, device=device)
            for mode in (GREEDY, PLAIN, TOP_K, FULL):
                self._sample(logits, *self._idle_sampling(batch), mode)
        if self.snapshots:
            self._copy_state(self.config.max_num_seqs, 0, save=True)
            self._copy_state(self.config.max_num_seqs, 0, save=False)
        self._clear_blocks([SCRATCH_BLOCK])

    def _idle_sampling(self, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        floats = np.tile(np.array([1.0, 1.0, 0.0, 0.5], dtype=np.float32), (batch, 1))
        return floats, np.zeros(batch, dtype=np.int32), np.full(batch, self.config.max_num_seqs, dtype=np.int32)

    def _dummy(self, kind: str, bucket) -> torch.Tensor | None:
        """Runs a bucket on scratch data only."""
        scratch = self.config.max_num_seqs
        if kind == "image":
            rows = np.full(bucket.patches // self.spec.vision.patches_per_token, SCRATCH_ROW, dtype=np.int32)
            return self._encode_image(bucket, None, self.runtime.to_device(rows))
        if kind == "prefill":
            sizes = graphs.prefill_sizes(*bucket.key, self.config.block_size, bool(self.features),
                                         self._ngram_tables)
            parts = [np.zeros(size, dtype=np.int32) for size in sizes]
            parts[2][:] = 1
            parts[3][:] = scratch
            h, last, inputs = self._forward_prefill(bucket, self.runtime.to_device(np.concatenate(parts)))
        else:
            width = self.buckets.window_blocks
            parts = [np.zeros(size, dtype=np.int32) for size in graphs.decode_sizes(
                *bucket.key, width, self._group, *self._ngram_shape, self.model.drafts is not None)]
            parts[1][:] = 1
            parts[2][:] = scratch
            parts[14][:] = scratch
            if self.model.drafts is not None:
                parts[2][bucket.batch // 2:] = self._state_rows - 1
            parts[7][:] = np.minimum(np.arange(bucket.blocks), bucket.batch)
            parts[8][:] = 1
            if width:
                parts[11].reshape(bucket.batch, width)[:, 0] = 1
            h, last, inputs = self._forward_decode(bucket, self.runtime.to_device(np.concatenate(parts)))
        if self.model.drafts is not None:
            tokens = torch.zeros(bucket.batch, dtype=torch.int32, device=self.runtime.device)
            following = None
            if kind == "prefill":
                following = np.zeros(bucket.batch * bucket.tokens + bucket.batch, dtype=np.int32)
            self._draft(kind, bucket, h, last, inputs, tokens, following)
        return self._logits(kind, bucket, h, last)

    def _probe(self) -> None:
        for kind, bucket in (("prefill", self.buckets.prefill[0]), ("decode", self.buckets.decode[0])):
            if not torch.isfinite(self._dummy(kind, bucket)).all():
                raise RuntimeError(f"the {kind} probe after warm-up produced non-finite logits")
        for bucket in self.buckets.images[:1]:
            self._dummy("image", bucket)
            for table in self.features:
                if not torch.isfinite(table[SCRATCH_ROW].float()).all():
                    raise RuntimeError("the image probe after warm-up produced non-finite values")

    def _settle(self) -> None:
        """Start-up is over: keep the interpreter from causing pauses while serving."""
        # The compiler leaves hundreds of thousands of objects behind. They live as long as the process, so there is
        # no point in having the garbage collector walk over them again and again.
        gc.collect()
        gc.freeze()
        if self.config.exec_mode == "compile":
            self._compiled_at_start = self.runtime.graph_compilations()
            self._traced_at_start = traced_graphs()

    def late_compiles(self) -> int:
        """Graphs compiled since start-up: shapes the warm-up missed, and graphs the bridge had dropped."""
        now = time.monotonic()
        if self._compiled_at_start is not None and now >= self._count_again:
            self._count_again = now + 1.0
            recompiled = (self.runtime.graph_compilations() or 0) - self._compiled_at_start
            if recompiled > max(self._recompiled, self.programs.late_compiles) and now >= self._warn_again:
                self._warn_again = now + 60.0
                logger.warning("the bridge has compiled %d graphs again since start-up; it drops graphs when the host "
                               "is short of memory", recompiled)
            traced = traced_graphs() - self._traced_at_start
            if traced > max(self._retraced, self.programs.late_compiles):
                logger.warning("torch.compile has started over with %d graphs since start-up", traced)
            self._recompiled, self._retraced = max(self._recompiled, recompiled), max(self._retraced, traced)
        return max(self.programs.late_compiles, self._recompiled, self._retraced)

    def close(self) -> None:
        self.runtime.synchronize()
        self.tp.close()
