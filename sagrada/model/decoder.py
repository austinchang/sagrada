"""The decoder model and the graph functions executed for each bucket."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sagrada.backend.distributed import TensorParallel
from sagrada.backend.kernels import MASKED, Kernels
from sagrada.core.block_pool import SCRATCH_BLOCK
from sagrada.images import NO_IMAGE, ImageProcessor
from sagrada.log import get_logger
from sagrada.model.checkpoint import Checkpoint
from sagrada.model.layers import (MLP, Attention, DeltaNet, GatedResidual, IndexedAttention, LatentAttention, MoE,
                                  NgramLayer, Residual, RMSNorm, SwigluMoE)
from sagrada.model.spec import LayerSpec, ModelSpec
from sagrada.model.vision import VisionModel
from sagrada.model.weights import WeightLoader, is_extra
from sagrada.ngrams import PIECES

logger = get_logger(__name__)

TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class DecoderLayer(nn.Module):

    def __init__(self, loader: WeightLoader, kernels: Kernels, tp: TensorParallel, spec: ModelSpec, layer: LayerSpec,
                 index: int, block_size: int):
        super().__init__()
        name = f"layers.{index}"
        if spec.streams is not None:
            self.around_mixer = GatedResidual(loader, spec, f"{name}.attn_hyper_connection")
            self.around_mlp = GatedResidual(loader, spec, f"{name}.mlp_hyper_connection")
        else:
            self.around_mixer, self.around_mlp = (
                Residual(RMSNorm(loader, kernels, f"{name}.{norm}", spec.norm_eps, spec.zero_centered_norm))
                for norm in ("input_layernorm", "post_attention_layernorm"))
        self.ngrams = None
        if spec.ngrams is not None and index in spec.ngrams.layers:
            self.ngrams = NgramLayer(loader, kernels, tp, spec, f"{name}.ple")
        if layer.mixer == "deltanet":
            self.mixer = DeltaNet(loader, kernels, tp, spec, f"{name}.linear_attn", block_size)
        elif layer.mixer == "latent":
            self.mixer = LatentAttention(loader, kernels, tp, spec, f"{name}.self_attn", block_size, layer.selects)
        elif layer.mixer == "indexed":
            self.mixer = IndexedAttention(loader, kernels, tp, spec, f"{name}.self_attn", block_size)
        else:
            self.mixer = Attention(loader, kernels, tp, spec, f"{name}.self_attn", block_size, layer.window)
        if layer.mlp == "moe":
            self.mlp = (SwigluMoE if spec.moe.swiglu else MoE)(loader, kernels, tp, spec, f"{name}.mlp")
        else:
            self.mlp = MLP(loader, kernels, tp, f"{name}.mlp", spec.intermediate_size, spec.activation, spec.mlp_bias)

    @property
    def splits_prefill(self) -> bool:
        """Whether prefill steps run the feed-forward block as a graph of its own.

        Compiling the fused operator for hundreds of experts takes the card's compiler many times as long as all the
        rest. The attention needs a graph for every length of the context, the experts only for every number of tokens.
        """
        return not isinstance(self.mlp, MLP)


class DecoderModel(nn.Module):

    def __init__(self, spec: ModelSpec, checkpoint: Checkpoint, kernels: Kernels, tp: TensorParallel,
                 device: torch.device, dtype: torch.dtype, block_size: int, max_model_len: int,
                 quantization: str = "none", image_processor: ImageProcessor | None = None):
        super().__init__()
        spec.check_tensor_parallel(tp.size)
        started = time.monotonic()
        loader = WeightLoader(checkpoint, spec, tp.rank, tp.size, device, dtype, quantization)
        self.spec, self.dtype = spec, dtype
        # Embedding and output head are replicated. They take a few percent of a card, and in exchange no collective is
        # needed for them: every card derives the same logits on its own.
        self.embedding = loader.full("embed_tokens.weight")
        layers = []
        for index, layer in enumerate(spec.layers):
            layers.append(DecoderLayer(loader, kernels, tp, spec, layer, index, block_size))
            if tp.rank == 0 and (index + 1) % 10 == 0:
                logger.info("loaded %d of %d layers", index + 1, spec.num_layers)
        self.layers = nn.ModuleList(layers)
        if spec.streams is not None:
            self.norm = GatedResidual(loader, spec, "hyper_connection_mixer", injects=False)
        else:
            self.norm = RMSNorm(loader, kernels, "norm", spec.norm_eps, spec.zero_centered_norm)
        # Logits are computed in fp32. BF16 would round them to steps of 1/8 and more, so close candidates tie and
        # greedy decoding picks between them by token id.
        if spec.tie_embeddings:
            self.lm_head = loader.place(checkpoint.get(f"{loader.prefix}embed_tokens.weight"), torch.float32)
        else:
            self.lm_head = loader.place(checkpoint.get("lm_head.weight"), torch.float32)
        self._rotary_tables(loader, max_model_len)
        self.vision = None
        if image_processor is not None:  # small enough for every card to have all of it
            self.vision = VisionModel(spec, loader, kernels, image_processor)
        self._report_unused(checkpoint, spec, tp, images=self.vision is not None)
        if tp.rank == 0:
            logger.info("weights loaded in %.1f s", time.monotonic() - started)

    def _rotary_tables(self, loader: WeightLoader, max_model_len: int) -> None:
        # Built on the host, because the card's sine and cosine lose accuracy for large arguments, and with numpy,
        # because the first multi-threaded cosine of a process has been seen to return wrong values in torch.
        inv_freq, scaling = self.spec.rope.inverse_frequencies()
        angles = torch.outer(torch.arange(max_model_len, dtype=torch.float32), inv_freq).double().numpy()
        for name, function in (("cos", np.cos), ("sin", np.sin)):
            half = torch.from_numpy(function(angles)).float() * scaling
            table = torch.cat((half, half), dim=-1).to(self.dtype)
            self.register_buffer(name, table.to(loader.device), persistent=False)
        if self.spec.vision is not None:
            # Tokens of a picture have three positions. This says which numbers of the embedding follow which of them.
            _, rows, cols = self.spec.vision.rope_sections
            axis = torch.zeros(len(inv_freq), dtype=torch.int64)
            axis[1:3 * rows:3], axis[2:3 * cols:3] = 1, 2
            share = (axis.repeat(2) == torch.arange(3).view(-1, 1)).to(self.dtype)
            self.register_buffer("axis_share", share.to(loader.device), persistent=False)

    @staticmethod
    def _report_unused(checkpoint: Checkpoint, spec: ModelSpec, tp: TensorParallel, images: bool) -> None:
        ignorable = ("rotary_emb", "lm_head.weight", "weight_scale", "_packed")
        unused = [name for name in checkpoint.unused()
                  if not is_extra(name, spec, images) and not any(part in name for part in ignorable)]
        if unused and tp.rank == 0:
            logger.warning("%d checkpoint tensors were not used, e.g. %s", len(unused), unused[:3])


# --- graph functions -------------------------------------------------------------------------------------------------
# Each of these is compiled once per bucket. Integer arguments are bucket dimensions and become constants.
#
# Integers stay in int32. The card has no real 64-bit integers, and its compiler is known to get some of the emulated
# operations wrong: selecting between integer tensors with ``where``, gathering, concatenating, computing an index.
# int64 appears only where an operator insists on it, as a cast right in front of it.
#
# Padding reads from and writes to the scratch block and the scratch row, next to real sequences. ``real`` marks what is
# not padding; the layers use it to keep the scratch space at zero. See Attention.prefill for the reason.


def _unpack(packed: torch.Tensor, sizes: list[int]) -> tuple[torch.Tensor, ...]:
    return packed.split(sizes)


def prefill_sizes(batch: int, tokens: int, context: int, window_context: int, block_size: int,
                  images: bool = False, ngram_tables: int = 0) -> list[int]:
    """Layout of the packed integer input of a prefill step."""
    sizes = [batch * tokens, batch, batch, batch, batch * (tokens // block_size), batch * context,
             batch * window_context, batch * tokens * ngram_tables]
    return sizes + [batch * tokens] * 4 if images else sizes


def prefill_inputs(embedding: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor, packed: torch.Tensor,
                   batch: int, tokens: int, context: int, window_context: int, window: int, block_size: int,
                   streams: int = 1, group: int = 0, ngram_tables: int = 0, features: torch.Tensor | None = None,
                   axis_share: torch.Tensor | None = None):
    """Expands the packed host input into everything the prefill layers read.

    ``streams`` says how many copies of the hidden state the model has, ``group`` how many tokens share an entry of its
    index, and ``ngram_tables`` how many n-gram vectors belong to a token. ``features`` is the table with the encoder's
    results, for models that can see.
    """
    ids, past, lengths, state_rows, writes, reads, window_reads, ngram_rows, *pictures = _unpack(
        packed, prefill_sizes(batch, tokens, context, window_context, block_size, features is not None, ngram_tables))
    device = packed.device
    offsets = torch.arange(tokens, dtype=torch.int32, device=device)
    h = embedding.index_select(0, ids)
    image_rows = None
    if features is None:
        positions = (past.view(-1, 1) + offsets).clamp_max(cos_table.shape[0] - 1).flatten()
        cos = cos_table.index_select(0, positions).unsqueeze(1)
        sin = sin_table.index_select(0, positions).unsqueeze(1)
    else:
        image_rows, *places = pictures
        text = (image_rows == NO_IMAGE).to(h.dtype).unsqueeze(-1)
        h = h * text + features.index_select(0, image_rows)  # the row that stands for text is zero
        cos, sin = (sum(table.index_select(0, place) * share for place, share in zip(places, axis_share.unbind(0))
                        ).unsqueeze(1) for table in (cos_table, sin_table))
    if streams > 1:
        h = h.repeat(1, streams)
    inside = torch.arange(block_size, dtype=torch.int32, device=device)
    slots = (writes.view(-1, 1) * block_size + inside).flatten()
    group_slots = None
    if group:
        per_block = block_size // group
        group_slots = (writes.view(-1, 1) * per_block + inside[:per_block]).flatten()
    last = torch.arange(batch, dtype=torch.int32, device=device) * tokens + lengths - 1
    resume = past > 0
    owned = (writes.view(-1, 1) != SCRATCH_BLOCK).expand(-1, block_size).reshape(batch, tokens)
    real = (owned & (offsets < lengths.view(-1, 1))).flatten()

    # Padding sees itself. A row that sees nothing at all is NaN after the softmax of the fused kernel.
    query, key = offsets.view(1, -1, 1), offsets.view(1, 1, -1)
    visible = ((key <= query) & (key < lengths.view(-1, 1, 1))) | (key == query)
    mask = None
    if context:
        columns = torch.arange(context * block_size, dtype=torch.int32, device=device).view(1, 1, -1)
        before = (columns < past.view(-1, 1, 1)).expand(batch, tokens, -1)
        mask = _bias(torch.cat((before, visible), dim=-1), cos_table.dtype)
    window_mask = None
    if window:
        near = visible & (query - key < window)
        if window_context:
            # The windowed layers only gather the last few context blocks; column 0 is at this position:
            base = past.view(-1, 1, 1) - window_context * block_size
            columns = base + torch.arange(window_context * block_size, dtype=torch.int32, device=device).view(1, 1, -1)
            before = (columns >= 0) & (past.view(-1, 1, 1) + query - columns < window)
            near = torch.cat((before, near), dim=-1)
        window_mask = _bias(near, cos_table.dtype)
    return (h, cos, sin, slots, lengths, real, last, state_rows, resume, reads if context else None, mask,
            window_reads if window_context else None, window_mask, image_rows, group_slots,
            ngram_rows.view(-1, ngram_tables) if ngram_tables else None)


def add_features(h: torch.Tensor, features: torch.Tensor, image_rows: torch.Tensor) -> torch.Tensor:
    """What the encoder has to say to the hidden states behind one of the first layers."""
    return h + features.index_select(0, image_rows)


def _bias(visible: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, float("-inf")).unsqueeze(1)


def decode_sizes(batch: int, blocks: int, window_blocks: int, group: int = 0, ngram_layers: int = 0,
                 ngram_orders: int = 0) -> list[int]:
    """Layout of the packed integer input of a decode step."""
    return ([batch] * 6 + [blocks] * 3 + [batch * window_blocks] * 3 + [batch if group else 0]
            + [batch * ngram_layers * ngram_orders * PIECES])


def decode_inputs(embedding: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor, board: torch.Tensor,
                  packed: torch.Tensor, batch: int, blocks: int, window_blocks: int, block_size: int,
                  streams: int = 1, group: int = 0, ngram_layers: int = 0, ngram_orders: int = 0):
    """Expands the packed host input into everything the decode layers read.

    ``board`` holds the last sampled token of every running sequence on the device. Reading it here means the next
    step can be issued before the host has seen the previous token. For ``streams`` and ``group`` see prefill_inputs.
    There are ``ngram_layers`` layers with vectors for up to ``ngram_orders`` + 1 tokens together.
    """
    (host_ids, use_host, rows, indices, positions, current, reads, groups, usage, w_reads, w_first, w_last, group_slots,
     ngrams) = _unpack(packed, decode_sizes(batch, blocks, window_blocks, group, ngram_layers, ngram_orders))
    device, dtype = packed.device, cos_table.dtype
    ids = host_ids * use_host + board.index_select(0, rows) * (use_host == 0).to(torch.int32)
    h = embedding.index_select(0, ids)
    if streams > 1:
        h = h.repeat(1, streams)
    cos = cos_table.index_select(0, positions).unsqueeze(1)
    sin = sin_table.index_select(0, positions).unsqueeze(1)
    slots = current * block_size + indices % block_size
    real = current != SCRATCH_BLOCK
    columns = torch.arange(block_size, dtype=torch.int32, device=device).view(1, -1)
    lanes = torch.arange(batch, dtype=torch.int32, device=device).view(1, -1)

    def table(visible: torch.Tensor, group: torch.Tensor):
        bias = torch.zeros_like(visible, dtype=torch.float32).masked_fill(~visible, MASKED)
        return bias, group, (group.view(-1, 1) == lanes).to(dtype)

    full = (reads, *table(columns < usage.view(-1, 1), groups))
    windowed = None
    if window_blocks:
        w_groups = lanes.view(-1, 1).expand(-1, window_blocks).flatten()
        visible = (columns >= w_first.view(-1, 1)) & (columns < w_last.view(-1, 1))
        windowed = (w_reads, *table(visible, w_groups))
    return (h, cos, sin, slots, real, rows, full, windowed, ids, group_slots if group else None,
            ngrams.view(batch, ngram_layers, ngram_orders, PIECES) if ngram_layers else None)


# In a prefill step, ``whole`` says whether the feed-forward block is part of the graph.


def feed_forward(layer: DecoderLayer, h):
    x, gates = layer.around_mlp.enter(h)
    return layer.around_mlp.leave(h, layer.mlp(x), gates)


def _finish(layer: DecoderLayer, h, out, gates, whole: bool = True):
    """Adds the output of the mixer, then runs the feed-forward block."""
    h = layer.around_mixer.leave(h, out, gates)
    return feed_forward(layer, h) if whole else h


def attention_prefill(layer: DecoderLayer, whole: bool, h, cos, sin, k_cache, v_cache, slots, reads, mask, lengths,
                      real):
    x, gates = layer.around_mixer.enter(h)
    out = layer.mixer.prefill(x, cos, sin, k_cache, v_cache, slots, reads, mask, lengths, real)
    return _finish(layer, h, out, gates, whole)


def attention_decode(layer: DecoderLayer, h, cos, sin, k_cache, v_cache, slots, real, reads, bias, groups, mapping):
    x, gates = layer.around_mixer.enter(h)
    out = layer.mixer.decode(x, cos, sin, k_cache, v_cache, slots, real, reads, bias, groups, mapping)
    return _finish(layer, h, out, gates)


def indexed_prefill(layer: DecoderLayer, whole: bool, h, cos, sin, k_cache, v_cache, index_cache, tails, slots,
                    group_slots, reads, mask, state_rows, lengths, real):
    x, gates = layer.around_mixer.enter(h)
    out = layer.mixer.prefill_indexed(x, cos, sin, k_cache, v_cache, index_cache, tails, slots, group_slots, reads, mask,
                                      state_rows, lengths, real)
    return _finish(layer, h, out, gates, whole)


def indexed_decode(layer: DecoderLayer, h, cos, sin, k_cache, v_cache, index_cache, tails, slots, group_slots, rows,
                   real, reads, bias, groups, mapping):
    x, gates = layer.around_mixer.enter(h)
    out = layer.mixer.decode_indexed(x, cos, sin, k_cache, v_cache, index_cache, tails, slots, group_slots, rows, real,
                                     reads, bias, groups, mapping)
    return _finish(layer, h, out, gates)


def latent_prefill(layer: DecoderLayer, whole: bool, h, cos, sin, cache, index_cache, slots, reads, mask, lengths, real):
    """Returns the hidden states and the mask for the layers that have no index of their own."""
    x, gates = layer.around_mixer.enter(h)
    out, mask = layer.mixer.prefill(x, cos, sin, cache, index_cache, slots, reads, mask, lengths, real)
    return _finish(layer, h, out, gates, whole), mask


def latent_decode(layer: DecoderLayer, h, cos, sin, cache, index_cache, slots, real, reads, bias, groups, mapping):
    x, gates = layer.around_mixer.enter(h)
    out, bias = layer.mixer.decode(x, cos, sin, cache, index_cache, slots, real, reads, bias, groups, mapping)
    return _finish(layer, h, out, gates), bias


def deltanet_prefill(layer: DecoderLayer, whole: bool, h, conv_pool, state_pool, state_rows, resume, lengths):
    x, gates = layer.around_mixer.enter(h)
    out = layer.mixer.prefill(x, conv_pool, state_pool, state_rows, resume, lengths)
    return _finish(layer, h, out, gates, whole)


def deltanet_decode(layer: DecoderLayer, h, conv_pool, state_pool, state_rows, real):
    x, gates = layer.around_mixer.enter(h)
    return _finish(layer, h, layer.mixer.decode(x, conv_pool, state_pool, state_rows, real), gates)


def ngram_prefill(ngrams: NgramLayer, h, table_rows, pool, state_rows, resume, lengths):
    return ngrams.prefill(h, table_rows, pool, state_rows, resume, lengths)


def ngram_decode(ngrams: NgramLayer, h, ids, before, pool, state_rows, real):
    return ngrams.decode(h, ids, before, pool, state_rows, real)


def output_logits(norm: RMSNorm | GatedResidual, lm_head: torch.Tensor, h: torch.Tensor,
                  last: torch.Tensor | None) -> torch.Tensor:
    """Logits in fp32 for the selected positions."""
    if last is not None:
        h = h.index_select(0, last)
    return F.linear(norm(h).float(), lm_head)
