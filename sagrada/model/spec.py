"""Turns a HuggingFace ``config.json`` into the engine's own model description.

The raw JSON is parsed here instead of going through ``AutoConfig``: field names moved between transformers 4 and 5
(``rope_scaling`` / ``rope_parameters``, ``num_experts`` / ``num_local_experts``) and the engine must read a
checkpoint the same way whatever version happens to be in the container.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace

from sagrada.config import ConfigError

MXFP4_GROUP = 32  # columns of a matrix in MXFP4 that share a scale


class UnsupportedModelError(ValueError):
    """The checkpoint uses an architecture or an option this engine does not implement."""
    operator_error = True


@dataclass(frozen=True)
class RopeSpec:
    dim: int
    theta: float = 10000.0
    kind: str = "default"
    factor: float = 1.0
    original_max_position: int = 0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    attention_factor: float | None = None
    mscale: float | None = None
    mscale_all_dim: float | None = None
    truncate: bool = True

    def inverse_frequencies(self):
        """Returns (inv_freq, attention scaling). Computed in fp32 on the host, exactly like the training code."""
        import torch

        exponent = torch.arange(0, self.dim, 2, dtype=torch.int64).to(torch.float32) / self.dim
        base = self.theta**exponent
        inv_freq = 1.0 / base
        if self.kind == "default":
            return inv_freq, 1.0
        if self.kind == "linear":
            return inv_freq / self.factor, 1.0
        if self.kind == "llama3":
            low_wavelen = self.original_max_position / self.low_freq_factor
            high_wavelen = self.original_max_position / self.high_freq_factor
            wavelen = 2 * math.pi / inv_freq
            scaled = torch.where(wavelen > low_wavelen, inv_freq / self.factor, inv_freq)
            smooth = (self.original_max_position / wavelen - self.low_freq_factor) / (
                self.high_freq_factor - self.low_freq_factor)
            smoothed = (1 - smooth) * scaled / self.factor + smooth * scaled
            medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
            return torch.where(medium, smoothed, scaled), 1.0
        if self.kind == "yarn":
            return self._yarn(base)
        raise UnsupportedModelError(f"rope type {self.kind!r} is not supported")

    def _yarn(self, base):
        import torch

        def mscale(scale: float, m: float = 1.0) -> float:
            return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

        attention = self.attention_factor
        if attention is None:
            if self.mscale and self.mscale_all_dim:
                attention = mscale(self.factor, self.mscale) / mscale(self.factor, self.mscale_all_dim)
            else:
                attention = mscale(self.factor)

        def correction_dim(rotations: float) -> float:
            return self.dim * math.log(self.original_max_position / (rotations * 2 * math.pi)) / (
                2 * math.log(self.theta))

        low, high = correction_dim(self.beta_fast), correction_dim(self.beta_slow)
        if self.truncate:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, self.dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(self.dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
        keep = 1 - ramp
        inv_freq = 1.0 / (self.factor * base) * (1 - keep) + 1.0 / base * keep
        return inv_freq, float(attention)


@dataclass(frozen=True)
class SwigluSpec:
    """Constants of the gate in GPT-OSS's experts, see :func:`sagrada.backend.kernels.swiglu`."""
    alpha: float = 1.702
    limit: float = 7.0


@dataclass(frozen=True)
class MoeSpec:
    num_experts: int
    top_k: int
    intermediate_size: int
    # "softmax": probabilities over all experts, of which the largest are used.
    # "top_k_softmax": the largest scores are picked first, and the softmax is over those only (GPT-OSS).
    # "sigmoid": every expert has a score of its own; a learned offset only takes part in the choice (GLM-5, DeepSeek).
    routing: str = "softmax"
    normalize_top_k: bool = True
    scale: float = 1.0  # of the weights
    shared_intermediate_size: int = 0
    swiglu: SwigluSpec | None = None  # set for experts with biases and GPT-OSS's gate


@dataclass(frozen=True)
class DeltaNetSpec:
    """Gated DeltaNet mixer (the linear attention layers of Qwen3.5 to Qwen3.8)."""
    num_key_heads: int
    num_value_heads: int
    key_dim: int
    value_dim: int
    conv_kernel: int
    gate: str = "silu"  # activation of the output gate


@dataclass(frozen=True)
class LatentSpec:
    """Multi-head latent attention: all heads share one compressed key-value vector per token (GLM-5, DeepSeek)."""
    query_rank: int
    kv_rank: int
    plain_dim: int  # part of a head's query without a position
    rope_dim: int  # part with rotary position embedding
    value_dim: int
    # Sparse attention: a small index decides which tokens of the context the heads get to see. 0: all of them.
    index_top_k: int = 0
    index_heads: int = 0
    index_dim: int = 0


@dataclass(frozen=True)
class StreamsSpec:
    """Gated residuals (Qwen4). The hidden state runs through the layers in ``count`` copies. Learned gates, computed by
    way of ``rank`` numbers, mix them into the input of every block and say how much of its output each copy gets."""
    count: int
    rank: int


@dataclass(frozen=True)
class GroupIndexSpec:
    """Qwen's sparse attention: an index with one entry per ``group`` neighbouring tokens. A query sees the tokens of
    the ``budget // group`` most relevant complete groups and those of the last, incomplete one."""
    heads: int
    dim: int
    budget: int
    group: int


@dataclass(frozen=True)
class NgramSpec:
    """Learned vectors for the last few tokens together (Qwen4's per-layer embedding), looked up by a hash.

    Every head has a table of its own. The first ``heads_per_order`` heads look up the last two tokens, the next ones the
    last three, and so on up to ``order`` tokens.
    """
    layers: tuple[int, ...]  # in front of which the vectors are added to the hidden state
    dim: int  # of a vector, all heads together
    order: int
    heads_per_order: int
    table_size: int  # rows per head, at least; the tables have different prime numbers of rows
    seed: int
    conv_kernel: int
    boundary: int  # the token behind which a new text starts

    @property
    def heads(self) -> int:
        return (self.order - 1) * self.heads_per_order

    @property
    def tables(self) -> int:
        """Vectors to look up for a token, all layers together."""
        return len(self.layers) * self.heads

    @property
    def conv_reach(self) -> int:
        """Earlier tokens that the convolution over the vectors looks back to."""
        return (self.conv_kernel - 1) * self.order


@dataclass(frozen=True)
class VisionSpec:
    """The image encoder of Qwen3-VL and Qwen3.5: a transformer over the patches of a picture. ``merge_size`` squared
    neighbouring patches become one token of the decoder."""
    hidden_size: int
    intermediate_size: int
    num_heads: int
    depth: int
    activation: str
    channels: int
    patch_size: int
    merge_size: int
    position_grid: int  # side of the square grid of learned positions
    out_size: int  # hidden size of the decoder
    rope_theta: float
    # What comes out of these blocks is added to the hidden states after the first layers of the decoder.
    deep_blocks: tuple[int, ...]
    image_token: int
    # Which numbers of the decoder's rotary embedding follow the time, the row and the column of an image token.
    rope_sections: tuple[int, int, int]

    @property
    def patches_per_token(self) -> int:
        return self.merge_size**2

    @property
    def feature_size(self) -> int:
        """Numbers per image token that the decoder needs."""
        return self.out_size * (1 + len(self.deep_blocks))


@dataclass(frozen=True)
class LayerSpec:
    mixer: str = "attention"  # "attention", "indexed" (attention with a group index), "deltanet" or "latent"
    mlp: str = "dense"  # "dense" or "moe"
    window: int | None = None  # sliding window in tokens, None for full attention
    selects: bool = False  # latent attention: has an index of its own; the others use the last choice before them


@dataclass(frozen=True)
class ModelSpec:
    architecture: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    norm_eps: float
    max_position: int
    rope: RopeSpec
    layers: tuple[LayerSpec, ...]
    activation: str = "silu"
    qkv_bias: bool = False
    out_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    gated_attention: bool = False
    attention_sinks: bool = False
    zero_centered_norm: bool = False
    tie_embeddings: bool = False
    moe: MoeSpec | None = None
    deltanet: DeltaNetSpec | None = None
    latent: LatentSpec | None = None
    streams: StreamsSpec | None = None
    group_index: GroupIndexSpec | None = None
    ngrams: NgramSpec | None = None
    vision: VisionSpec | None = None
    mtp: bool = False  # there is a layer that predicts the token after the next one
    eos_token_ids: tuple[int, ...] = ()
    checkpoint_dtype: str = "bfloat16"
    quantization_config: dict | None = field(default=None, hash=False)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def stored_as(self) -> str:
        """How the checkpoint holds its large matrices: "plain", "fp8" or "mxfp4"."""
        quant = self.quantization_config
        if not quant:
            return "plain"
        method, form = quant.get("quant_method"), quant.get("format")
        if method == "fp8" or (method == "compressed-tensors" and form == "float-quantized"):
            return "fp8"
        if method == "mxfp4" and self.moe is not None and self.moe.swiglu is not None:
            return "mxfp4"
        raise UnsupportedModelError(f"checkpoint quantisation {method!r} (format {form!r}) is not supported; use a "
                                    "BF16 checkpoint or an FP8 one")

    def precision(self, quantization: str) -> str:
        """What the large matrices are multiplied in with the given ``quantization`` setting: "plain" stands for the
        dtype of the model. Raises if the setting does not fit the model."""
        stored = self.stored_as
        if quantization == "auto":
            # 4-bit experts are unpacked to BF16 unless asked for, which is also what Intel's server does.
            return "fp8" if stored == "fp8" else "plain"
        if quantization == "mxfp4" and stored != "mxfp4":
            raise UnsupportedModelError("quantization mxfp4 needs a checkpoint that is stored in MXFP4")
        if quantization == "fp8" and self.moe is not None and self.moe.swiglu is not None:
            raise UnsupportedModelError("the experts of this model cannot run in FP8; use auto or mxfp4")
        return "plain" if quantization == "none" else quantization

    @property
    def has_recurrent_state(self) -> bool:
        return any(layer.mixer == "deltanet" for layer in self.layers)

    @property
    def window(self) -> int | None:
        """The sliding window shared by all windowed layers, if there are any."""
        windows = {layer.window for layer in self.layers if layer.window is not None}
        if len(windows) > 1:
            raise UnsupportedModelError(f"layers with different sliding windows are not supported: {sorted(windows)}")
        return windows.pop() if windows else None

    @property
    def draft_layers(self) -> tuple[LayerSpec, ...]:
        """The prediction layer, if there is one. It is built like the layers with an index."""
        if not self.mtp:
            return ()
        return next(layer for layer in self.layers if layer.mixer == "indexed" and layer.mlp == "moe"),

    def kv_bytes_per_token(self, dtype_size: int, tp_size: int = 1) -> int:
        """KV cache bytes per token held by one card."""
        layers = self.layers + self.draft_layers
        numbers = sum(sum(self.cache_widths(layer, tp_size)) for layer in layers)
        if self.group_index is not None:
            indexed = sum(layer.mixer == "indexed" for layer in layers)
            numbers += -(-indexed * self.group_index.dim // self.group_index.group)
        return dtype_size * numbers

    def cache_widths(self, layer: LayerSpec, tp_size: int = 1) -> tuple[int, int]:
        """Numbers per token in the two caches of a layer: keys and values, or latent vectors and index keys."""
        if layer.mixer == "latent":  # not split: every card needs all of it
            return self.latent.kv_rank + self.latent.rope_dim, self.latent.index_dim if layer.selects else 0
        width = max(1, self.num_kv_heads // tp_size) * self.head_dim if layer.mixer in ("attention", "indexed") else 0
        return width, width

    def check_tensor_parallel(self, tp_size: int) -> None:
        if tp_size == 1:
            return
        if self.num_heads % tp_size:
            raise UnsupportedModelError(f"{self.num_heads} attention heads cannot be split over {tp_size} cards")
        if self.latent is None and self.num_kv_heads % tp_size and tp_size % self.num_kv_heads:
            raise UnsupportedModelError(f"{self.num_kv_heads} KV heads cannot be split over {tp_size} cards")
        dense = any(layer.mlp == "dense" for layer in self.layers)
        experts = self.moe.intermediate_size if self.moe else 0
        if self.moe is not None and self.moe.swiglu is not None:
            # GPT-OSS's experts can be split unevenly, in MXFP4 between groups of columns.
            if experts // (MXFP4_GROUP if self.stored_as == "mxfp4" else 1) < tp_size:
                raise UnsupportedModelError(f"experts of size {experts} cannot be split over {tp_size} cards")
            experts = 0
        for name, size in (("intermediate_size", self.intermediate_size if dense else 0),
                           ("moe intermediate_size", experts),
                           ("shared expert size", self.moe.shared_intermediate_size if self.moe else 0)):
            if size % tp_size:
                raise UnsupportedModelError(f"{name} {size} cannot be split over {tp_size} cards")
        if self.deltanet and (self.deltanet.num_key_heads % tp_size or self.deltanet.num_value_heads % tp_size):
            raise UnsupportedModelError(f"DeltaNet heads cannot be split over {tp_size} cards")
        if self.ngrams and self.ngrams.heads % tp_size:
            raise UnsupportedModelError(f"{self.ngrams.heads} n-gram tables cannot be split over {tp_size} cards")


_LLAMA = ("LlamaForCausalLM", "MistralForCausalLM")
_QWEN2 = ("Qwen2ForCausalLM",)
_QWEN3 = ("Qwen3ForCausalLM", "Qwen3VLForConditionalGeneration")
_QWEN3_MOE = ("Qwen3MoeForCausalLM", "Qwen3VLMoeForConditionalGeneration")
_QWEN35 = ("Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration")
_QWEN35_MOE = ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")
_QWEN4 = ("Qwen4ForCausalLM", "Qwen4ForConditionalGeneration")
# Qwen4-35B-A3B, and Qwen3.8-Flash-Next, which was the preview of this architecture.
_QWEN4_MOE = ("Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration", "Qwen4ExpForCausalLM",
              "Qwen4ExpForConditionalGeneration")
_GPT_OSS = ("GptOssForCausalLM",)
_GLM5 = ("GlmMoeDsaForCausalLM",)
SUPPORTED_ARCHITECTURES = (_LLAMA + _QWEN2 + _QWEN3 + _QWEN3_MOE + _QWEN35 + _QWEN35_MOE + _QWEN4 + _QWEN4_MOE
                           + _GPT_OSS + _GLM5)

_ACTIVATIONS = ("silu", "gelu", "gelu_pytorch_tanh", "relu")


def load_config(model_dir: str) -> dict:
    path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(path):
        raise ConfigError(f"{path} not found; the model must be a local HuggingFace checkpoint directory")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _rope(cfg: dict, head_dim: int, max_position: int) -> RopeSpec:
    params = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    kind = params.get("rope_type") or params.get("type") or "default"
    if kind == "mrope":  # multimodal positions; identical to plain RoPE as long as the input is text
        kind = "default"
    theta = float(params.get("rope_theta") or cfg.get("rope_theta") or 10000.0)
    partial = float(params.get("partial_rotary_factor") or cfg.get("partial_rotary_factor") or 1.0)
    dim = int(head_dim * partial)
    if kind == "default":
        return RopeSpec(dim=dim, theta=theta)
    if kind not in ("linear", "llama3", "yarn"):
        raise UnsupportedModelError(f"rope type {kind!r} is not supported")
    original = int(params.get("original_max_position_embeddings") or max_position)
    return RopeSpec(
        dim=dim,
        theta=theta,
        kind=kind,
        factor=float(params.get("factor") or max_position / original),
        original_max_position=original,
        low_freq_factor=float(params.get("low_freq_factor") or 1.0),
        high_freq_factor=float(params.get("high_freq_factor") or 4.0),
        beta_fast=float(params.get("beta_fast") or 32.0),
        beta_slow=float(params.get("beta_slow") or 1.0),
        attention_factor=params.get("attention_factor"),
        mscale=params.get("mscale"),
        mscale_all_dim=params.get("mscale_all_dim"),
        truncate=bool(params.get("truncate", True)),
    )


def _windows(cfg: dict, arch: str, num_layers: int) -> list[int | None]:
    window = cfg.get("sliding_window")
    if not window:
        return [None] * num_layers
    if arch == "MistralForCausalLM":
        return [int(window)] * num_layers
    types = cfg.get("layer_types")
    if arch in _GPT_OSS:
        types = types or ["full_attention" if index % 2 else "sliding_attention" for index in range(num_layers)]
    elif not cfg.get("use_sliding_window", False):
        return [None] * num_layers
    if types:
        return [int(window) if kind == "sliding_attention" else None for kind in types]
    first = int(cfg.get("max_window_layers", num_layers))
    return [int(window) if index >= first else None for index in range(num_layers)]


def _token_ids(value) -> tuple[int, ...]:
    if value is None:
        return ()
    return tuple(int(v) for v in value) if isinstance(value, (list, tuple)) else (int(value),)


def _selecting_layers(cfg: dict, num_layers: int) -> list[bool]:
    """GLM-5: which layers choose the visible part of the context themselves."""
    kinds = cfg.get("indexer_types")
    pattern = cfg.get("index_topk_pattern")
    if not kinds and pattern:
        kinds = [{"F": "full", "S": "shared"}.get(kind, kind) for kind in pattern]
    if not kinds:
        every, first = max(int(cfg.get("index_topk_freq") or 1), 1), int(cfg.get("index_skip_topk_offset", 2))
        kinds = ["shared" if max(index - first + 1, 0) % every else "full" for index in range(num_layers)]
    if len(kinds) < num_layers or kinds[0] != "full" or set(kinds) - {"full", "shared"}:
        raise UnsupportedModelError(f"unexpected description of the sparse attention: {kinds[:8]}")
    return [kind == "full" for kind in kinds[:num_layers]]


def _group_index(cfg: dict) -> GroupIndexSpec:
    group = int(cfg.get("indexer_compress_ratio") or 4)
    if int(cfg.get("indexer_kv_heads") or 1) != 1:
        raise UnsupportedModelError("an index with more than one key per group is not supported")
    return GroupIndexSpec(heads=int(cfg["indexer_n_heads"]), dim=int(cfg["indexer_head_dim"]),
                          budget=int(cfg["indexer_budget"]) // group * group, group=group)


def _ngrams(cfg: dict) -> NgramSpec:
    eos = _token_ids(cfg.get("eos_token_id"))
    if not eos:
        raise UnsupportedModelError("the n-gram tables need an eos_token_id in the text configuration")
    ngrams = NgramSpec(
        layers=tuple(sorted({int(number) - 1 for number in cfg["ple_layer_ids"]})),
        dim=int(cfg.get("ple_embed_dim") or cfg["hidden_size"]),
        order=int(cfg.get("ngram_size") or 3),
        heads_per_order=int(cfg.get("heads_per_ngram") or 8),
        table_size=int(cfg.get("ngram_vocab_size_base") or 20_000_000),
        seed=int(cfg.get("seed") or 1234),
        conv_kernel=int(cfg.get("ple_conv_kernel_size") or 4),
        boundary=eos[0],
    )
    if ngrams.order < 2 or ngrams.dim % ngrams.heads:
        raise UnsupportedModelError(f"n-gram vectors of size {ngrams.dim} cannot be split over {ngrams.heads} heads")
    return ngrams


def _vision(config: dict, cfg: dict, head_dim: int) -> VisionSpec | None:
    vision = config.get("vision_config")
    if not vision or config.get("image_token_id") is None:
        return None
    grid = math.isqrt(int(vision["num_position_embeddings"]))
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if grid**2 != int(vision["num_position_embeddings"]):
        raise UnsupportedModelError("the learned positions of the image encoder do not form a square")
    if rope.get("mrope_interleaved") is False:
        raise UnsupportedModelError("this way of giving positions to images (mrope that is not interleaved) is not "
                                    "supported")
    partial = float(rope.get("partial_rotary_factor") or cfg.get("partial_rotary_factor") or 1.0)
    usual = [24, 20, 20] if int(head_dim * partial) // 2 >= 60 else [11, 11, 10]
    return VisionSpec(
        hidden_size=int(vision["hidden_size"]),
        intermediate_size=int(vision["intermediate_size"]),
        num_heads=int(vision["num_heads"]),
        depth=int(vision["depth"]),
        activation=vision.get("hidden_act") or "gelu_pytorch_tanh",
        channels=int(vision.get("in_channels") or vision.get("in_chans") or 3),
        patch_size=int(vision["patch_size"]),
        merge_size=int(vision["spatial_merge_size"]),
        position_grid=grid,
        out_size=int(vision["out_hidden_size"]),
        rope_theta=float((vision.get("rope_parameters") or {}).get("rope_theta") or 10000.0),
        deep_blocks=tuple(vision.get("deepstack_visual_indexes") or ()),
        image_token=int(config["image_token_id"]),
        rope_sections=tuple(rope.get("mrope_section") or usual),
    )


def build_spec(config: dict) -> ModelSpec:
    architectures = config.get("architectures") or []
    arch = next((a for a in architectures if a in SUPPORTED_ARCHITECTURES), None)
    if arch is None:
        raise UnsupportedModelError(f"architecture {architectures or config.get('model_type')} is not supported. "
                                    f"Supported: {', '.join(SUPPORTED_ARCHITECTURES)}")
    multimodal = "text_config" in config
    cfg = dict(config["text_config"]) if multimodal else dict(config)

    hidden = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    num_layers = int(cfg["num_hidden_layers"])
    head_dim = int(cfg.get("head_dim") or hidden // heads)
    max_position = int(cfg.get("max_position_embeddings") or 4096)
    activation = cfg.get("hidden_act") or "silu"
    if activation not in _ACTIVATIONS:
        raise UnsupportedModelError(f"activation {activation!r} is not supported")

    is_qwen4 = arch in _QWEN4 + _QWEN4_MOE
    is_qwen35 = arch in _QWEN35 + _QWEN35_MOE or is_qwen4  # Qwen4 is built on it
    is_gpt_oss = arch in _GPT_OSS
    is_glm5 = arch in _GLM5
    is_moe = arch in _QWEN3_MOE + _QWEN35_MOE + _QWEN4_MOE + _GPT_OSS + _GLM5
    attention_bias = bool(cfg.get("attention_bias", is_gpt_oss))

    moe = None
    if is_gpt_oss:
        moe = MoeSpec(
            num_experts=int(cfg["num_local_experts"]),
            top_k=int(cfg.get("num_experts_per_tok") or 4),
            intermediate_size=int(cfg["intermediate_size"]),
            routing="top_k_softmax",
            swiglu=SwigluSpec(float(cfg.get("swiglu_alpha") or 1.702), float(cfg.get("swiglu_limit") or 7.0)),
        )
        if not (cfg.get("rope_parameters") or cfg.get("rope_scaling")):
            cfg["rope_parameters"] = {"rope_type": "yarn", "factor": 32.0, "truncate": False,
                                      "original_max_position_embeddings": 4096}
        cfg.setdefault("rope_theta", 150000.0)
    elif is_glm5:
        if int(cfg.get("n_group") or 1) != 1:
            raise UnsupportedModelError("experts that are chosen in groups (n_group) are not supported")
        moe = MoeSpec(
            num_experts=int(cfg["n_routed_experts"]),
            top_k=int(cfg["num_experts_per_tok"]),
            intermediate_size=int(cfg["moe_intermediate_size"]),
            routing="sigmoid",
            normalize_top_k=bool(cfg.get("norm_topk_prob", True)),
            scale=float(cfg.get("routed_scaling_factor") or 1.0),
            shared_intermediate_size=int(cfg["moe_intermediate_size"]) * int(cfg.get("n_shared_experts") or 0),
        )
    elif is_moe:
        experts = cfg.get("num_experts") or cfg.get("num_local_experts")
        moe = MoeSpec(
            num_experts=int(experts),
            top_k=int(cfg["num_experts_per_tok"]),
            intermediate_size=int(cfg["moe_intermediate_size"]),
            # Qwen3 with images, Qwen3.5 and their relatives always do, whether the configuration mentions it or not.
            normalize_top_k=bool(cfg.get("norm_topk_prob", arch != "Qwen3MoeForCausalLM")) if (
                arch == "Qwen3MoeForCausalLM" or is_qwen4) else True,
            shared_intermediate_size=int(cfg.get("shared_expert_intermediate_size") or 0) if is_qwen35 else 0,
        )

    deltanet = None
    mixers = ["attention"] * num_layers
    if is_qwen35:
        types = cfg.get("layer_types")
        if not types:
            interval = int(cfg.get("full_attention_interval") or 4)
            types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers)]
        # One and the same layer goes by three names in the checkpoints of Qwen4 and different versions of transformers.
        full = {"full_attention", "indexed_attention", "qwen_sparse_attention"} if is_qwen4 else {"full_attention"}
        unknown = set(types) - {"linear_attention"} - full
        if unknown:
            raise UnsupportedModelError(f"layer types {sorted(unknown)} are not supported")
        indexed = is_qwen4 and cfg.get("indexer_n_heads")
        mixers = ["deltanet" if kind == "linear_attention" else "indexed" if indexed else "attention"
                  for kind in types]
        gate = cfg.get("output_gate_type") or activation if is_qwen4 else "silu"
        if gate not in ("silu", "sigmoid"):
            raise UnsupportedModelError(f"output gate {gate!r} is not supported")
        deltanet = DeltaNetSpec(
            num_key_heads=int(cfg["linear_num_key_heads"]),
            num_value_heads=int(cfg["linear_num_value_heads"]),
            key_dim=int(cfg["linear_key_head_dim"]),
            value_dim=int(cfg["linear_value_head_dim"]),
            conv_kernel=int(cfg["linear_conv_kernel_dim"]),
            gate=gate,
        )

    latent, selects = None, [False] * num_layers
    if is_glm5:
        latent = LatentSpec(
            query_rank=int(cfg["q_lora_rank"]), kv_rank=int(cfg["kv_lora_rank"]),
            plain_dim=int(cfg["qk_nope_head_dim"]), rope_dim=int(cfg["qk_rope_head_dim"]),
            value_dim=int(cfg["v_head_dim"]), index_top_k=int(cfg.get("index_topk") or 0),
            index_heads=int(cfg.get("index_n_heads") or 0), index_dim=int(cfg.get("index_head_dim") or 0))
        head_dim = latent.rope_dim  # the only part with a position
        mixers = ["latent"] * num_layers
        if latent.index_top_k:
            selects = _selecting_layers(cfg, num_layers)

    dense_only = set(cfg.get("mlp_only_layers") or [])
    if is_glm5:
        kinds = cfg.get("mlp_layer_types")
        dense_only = {i for i in range(num_layers)
                      if (kinds[i] == "dense" if kinds else i < int(cfg.get("first_k_dense_replace") or 0))}
    sparse_step = int(cfg.get("decoder_sparse_step") or 1)
    windows = _windows(cfg, arch, num_layers)
    layers = tuple(
        LayerSpec(
            mixer=mixers[i],
            mlp="moe" if is_moe and i not in dense_only and (i + 1) % sparse_step == 0 else "dense",
            window=windows[i],
            selects=selects[i],
        ) for i in range(num_layers))

    # Qwen3.5 keeps partial_rotary_factor 0.25 in rope_parameters; early checkpoints omit it.
    if is_qwen35 and not (cfg.get("rope_parameters") or {}).get("partial_rotary_factor"):
        cfg.setdefault("partial_rotary_factor", 0.25)

    return ModelSpec(
        architecture=arch,
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=hidden,
        intermediate_size=int(cfg.get("intermediate_size") or 0),
        num_heads=heads,
        num_kv_heads=int(cfg.get("num_key_value_heads") or heads),
        head_dim=head_dim,
        norm_eps=float(cfg.get("rms_norm_eps") or 1e-6),
        max_position=max_position,
        rope=_rope(cfg, head_dim, max_position),
        layers=layers,
        activation=activation,
        qkv_bias=True if arch in _QWEN2 else attention_bias,
        out_bias=False if arch in _QWEN2 else attention_bias,
        mlp_bias=bool(cfg.get("mlp_bias", False)) if arch in _LLAMA else False,
        qk_norm=arch in _QWEN3 + _QWEN3_MOE or is_qwen35,
        gated_attention=is_qwen35,
        attention_sinks=is_gpt_oss,
        zero_centered_norm=is_qwen35,
        mtp="indexed" in mixers and is_moe and is_qwen4 and int(cfg.get("mtp_num_hidden_layers") or 0) == 1,
        streams=StreamsSpec(int(cfg["hc_count"]), int(cfg["hc_lowrank"])) if is_qwen4 else None,
        group_index=_group_index(cfg) if "indexed" in mixers else None,
        ngrams=_ngrams(cfg) if arch in _QWEN4_MOE and cfg.get("ple_layer_ids") else None,
        tie_embeddings=bool(cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
        moe=moe,
        deltanet=deltanet,
        latent=latent,
        vision=_vision(config, cfg, head_dim) if multimodal else None,
        eos_token_ids=_token_ids(cfg.get("eos_token_id", config.get("eos_token_id"))),
        checkpoint_dtype=str(cfg.get("dtype") or cfg.get("torch_dtype") or config.get("dtype")
                             or config.get("torch_dtype") or "bfloat16").replace("torch.", ""),
        quantization_config=config.get("quantization_config") or cfg.get("quantization_config"),
    )


def spec_for(config) -> ModelSpec:
    """The spec of the configured model. It only knows of a layer that drafts tokens if that layer is to be used."""
    spec = load_spec(config.model)
    if not config.speculative_tokens:
        return replace(spec, mtp=False)
    if not spec.mtp:
        raise UnsupportedModelError("--speculative-tokens needs a model with a layer for multi-token prediction that this "
                                    "engine knows (Qwen4 with experts)")
    return spec


def load_spec(model_dir: str) -> ModelSpec:
    spec = build_spec(load_config(model_dir))
    generation = os.path.join(model_dir, "generation_config.json")
    if os.path.isfile(generation):
        with open(generation, encoding="utf-8") as handle:
            eos = _token_ids(json.load(handle).get("eos_token_id"))
        if eos:
            merged = tuple(dict.fromkeys(spec.eos_token_ids + eos))
            spec = ModelSpec(**{**spec.__dict__, "eos_token_ids": merged})
    return spec
