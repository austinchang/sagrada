"""Tiny random models and small drivers shared by the tests.

The reference for every numerical test is the HuggingFace implementation of the same architecture.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import io
import json
import os
import tempfile

import numpy as np
import torch

from sagrada.config import EngineConfig
from sagrada.core.engine import Engine
from sagrada.core.params import SamplingParams
from sagrada.core.sequence import EngineRequest

VOCAB = 199
RECIPE = 2  # part of the directory name; to be raised when the models below are made in another way
_BASE = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8,
             num_key_value_heads=4, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, pad_token_id=0,
             tie_word_embeddings=False)
_HYBRID = {**_BASE, "num_hidden_layers": 4, "head_dim": 16, "linear_num_key_heads": 4, "linear_num_value_heads": 8,
           "linear_key_head_dim": 8, "linear_value_head_dim": 8,
           "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25}}
# Prompts of more than 40 tokens use the sparse attention. As for GLM-5 below, it takes many index heads to avoid scores
# of exactly zero. There are two layers with n-gram tables; the end-of-text token starts a new text for them.
_QWEN4 = {**_HYBRID, "num_hidden_layers": 6, "hc_count": 4, "hc_lowrank": 24, "indexer_n_heads": 24,
          "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 40, "indexer_compress_ratio": 4,
          "output_gate_type": "sigmoid", "layer_types": ["linear_attention", "linear_attention", "full_attention"] * 2,
          "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}}
_QWEN4_MOE = {**_QWEN4, "moe_intermediate_size": 48, "num_experts": 6, "num_experts_per_tok": 2,
              "shared_expert_intermediate_size": 32, "ple_layer_ids": [2, 4], "ple_embed_dim": 48, "ngram_size": 3,
              "heads_per_ngram": 4, "ngram_vocab_size_base": 50, "make_ngram_vocab_size_divisible_by": 8,
              "split_ngram_parts": 4}
IMAGE, VIDEO, IMAGE_START, IMAGE_END = 190, 191, 192, 193  # tokens
_EYES = dict(depth=4, hidden_size=48, intermediate_size=80, num_heads=4, patch_size=8, spatial_merge_size=2,
             num_position_embeddings=36, out_hidden_size=64)
_SEEING = dict(image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=IMAGE_START,
               vision_end_token_id=IMAGE_END, tie_word_embeddings=False)
# A picture has 16 x 16 pixels per token.
_PIXELS = {"size": {"shortest_edge": 512, "longest_edge": 65536}, "patch_size": 8, "temporal_patch_size": 2,
           "merge_size": 2, "image_mean": [0.5, 0.45, 0.4], "image_std": [0.5, 0.25, 0.3]}


def _classes(name: str):
    import transformers as t
    def family(name: str):  # not every version of transformers has them all
        try:
            return importlib.import_module(f"transformers.models.{name}")
        except ModuleNotFoundError:
            return None

    qwen3_5, qwen3_5_moe, qwen3_vl, qwen3_vl_moe, qwen4, qwen4_exp, qwen4_moe = map(family, (
        "qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe", "qwen4", "qwen4_exp", "qwen4_moe"))

    llama3 = {"rope_type": "llama3", "rope_theta": 10000.0, "factor": 8.0, "low_freq_factor": 1.0,
              "high_freq_factor": 4.0, "original_max_position_embeddings": 64}
    yarn = {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 128}
    linear = {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0}
    moe = dict(moe_intermediate_size=48, num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1)
    planes = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2], "mrope_interleaved": True}
    text = {**_BASE, "num_hidden_layers": 4, "head_dim": 16, "rope_parameters": planes}
    hybrid = {**_HYBRID, "rope_parameters": {**planes, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.5}}
    deep = {**_EYES, "deepstack_visual_indexes": [0, 2]}
    return {
        "llama": lambda: t.LlamaForCausalLM(t.LlamaConfig(**_BASE)),
        "llama_bias": lambda: t.LlamaForCausalLM(t.LlamaConfig(**_BASE, attention_bias=True, mlp_bias=True)),
        "llama_rope3": lambda: t.LlamaForCausalLM(t.LlamaConfig(**_BASE, rope_parameters=llama3)),
        "llama_yarn": lambda: t.LlamaForCausalLM(t.LlamaConfig(**_BASE, rope_parameters=yarn)),
        "llama_linear": lambda: t.LlamaForCausalLM(t.LlamaConfig(**_BASE, rope_parameters=linear)),
        "llama_tied": lambda: t.LlamaForCausalLM(t.LlamaConfig(**{**_BASE, "tie_word_embeddings": True})),
        "mistral": lambda: t.MistralForCausalLM(t.MistralConfig(**_BASE, sliding_window=None)),
        "mistral_window": lambda: t.MistralForCausalLM(t.MistralConfig(**_BASE, sliding_window=24)),
        "qwen2": lambda: t.Qwen2ForCausalLM(t.Qwen2Config(**_BASE)),
        "qwen2_window": lambda: t.Qwen2ForCausalLM(
            t.Qwen2Config(**_BASE, use_sliding_window=True, sliding_window=24, max_window_layers=1)),
        "qwen3": lambda: t.Qwen3ForCausalLM(t.Qwen3Config(**_BASE, head_dim=16)),
        "qwen3_moe": lambda: t.Qwen3MoeForCausalLM(t.Qwen3MoeConfig(**_BASE, head_dim=16, norm_topk_prob=True, **moe)),
        "qwen3_moe_mixed": lambda: t.Qwen3MoeForCausalLM(
            t.Qwen3MoeConfig(**_BASE, head_dim=16, norm_topk_prob=False, mlp_only_layers=[1], **moe)),
        "gpt_oss": lambda: t.GptOssForCausalLM(t.GptOssConfig(
            **{**_BASE, "num_hidden_layers": 4, "intermediate_size": 96}, head_dim=16, num_local_experts=6,
            num_experts_per_tok=3, sliding_window=24, attention_bias=True)),
        # Prompts longer than index_topk use the sparse attention. Keys and values have different sizes. With only a few
        # index heads many tokens have a score of exactly zero, and which of those are taken is anyone's guess. The same
        # goes for the padding token, whose embedding is zero.
        "glm5": lambda: t.GlmMoeDsaForCausalLM(t.GlmMoeDsaConfig(
            **{**_BASE, "num_hidden_layers": 6, "num_key_value_heads": 8, "pad_token_id": None},
            moe_intermediate_size=48, n_shared_experts=1, n_routed_experts=6, num_experts_per_tok=2,
            routed_scaling_factor=2.5, first_k_dense_replace=1, q_lora_rank=48, kv_lora_rank=32, qk_rope_head_dim=8,
            qk_nope_head_dim=12, v_head_dim=16, index_topk=40, index_head_dim=16, index_n_heads=24,
            indexer_types=["full", "full", "shared", "shared", "full", "shared"])),
        "qwen3_5": lambda: qwen3_5.Qwen3_5ForCausalLM(qwen3_5.Qwen3_5TextConfig(**_HYBRID)),
        "qwen3_5_moe": lambda: qwen3_5_moe.Qwen3_5MoeForCausalLM(
            qwen3_5_moe.Qwen3_5MoeTextConfig(**_HYBRID, moe_intermediate_size=48, num_experts=6,
                                             num_experts_per_tok=2, shared_expert_intermediate_size=32)),
        "qwen4": lambda: qwen4.Qwen4ForCausalLM(qwen4.Qwen4TextConfig(**_QWEN4)),
        "qwen4_moe": lambda: qwen4_moe.Qwen4MoeForCausalLM(qwen4_moe.Qwen4MoeTextConfig(**_QWEN4_MOE)),
        "qwen4_exp": lambda: qwen4_exp.Qwen4ExpForCausalLM(qwen4_exp.Qwen4ExpTextConfig(
            **{**_QWEN4_MOE, "ple_layer_ids": [1], "output_gate_type": None, "norm_topk_prob": False})),
        "qwen3_vl": lambda: qwen3_vl.Qwen3VLForConditionalGeneration(
            qwen3_vl.Qwen3VLConfig(text_config=text, vision_config=deep, **_SEEING)),
        "qwen3_vl_moe": lambda: qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration(
            qwen3_vl_moe.Qwen3VLMoeConfig(text_config={**text, **moe}, vision_config=deep, **_SEEING)),
        "qwen3_5_vl": lambda: qwen3_5.Qwen3_5ForConditionalGeneration(
            qwen3_5.Qwen3_5Config(text_config=hybrid, vision_config=_EYES, **_SEEING)),
        "qwen3_5_moe_vl": lambda: qwen3_5_moe.Qwen3_5MoeForConditionalGeneration(qwen3_5_moe.Qwen3_5MoeConfig(
            text_config={**hybrid, "moe_intermediate_size": 48, "num_experts": 6, "num_experts_per_tok": 2,
                         "shared_expert_intermediate_size": 32}, vision_config=_EYES, **_SEEING)),
        "qwen4_moe_vl": lambda: qwen4_moe.Qwen4MoeForConditionalGeneration(qwen4_moe.Qwen4MoeConfig(
            text_config={**_QWEN4_MOE, "rope_parameters": hybrid["rope_parameters"]}, vision_config=_EYES, **_SEEING)),
    }[name]


MODELS = ("llama", "llama_bias", "llama_rope3", "llama_yarn", "llama_linear", "llama_tied", "mistral",
          "mistral_window", "qwen2", "qwen2_window", "qwen3", "qwen3_moe", "qwen3_moe_mixed", "gpt_oss", "glm5",
          "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe", "qwen4_exp")
SEEING_MODELS = ("qwen3_vl", "qwen3_vl_moe", "qwen3_5_vl", "qwen3_5_moe_vl", "qwen4_moe_vl")


@functools.lru_cache(maxsize=None)
def model_dir(name: str) -> str:
    """Creates the model once per test process and returns its checkpoint directory."""
    root = os.path.join(tempfile.gettempdir(), "sagrada-tiny-models")
    path = os.path.join(root, f"{name}-{RECIPE}")
    if not os.path.isfile(os.path.join(path, "done")):
        torch.manual_seed(sum(map(ord, name)))
        model = _classes(name)().float().eval()
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                if parameter.dim() >= 2:  # larger weights give clearly separated logits
                    parameter.mul_(4.0)
                elif key.endswith("A_log"):
                    parameter.copy_(torch.log(torch.linspace(0.05, 4.0, parameter.numel())))
                elif key.endswith((".bias", "_bias", "sinks")):  # zero in a new model, and then nobody would miss them
                    parameter.normal_(std=0.5)
            for key, buffer in model.named_buffers():
                if key.endswith("e_score_correction_bias"):
                    buffer.normal_(std=0.3)
        model.save_pretrained(path)
        if name in SEEING_MODELS:
            with open(os.path.join(path, "preprocessor_config.json"), "w", encoding="ascii") as handle:
                json.dump(_PIXELS, handle)
        with open(os.path.join(path, "done"), "w", encoding="ascii") as handle:
            handle.write("ok")
    return path


@functools.lru_cache(maxsize=None)
def reference(name: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    kind = AutoModelForImageTextToText if name in SEEING_MODELS else AutoModelForCausalLM
    return kind.from_pretrained(model_dir(name), dtype=torch.float32, attn_implementation="eager").eval()


def prompt(length: int, seed: int = 0) -> list[int]:
    generator = torch.Generator().manual_seed(seed * 1000 + length)
    return torch.randint(3, VOCAB, (length,), generator=generator).tolist()


def config(name: str, **overrides) -> EngineConfig:
    defaults = dict(model=model_dir(name), device="cpu", exec_mode="eager", max_model_len=512, max_num_seqs=8,
                    max_num_batched_tokens=64, block_size=16, num_kv_blocks=300)
    return EngineConfig(**{**defaults, **overrides}).validate()


def params(**overrides) -> SamplingParams:
    return SamplingParams(**{**dict(max_tokens=16, temperature=0.0, ignore_eos=True), **overrides}).validate()


def run(engine: Engine, requests: dict[str, tuple[list[int], SamplingParams]], *, seeds: dict[str, int] | None = None,
        eos: tuple[int, ...] = (), stagger: int = 0, images: dict[str, list] | None = None) -> dict[str, list]:
    """Runs requests to completion and returns their token events. ``stagger``: steps between two arrivals."""
    events: dict[str, list] = {key: [] for key in requests}
    queue = list(requests.items())
    steps = 0
    while queue or engine.has_work:
        while queue and (stagger == 0 or steps % stagger == 0 or not engine.has_work):
            key, (tokens, sampling) = queue.pop(0)
            engine.add_request(EngineRequest(key, tokens, sampling, (seeds or {}).get(key, 0), eos,
                                             images=(images or {}).get(key, [])))
            if stagger:
                break
        for event in engine.step():
            events[event.request_id].append(event)
        steps += 1
        assert steps < 100_000, "the engine does not make progress"
    engine.pool.check()
    assert engine.pool.num_free == engine.pool.num_usable, "KV blocks leaked"
    return events


def tokens_of(events: list) -> list[int]:
    return [event.token for event in events]


@contextlib.contextmanager
def undecided_from(name: str):
    """For Qwen4: the first position at which its index has two groups on either side of the limit whose scores differ by
    less than a rounding error. What comes after depends on which of them is taken, and either is right."""
    first = [10**9]
    if not name.startswith("qwen4"):
        yield first
        return
    family = name.removesuffix("_vl")
    module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    select = module.select_compression_indices

    def watch(scores, mask, budget, group_size, **options):
        wanted = budget // group_size
        for query in range(scores.shape[1]):
            known = scores[0, query, :(query + 1) // group_size].sort(descending=True).values
            if len(known) > wanted and known[wanted - 1] - known[wanted] < 1e-5 * known[0]:
                first[0] = min(first[0], query)
                break
        return select(scores, mask, budget, group_size, **options)

    module.select_compression_indices = watch
    try:
        yield first
    finally:
        module.select_compression_indices = select


@torch.no_grad()
def reference_logprobs(name: str, tokens: list[int]) -> torch.Tensor:
    """Log-probabilities after every token; NaN where the reference could just as well have others."""
    with undecided_from(name) as first:
        logprobs = torch.log_softmax(reference(name)(torch.tensor([tokens])).logits[0].float(), dim=-1)
    logprobs[first[0]:] = float("nan")
    return logprobs


def assert_matches_reference(name: str, prompt_ids: list[int], events: list, tolerance: float = 2e-3,
                             files: list[bytes] | None = None) -> None:
    """Every generated token must be the reference's greedy choice, with the same log-probabilities."""
    if files and IMAGE in tokens_of(events):
        events = events[:tokens_of(events).index(IMAGE) + 1]  # the reference looks for a picture behind it
    tokens = prompt_ids + tokens_of(events)[:-1]
    logprobs = reference_with_pictures(name, tokens, files) if files else reference_logprobs(name, tokens)
    logprobs = logprobs[len(prompt_ids) - 1:]
    for index, event in enumerate(events):
        row = logprobs[index]
        if row[0].isnan():
            break
        best = float(row.max())
        assert float(row[event.token]) >= best - tolerance, f"token {index}: {event.token} is not the greedy choice"
        if event.logprobs is not None:
            for token, value in event.logprobs.top:
                assert abs(float(row[token]) - value) <= tolerance, (
                    f"token {index}: logprob of {token} is {value}, reference {float(row[token])}")


# --- pictures ------------------------------------------------------------------------------------------------------


def picture(width: int, height: int, seed: int = 0, form: str = "PNG") -> bytes:
    """An image file with soft shapes, so that a change of size does not turn it into noise."""
    from PIL import Image
    random = np.random.default_rng(seed)
    small = Image.fromarray(random.integers(0, 256, (5, 5, 3), dtype=np.uint8))
    file = io.BytesIO()
    small.resize((width, height), Image.Resampling.BICUBIC).save(file, form)
    return file.getvalue()


def with_pictures(name: str, parts: list, **limits) -> tuple[list[int], list]:
    """Prompt from pieces: a number stands for so many tokens of text, bytes for an image file."""
    from sagrada.images import ImageProcessor
    from sagrada.model.spec import load_spec
    processor = ImageProcessor(model_dir(name), load_spec(model_dir(name)).vision, 256, **limits)
    tokens, images = [], []
    for index, part in enumerate(parts):
        if isinstance(part, int):
            tokens += [token if token < IMAGE else token - 100 for token in prompt(part, seed=index + 1)]
            continue
        image = processor.prepare(part)
        image.start = len(tokens) + 1
        tokens += [IMAGE_START, *[IMAGE] * image.tokens, IMAGE_END]
        images.append(image)
    return tokens, images


@torch.no_grad()
def reference_with_pictures(name: str, tokens: list[int], files: list[bytes]) -> torch.Tensor:
    """Log-probabilities of the reference, which also reads the image files in its own way."""
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    processor = Qwen2VLImageProcessorPil(**_PIXELS)
    inputs = processor(images=[Image.open(io.BytesIO(file)).convert("RGB") for file in files], return_tensors="pt")
    ids = torch.tensor([tokens])
    with undecided_from(name) as first:
        result = reference(name)(input_ids=ids, mm_token_type_ids=(ids == IMAGE).int(), **inputs)
    logprobs = torch.log_softmax(result.logits[0].float(), dim=-1)
    logprobs[first[0]:] = float("nan")
    return logprobs
