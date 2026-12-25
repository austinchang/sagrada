"""Small random checkpoints in the HuggingFace layout, for checks that must not depend on a download.

The text such a model produces is meaningless, but it is fully determined by the weights: any two correct
implementations must agree on it.
"""
from __future__ import annotations

import json
import os

import torch
from safetensors.torch import save_file

from sagrada.model.spec import MXFP4_GROUP, build_spec
from sagrada.ngrams import NgramHash

FAMILIES = ("dense", "moe", "hybrid", "qwen4", "gpt-oss", "glm-5")
VOCAB = 1000


def _config(family: str) -> dict:
    config = {
        "vocab_size": VOCAB, "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 32, "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-6, "hidden_act": "silu", "attention_bias": False, "tie_word_embeddings": False,
        "eos_token_id": 2, "torch_dtype": "bfloat16",
    }
    experts = {"moe_intermediate_size": 128, "num_experts": 16, "num_experts_per_tok": 4}
    if family == "dense":
        return {**config, "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}
    if family == "moe":
        return {**config, **experts, "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
                "decoder_sparse_step": 1, "norm_topk_prob": True, "mlp_only_layers": [],
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}
    if family == "hybrid":
        return {**config, **experts, "architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe_text",
                "shared_expert_intermediate_size": 128, "linear_num_key_heads": 8, "linear_num_value_heads": 16,
                "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
    if family == "qwen4":  # longer contexts than indexer_budget go through the sparse attention
        return {**_config("hybrid"), "architectures": ["Qwen4MoeForCausalLM"], "model_type": "qwen4_moe_text",
                "layer_types": ["linear_attention", "linear_attention", "indexed_attention", "indexed_attention"],
                "output_gate_type": "sigmoid", "hc_count": 4, "hc_lowrank": 64, "indexer_n_heads": 32,
                "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 200, "indexer_compress_ratio": 4,
                "ple_layer_ids": [2], "ple_embed_dim": 256, "ple_conv_kernel_size": 4, "ngram_size": 3,
                "heads_per_ngram": 8, "ngram_vocab_size_base": 2000, "make_ngram_vocab_size_divisible_by": 8,
                "split_ngram_parts": 4, "seed": 1234}
    if family == "gpt-oss":
        return {**config, "architectures": ["GptOssForCausalLM"], "model_type": "gpt_oss", "intermediate_size": 128,
                "num_local_experts": 16, "num_experts_per_tok": 4, "attention_bias": True, "sliding_window": 128,
                "layer_types": ["sliding_attention", "full_attention"] * 2, "swiglu_alpha": 1.702, "swiglu_limit": 7.0,
                "rope_parameters": {"rope_type": "yarn", "rope_theta": 150000.0, "factor": 2.0, "truncate": False,
                                    "original_max_position_embeddings": 4096},
                "quantization_config": {"quant_method": "mxfp4", "modules_to_not_convert": [
                    "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"]}}
    if family == "glm-5":  # longer contexts than index_topk go through the sparse attention
        return {**config, "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "head_dim": 16,
                "num_key_value_heads": 8, "moe_intermediate_size": 128, "n_routed_experts": 16, "n_shared_experts": 1,
                "num_experts_per_tok": 4, "norm_topk_prob": True, "routed_scaling_factor": 2.5, "n_group": 1,
                "topk_group": 1, "first_k_dense_replace": 1, "q_lora_rank": 128, "kv_lora_rank": 64,
                "qk_nope_head_dim": 48, "qk_rope_head_dim": 16, "v_head_dim": 64, "index_topk": 200,
                "index_head_dim": 32, "index_n_heads": 32, "indexer_types": ["full", "full", "shared", "shared"],
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}}
    raise ValueError(f"unknown family {family!r}, known: {FAMILIES}")


def write_checkpoint(directory: str, family: str, seed: int = 0) -> str:
    """Writes config and weights; returns the directory."""
    config = _config(family)
    generator = torch.Generator().manual_seed(seed)
    hidden, ffn = config["hidden_size"], config["intermediate_size"]
    heads, kv_heads, head_dim = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    qwen35 = family in ("hybrid", "qwen4")
    tensors: dict[str, torch.Tensor] = {}

    def matrix(name: str, *shape: int, scale: float = 0.08) -> None:
        tensors[f"{name}.weight"] = (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16)

    def vector(name: str, *shape: int, scale: float = 0.1) -> None:
        tensors[name] = (torch.randn(shape, generator=generator) * scale).to(torch.bfloat16)

    def packed(name: str, experts: int, rows: int, columns: int) -> None:
        """Random MXFP4 with values of a similar size as those of ``matrix``."""
        groups = columns // MXFP4_GROUP
        tensors[f"{name}_blocks"] = torch.randint(0, 256, (experts, rows, groups, MXFP4_GROUP // 2),
                                                  dtype=torch.uint8, generator=generator)
        tensors[f"{name}_scales"] = torch.randint(121, 124, (experts, rows, groups), dtype=torch.uint8,
                                                  generator=generator)

    def norm(name: str, size: int) -> None:
        # Qwen3.5 and Qwen4 store normalisation weights as an offset from one, except inside their linear attention.
        zero_centered = qwen35 and ".linear_attn." not in name
        value = torch.rand(size, generator=generator) * 0.5 + (-0.25 if zero_centered else 0.75)
        tensors[f"{name}.weight"] = value.to(torch.bfloat16)

    def gated_residual(name: str, injects: bool = True) -> None:
        streams, rank = config["hc_count"] * hidden, config["hc_lowrank"]
        norm(f"{name}.hc_norm", streams)
        matrix(f"{name}.input_mix_weight_down", rank, streams)
        matrix(f"{name}.input_mix_weight_up", streams, rank, scale=0.3)
        if injects:
            matrix(f"{name}.block_inject_weight", config["hc_count"], streams)

    def ngram_tables(name: str) -> None:
        streams, width, order = config["hc_count"] * hidden, config["ple_embed_dim"], config["ngram_size"]
        hashing = NgramHash.create(build_spec(config).ngrams, VOCAB, 0)
        heads = len(hashing.sizes)
        rows = -(-sum(hashing.sizes) // config["make_ngram_vocab_size_divisible_by"]) * config[
            "make_ngram_vocab_size_divisible_by"]
        table, parts = f"{name}.ple_embedding", config["split_ngram_parts"]
        for index in range(parts):
            matrix(f"{table}.ngram_embedding.shard_{index}", rows // parts, width // heads, scale=1.0)
        tensors[f"{table}.layer_multipliers"] = torch.tensor(hashing.multipliers)
        tensors[f"{table}.ngram_heads_vocab_sizes"] = torch.tensor(hashing.sizes)
        tensors[f"{table}.ngram_heads_offsets"] = torch.tensor([sum(hashing.sizes[:head]) for head in range(heads)])
        matrix(f"{name}.key_proj", streams, width)
        matrix(f"{name}.value_proj", hidden, width)
        matrix(f"{name}.conv1d", streams, 1, config["ple_conv_kernel_size"], scale=0.3)
        for part in ("key", "query", "conv"):
            norm(f"{name}.norm_{part}", streams)
        assert rows % parts == 0 and order == 3

    def feed_forward(name: str, width: int) -> None:
        matrix(f"{name}.gate_proj", width, hidden)
        matrix(f"{name}.up_proj", width, hidden)
        matrix(f"{name}.down_proj", hidden, width)

    matrix("model.embed_tokens", VOCAB, hidden, scale=0.5)
    matrix("lm_head", VOCAB, hidden, scale=0.25)
    if family == "qwen4":
        gated_residual("model.hyper_connection_mixer", injects=False)
    else:
        norm("model.norm", hidden)
    for index in range(config["num_hidden_layers"]):
        layer = f"model.layers.{index}"
        if family == "qwen4":
            gated_residual(f"{layer}.attn_hyper_connection")
            gated_residual(f"{layer}.mlp_hyper_connection")
            if index + 1 in config["ple_layer_ids"]:
                ngram_tables(f"{layer}.ple")
        else:
            norm(f"{layer}.input_layernorm", hidden)
            norm(f"{layer}.post_attention_layernorm", hidden)
        if qwen35 and config["layer_types"][index] == "linear_attention":
            net = f"{layer}.linear_attn"
            value_heads = config["linear_num_value_heads"]
            keys = config["linear_num_key_heads"] * config["linear_key_head_dim"]
            values = value_heads * config["linear_value_head_dim"]
            matrix(f"{net}.in_proj_qkv", 2 * keys + values, hidden)
            matrix(f"{net}.in_proj_z", values, hidden)
            matrix(f"{net}.in_proj_a", value_heads, hidden)
            matrix(f"{net}.in_proj_b", value_heads, hidden)
            matrix(f"{net}.out_proj", hidden, values)
            matrix(f"{net}.conv1d", 2 * keys + values, 1, config["linear_conv_kernel_dim"], scale=0.3)
            norm(f"{net}.norm", config["linear_value_head_dim"])
            tensors[f"{net}.A_log"] = torch.linspace(0.05, 4.0, value_heads).log().to(torch.bfloat16)
            tensors[f"{net}.dt_bias"] = torch.randn(value_heads, generator=generator).to(torch.bfloat16)
        elif family == "glm-5":
            attention, index_name = f"{layer}.self_attn", f"{layer}.self_attn.indexer"
            query_rank, kv_rank = config["q_lora_rank"], config["kv_lora_rank"]
            plain, rope, value = config["qk_nope_head_dim"], config["qk_rope_head_dim"], config["v_head_dim"]
            matrix(f"{attention}.q_a_proj", query_rank, hidden)
            norm(f"{attention}.q_a_layernorm", query_rank)
            matrix(f"{attention}.q_b_proj", heads * (plain + rope), query_rank)
            matrix(f"{attention}.kv_a_proj_with_mqa", kv_rank + rope, hidden)
            norm(f"{attention}.kv_a_layernorm", kv_rank)
            matrix(f"{attention}.kv_b_proj", heads * (plain + value), kv_rank)
            matrix(f"{attention}.o_proj", hidden, heads * value)
            if config["indexer_types"][index] == "full":
                index_heads, index_dim = config["index_n_heads"], config["index_head_dim"]
                matrix(f"{index_name}.wq_b", index_heads * index_dim, query_rank)
                matrix(f"{index_name}.wk", index_dim, hidden)
                norm(f"{index_name}.k_norm", index_dim)
                vector(f"{index_name}.k_norm.bias", index_dim)
                matrix(f"{index_name}.weights_proj", index_heads, hidden)
        else:
            attention = f"{layer}.self_attn"
            matrix(f"{attention}.q_proj", heads * head_dim * (2 if qwen35 else 1), hidden)
            matrix(f"{attention}.k_proj", kv_heads * head_dim, hidden)
            matrix(f"{attention}.v_proj", kv_heads * head_dim, hidden)
            matrix(f"{attention}.o_proj", hidden, heads * head_dim)
            if family == "gpt-oss":
                vector(f"{attention}.sinks", heads, scale=1.0)
                for name, size in (("q", heads * head_dim), ("k", kv_heads * head_dim), ("v", kv_heads * head_dim),
                                   ("o", hidden)):
                    vector(f"{attention}.{name}_proj.bias", size)
            else:
                norm(f"{attention}.q_norm", head_dim)
                norm(f"{attention}.k_norm", head_dim)
            if family == "qwen4":
                index_heads, index_dim = config["indexer_n_heads"], config["indexer_head_dim"]
                matrix(f"{attention}.indexer.index_qk_proj", (index_heads + 1) * index_dim, hidden)
                norm(f"{attention}.indexer.q_layernorm", index_dim)
                norm(f"{attention}.indexer.k_layernorm", index_dim)
        if family == "dense" or index < config.get("first_k_dense_replace", 0):
            feed_forward(f"{layer}.mlp", ffn)
            continue
        if family == "gpt-oss":
            experts = config["num_local_experts"]
            matrix(f"{layer}.mlp.router", experts, hidden, scale=0.2)
            vector(f"{layer}.mlp.router.bias", experts)
            packed(f"{layer}.mlp.experts.gate_up_proj", experts, 2 * ffn, hidden)
            packed(f"{layer}.mlp.experts.down_proj", experts, hidden, ffn)
            vector(f"{layer}.mlp.experts.gate_up_proj_bias", experts, 2 * ffn)
            vector(f"{layer}.mlp.experts.down_proj_bias", experts, hidden)
            continue
        # Decisive enough that the last selected expert has little weight, so it hardly matters if rounding swaps it.
        experts = config.get("num_experts") or config["n_routed_experts"]
        matrix(f"{layer}.mlp.gate", experts, hidden, scale=0.2)
        for expert in range(experts):
            feed_forward(f"{layer}.mlp.experts.{expert}", config["moe_intermediate_size"])
        if family == "glm-5":
            vector(f"{layer}.mlp.gate.e_score_correction_bias", experts)
            feed_forward(f"{layer}.mlp.shared_experts", config["moe_intermediate_size"])
        if qwen35:
            feed_forward(f"{layer}.mlp.shared_expert", config["shared_expert_intermediate_size"])
            matrix(f"{layer}.mlp.shared_expert_gate", 1, hidden)

    os.makedirs(directory, exist_ok=True)
    save_file(tensors, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    return directory
