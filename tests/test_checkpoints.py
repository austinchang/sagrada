"""The forms in which the same weights can arrive: sharded, inside a multimodal model, or in FP8."""
import json
import os
import shutil

import pytest
import torch
from helpers import MODELS, assert_matches_reference, config, model_dir, params, prompt, reference, run, tokens_of
from safetensors.torch import load_file, save_file

from sagrada.config import EngineConfig
from sagrada.core.engine import Engine
from sagrada.model.checkpoint import Checkpoint, CheckpointError
from sagrada.model.layers import Linear
from sagrada.model.spec import UnsupportedModelError, load_spec
from sagrada.model.weights import weight_bytes
from sagrada.tools.synthetic import VOCAB, write_checkpoint

REQUESTS = {str(n): (prompt(n), params(max_tokens=10, logprobs=5)) for n in (3, 40, 90)}


def copy_of(name: str, target) -> tuple[str, dict[str, torch.Tensor], dict]:
    """A new directory with the config, and the tensors to write into it."""
    os.makedirs(target)
    shutil.copy(os.path.join(model_dir(name), "config.json"), target)
    with open(os.path.join(target, "config.json"), encoding="utf-8") as handle:
        return str(target), load_file(os.path.join(model_dir(name), "model.safetensors")), json.load(handle)


def write_config(path: str, values: dict) -> None:
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(values, handle)


def shards(path: str, tensors: dict[str, torch.Tensor], count: int) -> None:
    names = sorted(tensors)
    where = {}
    for index in range(count):
        file = f"model-{index + 1:05d}-of-{count:05d}.safetensors"
        part = names[index::count]
        save_file({name: tensors[name].contiguous().clone() for name in part}, os.path.join(path, file))
        where.update({name: file for name in part})
    with open(os.path.join(path, "model.safetensors.index.json"), "w", encoding="utf-8") as handle:
        json.dump({"metadata": {}, "weight_map": where}, handle)


def test_sharded_checkpoint(tmp_path):
    path, tensors, _ = copy_of("llama", tmp_path / "sharded")
    shards(path, tensors, 12)  # more files than are kept open at a time
    events = run(Engine(config("llama", model=path)), REQUESTS)
    for key, (tokens, _) in REQUESTS.items():
        assert_matches_reference("llama", tokens, events[key])
    os.remove(os.path.join(path, "model-00003-of-00012.safetensors"))
    with pytest.raises(CheckpointError, match="1 weight file"):
        Engine(config("llama", model=path))


def test_text_part_of_a_multimodal_checkpoint(tmp_path):
    path, tensors, values = copy_of("qwen3_5", tmp_path / "multimodal")
    renamed = {name.replace("model.", "model.language_model.", 1): value for name, value in tensors.items()}
    renamed["model.visual.patch_embed.weight"] = torch.zeros(4, 4)
    save_file(renamed, os.path.join(path, "model.safetensors"))
    write_config(path, {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
                        "text_config": values, "vision_config": {}, "tie_word_embeddings": False})
    engine = Engine(config("qwen3_5", model=path))
    assert engine.spec.vision is None
    events = run(engine, REQUESTS)
    for key, (tokens, _) in REQUESTS.items():
        assert_matches_reference("qwen3_5", tokens, events[key])


def test_experts_stored_as_one_tensor(tmp_path):
    path, tensors, _ = copy_of("qwen3_5_moe", tmp_path / "stacked")
    for layer in range(4):
        base = f"model.layers.{layer}.mlp.experts"
        parts = {kind: torch.stack([tensors.pop(f"{base}.{e}.{kind}.weight") for e in range(6)])
                 for kind in ("gate_proj", "up_proj", "down_proj")}
        tensors[f"{base}.gate_up_proj"] = torch.cat((parts["gate_proj"], parts["up_proj"]), dim=1)
        tensors[f"{base}.down_proj"] = parts["down_proj"]
    save_file(tensors, os.path.join(path, "model.safetensors"))
    for cards in (1, 2):
        engine = Engine(config("qwen3_5_moe", model=path, tensor_parallel_size=cards))
        events = run(engine, REQUESTS)
        engine.close()
        for key, (tokens, _) in REQUESTS.items():
            assert_matches_reference("qwen3_5_moe", tokens, events[key])


def check_weight_bytes(engine: Engine) -> None:
    """The size announced before loading against what is then really there."""
    runner = engine.executor.runner
    # The matrices of all experts of a layer are there once more as one tensor, which shares their memory.
    parts = {name: p for name, p in runner.model.named_parameters() if ".all_" not in name}
    real = sum(p.numel() * p.element_size() for p in parts.values())
    told = weight_bytes(Checkpoint(engine.config.model), engine.spec, 1, runner.dtype, engine.config.quantization)
    # The scales of FP8 are left out. In models this small they count.
    assert told == pytest.approx(real, rel=0.1 if engine.spec.precision(engine.config.quantization) == "fp8" else 0.03)


@pytest.mark.parametrize("name", MODELS)
def test_weight_memory_is_known_beforehand(name):
    check_weight_bytes(Engine(config(name)))
    if name in ("qwen3", "qwen3_5_moe"):
        check_weight_bytes(Engine(config(name, quantization="fp8", dtype="bfloat16")))


# --- FP8 -------------------------------------------------------------------------------------------------------------

MAX = float(torch.finfo(torch.float8_e4m3fn).max)
CHANNEL = {"quant_method": "compressed-tensors", "format": "float-quantized", "ignore": ["lm_head"]}
BLOCK = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}


def to_fp8(tensors: dict[str, torch.Tensor], blockwise: bool, keep: str = "layers.1.") -> tuple[dict, dict]:
    """Quantises every projection except those of one layer. Returns the FP8 tensors and what they stand for."""
    stored, meaning = {}, {}
    for name, value in tensors.items():
        value = value.float()
        if not name.endswith("_proj.weight") or keep in name:
            stored[name], meaning[name] = value, value
            continue
        if blockwise:
            rows, cols = value.shape
            scale = torch.stack([torch.stack([block.abs().amax() / MAX for block in band.split(128, dim=1)])
                                 for band in value.split(128, dim=0)])
            spread = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
            stored[name + "_scale_inv"] = scale
        else:
            spread = value.abs().amax(dim=1, keepdim=True) / MAX
            stored[name + "_scale"] = spread
        stored[name] = (value / spread).to(torch.float8_e4m3fn)
        meaning[name] = stored[name].float() * spread
    return stored, meaning


@pytest.mark.parametrize("quantization,blockwise,cards", [
    (CHANNEL, False, 1), (CHANNEL, False, 2), (BLOCK, True, 1), (BLOCK, True, 2)])
def test_fp8_checkpoint_means_the_right_numbers(tmp_path, quantization, blockwise, cards):
    """Loaded as fp32 it must behave exactly like a model with the unpacked weights."""
    from transformers import AutoModelForCausalLM
    source = write_checkpoint(str(tmp_path / "bf16"), "dense")
    stored, meaning = to_fp8(load_file(os.path.join(source, "model.safetensors")), blockwise)
    path = str(tmp_path / "fp8")
    shutil.copytree(source, path)
    save_file(stored, os.path.join(path, "model.safetensors"))
    with open(os.path.join(source, "config.json"), encoding="utf-8") as handle:
        write_config(path, {**json.load(handle), "quantization_config": quantization})

    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    model.load_state_dict(meaning)
    engine = Engine(EngineConfig(model=path, device="cpu", exec_mode="eager", max_model_len=256, block_size=16,
                                 num_kv_blocks=60, max_num_batched_tokens=64, quantization="none",
                                 tensor_parallel_size=cards))
    tokens = [3 + i * 37 % (VOCAB - 3) for i in range(70)]
    generated = tokens_of(run(engine, {"a": (tokens, params(max_tokens=12))})["a"])
    engine.close()
    with torch.no_grad():
        logits = model(torch.tensor([tokens + generated])).logits[0, len(tokens) - 1:-1]
    assert all(float(row.max() - row[t]) < 5e-3 for row, t in zip(logits, generated))


def test_fp8_checkpoint_runs_in_fp8_by_default(tmp_path):
    source = write_checkpoint(str(tmp_path / "bf16"), "dense")
    stored, _ = to_fp8(load_file(os.path.join(source, "model.safetensors")), False)
    path = str(tmp_path / "fp8")
    shutil.copytree(source, path)
    save_file(stored, os.path.join(path, "model.safetensors"))
    with open(os.path.join(source, "config.json"), encoding="utf-8") as handle:
        write_config(path, {**json.load(handle), "quantization_config": CHANNEL})

    def precision(quantization: str) -> list[set[bool]]:
        engine = Engine(EngineConfig(model=path, device="cpu", exec_mode="eager", max_model_len=256, block_size=16,
                                     num_kv_blocks=60, max_num_batched_tokens=64, quantization=quantization))
        layers = engine.executor.runner.model.layers
        found = [{m.fp8 for m in layer.modules() if isinstance(m, Linear)} for layer in layers]
        if quantization == "auto":  # packing the weights again must not change a single one of them
            weight = layers[0].mlp.gate_proj.weight
            assert torch.equal(weight.view(torch.uint8), stored["model.layers.0.mlp.gate_proj.weight"].view(torch.uint8))
        return found

    assert precision("auto") == [{True}, {False}, {True}, {True}]  # layer 1 was left alone by whoever quantised it
    assert precision("none") == [{False}] * 4 and precision("fp8") == [{True}] * 4


def test_other_quantisation_is_refused(tmp_path):
    path, tensors, values = copy_of("llama", tmp_path / "awq")
    save_file(tensors, os.path.join(path, "model.safetensors"))
    write_config(path, {**values, "quantization_config": {"quant_method": "awq", "bits": 4}})
    with pytest.raises(UnsupportedModelError, match="awq"):
        Engine(config("llama", model=path))
    write_config(path, {**values, "architectures": ["GemmaForCausalLM"]})
    with pytest.raises(UnsupportedModelError, match="GemmaForCausalLM.*Supported"):
        load_spec(path)


def test_reference_models_are_not_modified():
    """The tests above work on copies; the shared models must still be what the other tests expect."""
    assert reference("llama").config.architectures == ["LlamaForCausalLM"]


# --- MXFP4 (GPT-OSS) ---------------------------------------------------------------------------------------------------


def to_mxfp4(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rounds groups of 32 neighbours to 4-bit floats with a common exponent, stored like the published checkpoints."""
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = torch.cat((values, -values))
    groups = matrix.unflatten(-1, (-1, 32))
    exponent = torch.ceil(torch.log2(groups.abs().amax(dim=-1) / 6.0))
    codes = (groups.unsqueeze(-1) / torch.exp2(exponent)[..., None, None] - values).abs().argmin(dim=-1)
    return (codes[..., 0::2] + 16 * codes[..., 1::2]).to(torch.uint8), (exponent + 127).to(torch.uint8)


@pytest.fixture(scope="module")
def packed_gpt_oss(tmp_path_factory):
    """GPT-OSS as it is published, and HuggingFace's model with what the packed weights stand for."""
    from transformers import AutoModelForCausalLM
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    path, tensors, values = copy_of("gpt_oss", tmp_path_factory.mktemp("gpt-oss") / "packed")
    meaning = dict(tensors)
    for name in [name for name in tensors if name.endswith(("experts.gate_up_proj", "experts.down_proj"))]:
        original = tensors.pop(name).float()
        blocks, scales = to_mxfp4(original.transpose(1, 2))
        tensors[f"{name}_blocks"], tensors[f"{name}_scales"] = blocks, scales
        meaning[name] = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32).reshape(original.shape)
        assert 0 < float((meaning[name] - original).abs().max()) < 0.3 * float(original.abs().max())
    save_file(tensors, os.path.join(path, "model.safetensors"))
    write_config(path, {**values, "quantization_config": {"quant_method": "mxfp4",
                                                          "modules_to_not_convert": ["model.layers.*.mlp.router"]}})
    model = AutoModelForCausalLM.from_pretrained(model_dir("gpt_oss"), dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    model.load_state_dict(meaning)
    return path, model


@pytest.mark.parametrize("quantization,cards", [("auto", 1), ("auto", 2), ("mxfp4", 1), ("mxfp4", 2)])
def test_mxfp4_checkpoint(packed_gpt_oss, quantization, cards):
    """Unpacked while loading or kept in 4 bits, on one card or split unevenly (three groups over two cards)."""
    path, model = packed_gpt_oss
    engine = Engine(config("gpt_oss", model=path, quantization=quantization, tensor_parallel_size=cards))
    events = run(engine, REQUESTS)
    if cards == 1:
        experts = engine.executor.runner.model.layers[0].mlp
        assert experts.gate_up[0].dtype == (torch.uint8 if quantization == "mxfp4" else torch.float32)
        check_weight_bytes(engine)
    engine.close()
    for key, (tokens, _) in REQUESTS.items():
        generated = tokens_of(events[key])
        with torch.no_grad():
            logprobs = torch.log_softmax(model(torch.tensor([tokens + generated])).logits[0, len(tokens) - 1:-1], -1)
        for event, row in zip(events[key], logprobs):
            assert float(row.max() - row[event.token]) < 2e-3
            assert event.logprobs.logprob == pytest.approx(float(row[event.token]), abs=2e-3)


def test_settings_that_do_not_fit_gpt_oss(packed_gpt_oss):
    with pytest.raises(UnsupportedModelError, match="stored in MXFP4"):
        Engine(config("gpt_oss", quantization="mxfp4"))
    with pytest.raises(UnsupportedModelError, match="cannot run in FP8"):
        Engine(config("gpt_oss", model=packed_gpt_oss[0], quantization="fp8"))
    with pytest.raises(UnsupportedModelError, match="cannot be split over 4 cards"):
        Engine(config("gpt_oss", model=packed_gpt_oss[0], tensor_parallel_size=4))


# --- GLM-5 as it is published: FP8 in tiles, one tensor per expert, a layer for multi-token prediction ------------------

TILE = 16


def in_tiles(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A matrix in FP8, one scale for every TILE x TILE numbers, and what that stands for."""
    tiles = torch.nn.functional.max_pool2d(value.abs()[None], TILE, ceil_mode=True)[0] / MAX
    spread = tiles.repeat_interleave(TILE, 0)[:value.shape[0]].repeat_interleave(TILE, 1)[:, :value.shape[1]]
    stored = (value / spread).to(torch.float8_e4m3fn)
    return stored, tiles, stored.float() * spread


def with_stacked_experts(meaning: dict[str, torch.Tensor], layers) -> dict[str, torch.Tensor]:
    """HuggingFace keeps the matrices of all experts of a layer together."""
    for layer in layers:
        base = f"model.layers.{layer}.mlp.experts"
        part = {kind: torch.stack([meaning.pop(f"{base}.{e}.{kind}.weight") for e in range(6)])
                for kind in ("gate_proj", "up_proj", "down_proj")}
        meaning[f"{base}.gate_up_proj"] = torch.cat((part["gate_proj"], part["up_proj"]), dim=1)
        meaning[f"{base}.down_proj"] = part["down_proj"]
    return meaning


@pytest.fixture(scope="module")
def published_glm5(tmp_path_factory):
    """The checkpoint, and HuggingFace's model with what its weights stand for."""
    from transformers import AutoModelForCausalLM

    path, tensors, values = copy_of("glm5", tmp_path_factory.mktemp("glm5") / "fp8")
    plain = ("embed_tokens", "lm_head", "norm", ".mlp.gate.", "weights_proj")
    stored, meaning = {}, {}
    for name, value in tensors.items():
        value = value.float()
        stored[name] = meaning[name] = value
        if value.dim() == 2 and not any(part in name for part in plain):
            stored[name], stored[f"{name}_scale_inv"], meaning[name] = in_tiles(value)
    for name in [name for name in stored if name.startswith("model.layers.5.")]:
        stored[name.replace("layers.5.", "layers.6.")] = stored[name].clone()
    stored["model.layers.6.eh_proj.weight"] = torch.zeros(64, 128)
    save_file(stored, os.path.join(path, "model.safetensors"))
    write_config(path, {**values, "num_nextn_predict_layers": 1, "quantization_config": {
        "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [TILE, TILE],
        "modules_to_not_convert": ["lm_head", "model.embed_tokens"]}})
    model = AutoModelForCausalLM.from_pretrained(model_dir("glm5"), dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    model.load_state_dict(with_stacked_experts(meaning, range(1, 6)))
    return path, model


def logprob_errors(model, events: dict) -> list[float]:
    """Differences between the reference's log-probability of every generated token and the engine's."""
    errors = []
    for key, (tokens, _) in REQUESTS.items():
        generated = tokens_of(events[key])
        with torch.no_grad():
            logprobs = torch.log_softmax(model(torch.tensor([tokens + generated])).logits[0, len(tokens) - 1:-1], -1)
        errors += [abs(event.logprobs.logprob - float(row[event.token])) for event, row in zip(events[key], logprobs)]
    return errors


@pytest.mark.parametrize("quantization,cards", [("none", 1), ("none", 2), ("auto", 1), ("auto", 2)])
def test_glm5_as_published(published_glm5, quantization, cards, caplog):
    path, model = published_glm5
    engine = Engine(config("glm5", model=path, quantization=quantization, tensor_parallel_size=cards))
    events = run(engine, REQUESTS)
    if cards == 1:
        mixer, mlp = (getattr(engine.executor.runner.model.layers[1], name) for name in ("mixer", "mlp"))
        assert {m.fp8 for part in (mixer, mlp) for m in part.modules() if hasattr(m, "fp8")} == {quantization == "auto"}
        assert mixer.unpack.dtype == torch.float32, "too small to be worth the rounding"
        check_weight_bytes(engine)
        assert "were not used" not in caplog.text
    engine.close()
    errors = logprob_errors(model, events)
    if quantization == "none":
        assert max(errors) < 2e-3
    else:  # FP8 rounds every number that goes into a product; random weights make the most of it
        assert sum(errors) / len(errors) < 0.5


# --- Qwen4 as it is published: inside a multimodal model, only the experts and the n-gram tables in FP8 -----------------


@pytest.fixture(scope="module")
def published_qwen4(tmp_path_factory):
    from transformers import AutoModelForCausalLM

    path, tensors, values = copy_of("qwen4_moe", tmp_path_factory.mktemp("qwen4") / "fp8")
    largest = max(float(value.abs().max()) for name, value in tensors.items() if ".shard_" in name)
    scale = torch.tensor([largest / MAX]).to(torch.bfloat16)
    stored, meaning = {}, {}
    for name, value in tensors.items():
        stored[name] = meaning[name] = value
        if ".experts." in name:
            stored[name], stored[f"{name}_scale_inv"], meaning[name] = in_tiles(value)
        elif ".shard_" in name:
            stored[name] = (value / scale.float()).to(torch.float8_e4m3fn)
            stored[f"{name.rpartition('.shard_')[0]}.weight_scale"] = scale
            meaning[name] = stored[name].float() * scale.float()
    for layer in (1, 3):
        base = f"model.layers.{layer}.ple.ple_embedding.ngram_embedding"
        meaning[f"{base}.weight"] = torch.cat([meaning.pop(f"{base}.shard_{index}.weight") for index in range(4)])
    renamed = {name.replace("model.", "model.language_model.", 1): value for name, value in stored.items()}
    renamed["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4)
    renamed["mtp.layers.0.self_attn.q_proj.weight"] = torch.zeros(4, 4)
    save_file({name: value.contiguous().clone() for name, value in renamed.items()},
              os.path.join(path, "model.safetensors"))
    # The published configuration calls the sparse layers by another name than transformers does.
    kinds = ["full_attention" if kind == "indexed_attention" else kind for kind in values["layer_types"]]
    write_config(path, {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                        "text_config": {**values, "layer_types": kinds}, "tie_word_embeddings": False,
                        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                                "weight_block_size": [TILE, TILE]}})
    model = AutoModelForCausalLM.from_pretrained(model_dir("qwen4_moe"), dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    model.load_state_dict(with_stacked_experts(meaning, range(6)))
    return path, model


@pytest.mark.parametrize("quantization,cards", [("none", 1), ("none", 2), ("auto", 1), ("auto", 2)])
def test_qwen4_as_published(published_qwen4, quantization, cards, caplog):
    path, model = published_qwen4
    engine = Engine(config("qwen4_moe", model=path, quantization=quantization, tensor_parallel_size=cards))
    events = run(engine, REQUESTS)
    if cards == 1:
        layer = engine.executor.runner.model.layers[1]
        fp8 = torch.float8_e4m3fn
        assert (layer.mlp.gate_up[2].dtype == fp8) == (quantization == "auto")
        assert {table.dtype for table in layer.ngrams.tables} == {fp8}, "looking up a vector unpacks it without a loss"
        assert layer.mixer.in_proj_qkv.weight.dtype == torch.float32, "only what is stored in FP8 runs in FP8"
        check_weight_bytes(engine)
        assert "were not used" not in caplog.text
    engine.close()
    errors = logprob_errors(model, events)
    if quantization == "none":
        assert max(errors) < 2e-3
    else:
        assert sum(errors) / len(errors) < 0.1


def test_qwen4_with_another_hash_is_refused(published_qwen4, tmp_path):
    """The rows of the n-gram tables are found by a hash. If the checkpoint was made for another one, all are wrong."""
    path = str(tmp_path / "other")
    shutil.copytree(published_qwen4[0], path)
    with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
        values = json.load(handle)
    values["text_config"]["seed"] = 99
    write_config(path, values)
    with pytest.raises(CheckpointError, match="layer_multipliers"):
        Engine(config("qwen4_moe", model=path))


def test_ngram_tables_can_be_packed_while_loading():
    """The BF16 checkpoint has tables of 40 GB; in FP8 they take half of that."""
    engine = Engine(config("qwen4_moe", quantization="fp8", dtype="bfloat16"))
    layer = engine.executor.runner.model.layers[1].ngrams
    plain = Engine(config("qwen4_moe")).executor.runner.model.layers[1].ngrams
    for table, scale, original in zip(layer.tables, layer.scales, plain.tables):
        assert table.dtype == torch.float8_e4m3fn and table.shape == original.shape
        assert float((table.float() * scale - original).abs().max()) < 0.05 * float(original.abs().max())
