"""The Gaudi code path on a simulated card (see tests/sim). Skipped unless tests/sim/build.sh was run."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "sim")
BUILD = os.environ.get("SAGRADA_SIM_BUILD", os.path.join(SIM, "_build"))
pytestmark = pytest.mark.skipif(not os.path.isdir(BUILD) or not any(f.startswith("_C.") for f in os.listdir(BUILD)),
                                reason="simulated card not built (tests/sim/build.sh)")


def on_simulated_card(code: str, **env: str) -> dict:
    """Registering a device is global and permanent, so every case runs in its own process."""
    prelude = (f"import sys; sys.path[:0] = [{SIM!r}, {HERE!r}, {os.path.dirname(HERE)!r}]; import conftest\n"
               "from sagrada.config import EngineConfig, prepare_hpu_environment\n"
               "prepare_hpu_environment(EngineConfig(model='-'))  # as the service does before it loads torch\n")
    done = subprocess.run([sys.executable, "-c", prelude + code], capture_output=True, text=True, timeout=1200,
                          env={**os.environ, **env}, check=False)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


# How far below the reference's best token a generated one may be. In fp32 every model here generates exactly the
# reference's tokens. BF16 moves the tiny hybrid model with experts more than the others: the same prompts give a gap of
# 0.34 or 0.684, depending on who shares a batch, and the same numbers come out of a plain BF16 run on the CPU.
GAP = {"qwen3_5_moe": 0.75}
GAP_TWO_CARDS = {"qwen3_5_moe": 0.75}

SERVE = """
import json, torch
from helpers import *
from habana_frameworks.torch.hpu.metrics import metric_global
name, options = {name!r}, {options!r}
if name in ("llama", "qwen4_moe"):
    torch.set_num_threads(6)  # a host with more threads than the engine keeps
engine = Engine(config(name, device="hpu", dtype="bfloat16", max_model_len=80, block_size=16, max_num_batched_tokens=32,
                       max_num_seqs=3, max_prefill_seqs=2, num_kv_blocks=None, **options))
warm = metric_global("graph_compilation").count
requests = {{str(n): (prompt(n), params(max_tokens=12)) for n in (1, 16, 17, 40, 60)}}
requests["sampled"] = (prompt(9), params(max_tokens=12, temperature=1.0, top_k=5, logprobs=2))
events = run(engine, requests, stagger=2)
wrong = 0
for key, (tokens, sampling) in requests.items():
    generated = tokens_of(events[key])
    assert len(generated) == 12
    if sampling.temperature == 0:
        table = reference_logprobs(name, tokens + generated)[len(tokens) - 1:-1]
        wrong += sum(float(table[i].max() - table[i][t]) > {gap} for i, t in enumerate(generated))
print(json.dumps(dict(on_card=engine.executor.runner.sample_on_card, warm=warm, wrong=wrong,
                      compiled=metric_global("graph_compilation").count - warm,
                      kernels=engine.device.description["kernels"], device=engine.device.description["device"],
                      disabled=sorted(getattr(engine.executor.runner.runtime.kernels, "disabled", ["all"])),
                      late=engine.stats().late_compiles)))
"""


@pytest.mark.parametrize("name,options", [
    ("llama", dict(exec_mode="compile")),
    ("mistral_window", dict(exec_mode="compile")),
    ("qwen3_moe", dict(exec_mode="compile")),
    ("qwen3_5_moe", dict(exec_mode="compile")),
    ("gpt_oss", dict(exec_mode="compile")),
    ("glm5", dict(exec_mode="compile")),
    ("qwen4", dict(exec_mode="compile")),
    ("qwen4_moe", dict(exec_mode="compile")),
    ("qwen3_5", dict(exec_mode="eager")),
])
def test_serving(name, options):
    """Fused kernels, compile-only warm-up, separate device memory: no graph after warm-up, no wrong token."""
    outcome = on_simulated_card(SERVE.format(name=name, options=options, gap=GAP.get(name, 0.25)))
    assert outcome["device"] == "hpusim" and outcome["kernels"] == "hpu-fused" and outcome["disabled"] == []
    assert outcome["on_card"]
    assert outcome["compiled"] == 0 and outcome["late"] == 0
    assert outcome["wrong"] == 0
    assert (outcome["warm"] > 0) == (options["exec_mode"] == "compile")


@pytest.mark.parametrize("name", ["llama", "qwen3_5_moe", "gpt_oss", "glm5", "qwen4_moe"])
def test_two_cards(name):
    """Worker processes, HCCL and collectives inside compiled graphs, on two simulated cards."""
    outcome = on_simulated_card("""
import json
from helpers import *
name = %r
engine = Engine(config(name, device="hpu", dtype="bfloat16", max_model_len=80, block_size=16, max_num_batched_tokens=32,
                       max_num_seqs=3, max_prefill_seqs=2, num_kv_blocks=None, exec_mode="compile",
                       tensor_parallel_size=2))
requests = {str(n): (prompt(n), params(max_tokens=12)) for n in (1, 16, 17, 40, 60)}
events = run(engine, requests, stagger=2)
wrong = 0
for key, (tokens, sampling) in requests.items():
    generated = tokens_of(events[key])
    table = reference_logprobs(name, tokens + generated)[len(tokens) - 1:-1]
    # Adding up shares in BF16 costs the tiny model some accuracy; the same happens on the CPU.
    wrong += sum(float(table[i].max() - table[i][t]) > %r for i, t in enumerate(generated))
print(json.dumps(dict(wrong=wrong, late=engine.stats().late_compiles, **engine.device.description)))
engine.close()
""" % (name, GAP_TWO_CARDS.get(name, 0.5)))
    assert outcome["device"] == "hpusim" and outcome["kernels"] == "hpu-fused"
    assert outcome["wrong"] == 0 and outcome["late"] == 0


FAULT = """
import json
from helpers import *
engine = Engine(config({name!r}, device="hpu", dtype="bfloat16", max_model_len=80, block_size=16, max_num_seqs=3,
                       max_num_batched_tokens=32, max_prefill_seqs=2, num_kv_blocks=None, exec_mode="compile"))
runner = engine.executor.runner
healthy = {{str(n): (prompt(n, 5), params(max_tokens=12)) for n in (1, 5, 16, 33, 47, 60)}}
first = {{key: tokens_of(events) for key, events in run(engine, healthy).items()}}
used = {{token for key in healthy for token in healthy[key][0] + first[key]}}
bad = next(token for token in range(3, VOCAB) if token not in used)
broken = {{"middle": (prompt(40, 5) + [bad] + prompt(20, 5), params()), "alone": ([bad], params()),
          "later": (prompt(18, 5), params(logit_bias={{bad: 100.0}}))}}
order = ["1", "middle", "5", "16", "alone", "33", "later", "47", "60"]
def everything():
    engine.reset_prefix_cache()
    return run(engine, {{key: {{**healthy, **broken}}[key] for key in order}}, stagger=1)
# In BF16 a token can depend on what else is in the batch, so the sound run has the same requests in the same order.
clean = {{key: tokens_of(events) for key, events in everything().items()}}
with torch.inference_mode():
    runner.model.embedding[bad] = float("nan")
events = everything()
print(json.dumps(dict(same=[tokens_of(events[key]) == clean[key] for key in healthy],
                      failed=[events[key][-1].error for key in broken], late=engine.stats().late_compiles)))
"""


@pytest.mark.parametrize("name", ["mistral_window", "qwen3_5_moe"])
def test_a_numerical_fault_stays_in_its_sequence(name):
    """The same as in test_engine.py, with the fused kernels, compiled, and without any graph after warm-up."""
    outcome = on_simulated_card(FAULT.format(name=name))
    assert all(outcome["same"]) and outcome["late"] == 0
    assert all("non-finite" in error for error in outcome["failed"])


@pytest.mark.parametrize("fault", [dict(SAGRADA_SIM_FAULT="dropped writes"),
                                   dict(PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE="1")])
def test_the_engine_refuses_a_card_whose_graphs_cannot_be_trusted(fault):
    """In-place updates that get lost, or tensors that are gone after a graph has read them."""
    outcome = on_simulated_card("""
import json
from helpers import *
from sagrada.config import ConfigError
def start(mode):
    try:
        Engine(config("llama", device="hpu", dtype="bfloat16", exec_mode=mode, warmup=False)).close()
    except ConfigError as error:
        return str(error)
print(json.dumps([start("compile"), start("eager")]))
""", **fault)
    refused, eager = outcome
    assert "answers would be wrong" in refused and "KV cache" in refused and "--enforce-eager" in refused
    assert eager is None  # no graphs, no problem


def test_doctor_names_operators_the_compiler_cannot_take(tmp_path):
    outcome = on_simulated_card(f"""
import json
from sagrada.tools.doctor import _outside_of_graphs
from sagrada.tools.synthetic import write_checkpoint
print(json.dumps(_outside_of_graphs(write_checkpoint({str(tmp_path / 'model')!r}, "hybrid"), dict(device="hpu"))))
""", SAGRADA_SIM_FAULT="fallback:cumsum")
    assert outcome == {"deltanet_prefill": ["cumsum"], "sample_tokens": ["cumsum"]}


def test_doctor_on_the_card(tmp_path):
    """The acceptance check itself, with versions, kernels and one served model."""
    report = tmp_path / "report.json"
    done = subprocess.run([sys.executable, "-m", "sagrada", "doctor", "--device", "hpu", "--models", "dense", "--json",
                           str(report)], capture_output=True, text=True, timeout=1200, check=False,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join((SIM, os.path.dirname(HERE)))})
    assert done.returncode == 0, done.stdout + done.stderr[-3000:]
    checks = {check["name"]: check for check in json.loads(report.read_text())["checks"]}
    assert checks["device"]["data"]["kernels"] == "hpu-fused"
    engine = checks["engine, dense model"]
    assert engine["status"] == "PASS" and engine["data"]["tokens"] == 192 and engine["data"]["late_graphs"] == 0
    assert checks["operators, dense model"]["status"] == "PASS"
    settings = checks["device"]["data"]["settings"]
    assert settings["PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE"] == "0" and settings["PT_HPU_LAZY_MODE"] == "0"


def test_fp8_kernels_pass_their_check():
    outcome = on_simulated_card(SERVE.format(name="qwen3_5_moe", options=dict(exec_mode="eager", quantization="fp8"), gap=GAP["qwen3_5_moe"]))
    assert outcome["disabled"] == []


def test_plain_operators_only():
    """What is left if every fused kernel fails its check."""
    outcome = on_simulated_card("import sagrada.backend.kernels as k; k.ATTENTION_SCORE_BYTES = 20000\n" + SERVE.format(
        name="qwen3_5_moe", options=dict(exec_mode="eager", kernels="reference"), gap=GAP["qwen3_5_moe"]))
    assert outcome["kernels"] == "reference" and outcome["wrong"] == 0


def test_a_broken_kernel_is_replaced():
    outcome = on_simulated_card("""
import habana_frameworks.torch.hpex.kernels as k, habana_frameworks.torch.hpex.normalization as n
k.apply_rotary_pos_emb = lambda x, *rest: x                        # wrong result
def broken(*args): raise RuntimeError("operator not found")
n.FusedRMSNorm.apply = broken                                      # does not run at all
""" + SERVE.format(name="llama", options=dict(exec_mode="eager"), gap=0.25))
    assert outcome["disabled"] == ["rms_norm", "rotary"] and outcome["wrong"] == 0


def test_sampling_moves_to_the_host_if_the_card_gets_it_wrong():
    outcome = on_simulated_card("""
import sagrada.runner.sampling as sampling
right = sampling._pick
sampling._pick = lambda p, u: right(p, u) if p.device.type == "cpu" else right(p, u) // 2
""" + SERVE.format(name="llama", options=dict(exec_mode="eager"), gap=0.25))
    assert outcome["on_card"] is False and outcome["wrong"] == 0


def test_attention_workarounds():
    """With the limits of the defective kernel lowered to toy size, the workarounds must still give right answers."""
    outcome = on_simulated_card("""
import json, torch
import habana_frameworks.torch as ht, habana_frameworks.torch.hpex.kernels as sim
import sagrada.backend.hpu_kernels as real
from sagrada.backend.kernels import Kernels
sim.BIAS_PLANE_LIMIT = real._BIAS_PLANE_LIMIT = 40 * 64 * 2       # tiles of fewer than 40 rows at 64 keys
sim.POWER_OF_TWO_MIN = real._POWER_OF_TWO_MIN = 64
torch.manual_seed(0)
fused, plain, errors = real.HpuKernels(), Kernels(), []
for queries, keys in ((64, 64), (64, 128), (64, 96), (1, 256), (64, 640)):
    q, k, v = torch.randn(1, 4, queries, 16), torch.randn(1, 2, keys, 16), torch.randn(1, 2, keys, 16)
    past = keys - queries
    hidden = torch.arange(keys).view(1, -1) > torch.arange(queries).view(-1, 1) + past
    mask = torch.zeros(1, 1, queries, keys).masked_fill(hidden, float("-inf"))
    want = plain.prompt_attention(q, k, v, mask, None)
    got = fused.prompt_attention(*[x.to("hpusim", torch.bfloat16) for x in (q, k, v, mask)], None).cpu().float()
    errors.append(float((got - want).norm() / want.norm()))
print(json.dumps(errors))
""")
    assert max(outcome) < 0.02
