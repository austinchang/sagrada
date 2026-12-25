"""What somebody who runs vLLM already has: start scripts, model directories, dashboards."""
import json
import os
import re
import shutil

import httpx
import pytest
from served import Server, served_model

from sagrada.cli import _mention_ignored, _served_names, build_parser, engine_config, main
from sagrada.config import ConfigError
from sagrada.model.location import locate

# The options Intel's own container starts vLLM with, and what is often added to them.
INTEL = ["serve", "MODEL", "--block-size", "128", "--dtype", "bfloat16", "--tensor-parallel-size", "2", "--download_dir",
         "/root/.cache", "--max-model-len", "4k", "--gpu-memory-utilization", "0.9", "--max-num-seqs", "64",
         "--generation-config", "vllm", "--max-num-batched-tokens", "2K", "--no-enable-prefix-caching",
         "--async_scheduling"]
USUAL = ["--distributed-executor-backend=mp", "--swap-space", "16", "--load-format", "safetensors", "--task", "generate",
         "--disable-log-requests", "--uvicorn-log-level", "warning", "--enable-auto-tool-choice", "--guided-decoding-backend",
         "xgrammar", "--limit-mm-per-prompt", "image=1", "--quantization", "compressed-tensors", "--device-memory-utilization",
         "0.8", "--weights-load-device", "cpu", "--max-num-prefill-seqs", "4"]


def parse(monkeypatch, *arguments: str):
    """The arguments after they went through main(), as `serve` gets them."""
    seen = []
    monkeypatch.setattr("sagrada.cli.serve", lambda args: seen.append(args) or 0)
    assert main([served_model() if a == "MODEL" else a for a in arguments]) == 0
    return seen[0]


def test_a_vllm_command_line_carries_over(monkeypatch, capsys):
    args = parse(monkeypatch, *INTEL)
    config = engine_config(args)
    assert (config.tensor_parallel_size, config.max_model_len, config.max_num_seqs) == (2, 4000, 64)
    assert config.max_num_batched_tokens == 2048 and not config.enable_prefix_caching and config.memory_utilization == 0.9
    _mention_ignored(args)
    assert "--download-dir has no effect here: models are local directories" in capsys.readouterr().err

    args = parse(monkeypatch, *INTEL, *USUAL)
    config = engine_config(args)
    assert config.memory_utilization == 0.8 and config.quantization == "auto" and config.max_prefill_seqs == 4
    monkeypatch.setenv("VLLM_PROMPT_BS_BUCKET_MAX", "4")
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    _mention_ignored(args)
    log = capsys.readouterr().err
    for option in ("--swap-space", "--uvicorn-log-level", "--weights-load-device"):
        assert f"{option} has no effect here" in log
    assert "no effect here: VLLM_PROMPT_BS_BUCKET_MAX" in log and "VLLM_API_KEY" not in log


@pytest.mark.parametrize("arguments,fragment", [
    (["--quantization", "inc"], "invalid choice: 'inc'"),
    (["--kv-cache-dtype", "fp8_inc"], "invalid choice: 'fp8_inc'"),
    (["--pipeline-parallel-size", "2"], "invalid choice: '2'"),
    (["--load-format", "dummy"], "invalid choice: 'dummy'"),
    (["--speculative-config", "{}"], "unrecognized arguments: --speculative-config"),
    (["--max-model-len", "many"], "is not a number of tokens"),
])
def test_what_would_behave_differently_is_an_error(arguments, fragment, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["serve", served_model(), *arguments])
    assert stop.value.code == 2 and fragment in capsys.readouterr().err


# --- model directories -----------------------------------------------------------------------------------------------


def download(root, name: str, revision: str = "0" * 40, main: bool = True):
    """A model the way HuggingFace's tools store it: links into a directory of blobs."""
    entry = root / f"models--{name.replace('/', '--')}"
    snapshot = entry / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (entry / "blobs").mkdir(exist_ok=True)
    for number, file in enumerate(sorted(os.listdir(served_model()))):
        blob = entry / "blobs" / f"{number:040x}"
        shutil.copy(os.path.join(served_model(), file), blob)
        (snapshot / file).symlink_to(os.path.relpath(blob, snapshot))
    if main:
        (entry / "refs").mkdir(exist_ok=True)
        (entry / "refs" / "main").write_text(revision)
    return snapshot


def test_models_are_found(tmp_path, monkeypatch):
    assert locate(served_model() + "/") == (served_model(), "served")
    hub = tmp_path / "hf" / "hub"
    snapshot = download(hub, "Some-Org/Tiny.v1")
    expected = (str(snapshot), "Some-Org/Tiny.v1")
    assert locate(str(hub / "Some-Org" / "Tiny.v1")) == expected  # as with MODEL_ROOT=<cache> MODEL=org/name
    assert locate(str(hub / "models--Some-Org--Tiny.v1")) == expected
    assert locate(str(snapshot)) == expected
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert locate("Some-Org/Tiny.v1") == expected
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "elsewhere"))
    assert locate("Some-Org/Tiny.v1")[0] == os.path.abspath("Some-Org/Tiny.v1")  # reported as missing later

    later = download(hub, "Some-Org/Tiny.v1", "1" * 40, main=False)
    assert locate(str(hub / "Some-Org" / "Tiny.v1")) == expected  # refs/main decides
    (hub / "models--Some-Org--Tiny.v1" / "refs" / "main").unlink()
    with pytest.raises(ConfigError, match="holds 2 revisions"):
        locate(str(hub / "Some-Org" / "Tiny.v1"))
    assert locate(str(later))[0] == str(later)


def test_links_that_lead_nowhere_are_explained(tmp_path):
    snapshot = download(tmp_path / "hub", "Some-Org/Tiny")
    copy = tmp_path / "mounted" / "tiny"
    shutil.copytree(snapshot, copy, symlinks=True)  # what a container sees that only got the snapshot
    with pytest.raises(ConfigError, match="has to be mounted as well"):
        locate(str(copy))


def test_names_for_clients(tmp_path, monkeypatch):
    def names(*arguments: str) -> tuple[str, ...]:
        return _served_names(build_parser().parse_args(["serve", *arguments]))

    assert names(served_model()) == ("served", served_model())
    assert names(served_model(), "--served-model-name", "a", "b") == ("a", "b")
    download(tmp_path / "hub", "Some-Org/Tiny")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert names("Some-Org/Tiny") == ("Some-Org/Tiny",)


# --- a server started like vLLM --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    download(home / "hub", "Some-Org/Tiny")
    running = Server("--max_num_seqs", "4", "--root-path", "/llm", "--disable-fastapi-docs", "--swap-space", "4",
                     model="Some-Org/Tiny", key=None, names=(),
                     environment={"HF_HOME": str(home), "VLLM_API_KEY": "from-vllm"})
    yield running
    running.stop()


def test_a_server_started_like_vllm(server):
    ask = httpx.Client(base_url=server.url, headers={"Authorization": "Bearer from-vllm"}, timeout=60, trust_env=False)
    assert ask.get("/v1/models").json()["data"][0]["id"] == "Some-Org/Tiny"
    body = {"model": "Some-Org/Tiny", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
    # A reverse proxy may pass on the prefix or cut it off.
    for path in ("/v1/chat/completions", "/llm/v1/chat/completions"):
        assert ask.post(path, json=body).status_code == 200
        assert httpx.post(server.url + path, json=body, trust_env=False).status_code == 401
    for path in ("/health", "/llm/health", "/llm/metrics"):
        assert httpx.get(server.url + path, trust_env=False).status_code == 200
    assert ask.get("/docs").status_code == ask.get("/openapi.json").status_code == 404
    assert "--swap-space has no effect here" in server.log


def test_vllm_metrics(server):
    def read() -> dict[str, float]:
        text = httpx.get(server.url + "/metrics", trust_env=False).text
        found = re.findall(r'^vllm:(\w+)\{engine="0",(.*)\} (\S+)$', text, flags=re.M)
        assert found and all('model_name="Some-Org/Tiny"' in labels for _, labels, _ in found)
        return {name + "".join(re.findall(r'finished_reason=("\w+")', labels)): float(value)
                for name, labels, value in found if "le=" not in labels}

    headers = {"Authorization": "Bearer from-vllm"}
    before = read()
    prompt = list(range(5, 45))
    body = {"prompt": prompt, "max_tokens": 400, "ignore_eos": True, "stream": True, "temperature": 0}
    with httpx.stream("POST", server.url + "/v1/completions", json=body, headers=headers, timeout=60,
                      trust_env=False) as answer:
        lines = (line for line in answer.iter_lines() if line.startswith("data: {"))
        for _ in range(20):
            json.loads(next(lines)[6:])
        during = read()
        assert during["num_requests_running"] == 1 and during["num_requests_waiting"] == 0
        assert 0 < during["kv_cache_usage_perc"] < 1
        assert during["prompt_tokens_total"] - before["prompt_tokens_total"] == 40
        # Counted while they are generated; otherwise a graph of the throughput shows nothing and then a peak.
        assert 20 <= during["generation_tokens_total"] - before["generation_tokens_total"] < 400
        list(lines)
    after = read()
    grown = {name: after[name] - before.get(name, 0.0) for name in after}
    assert grown["generation_tokens_total"] == 400 and grown['request_success_total"length"'] == 1
    for name in ("time_to_first_token_seconds", "request_time_per_output_token_seconds", "e2e_request_latency_seconds",
                 "request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds",
                 "request_prompt_tokens", "request_generation_tokens"):
        assert grown[name + "_count"] == 1, name
    assert 300 <= grown["inter_token_latency_seconds_count"] <= 399
    parts = sum(grown[f"request_{part}_time_seconds_sum"] for part in ("queue", "prefill", "decode"))
    assert parts == pytest.approx(grown["e2e_request_latency_seconds_sum"], abs=0.01)
    # The same prompt again: 32 of its 40 tokens are whole blocks and come from the prefix cache.
    httpx.post(server.url + "/v1/completions", json={**body, "stream": False, "max_tokens": 1}, headers=headers,
               timeout=60, trust_env=False)
    last = read()
    assert last["prefix_cache_queries_total"] - after["prefix_cache_queries_total"] == 40
    assert last["prefix_cache_hits_total"] - after["prefix_cache_hits_total"] == 32
