"""A tiny random chat model with a real tokenizer, and a server process around it.

The model talks nonsense, which is fine: whatever the server has to recognise (tool calls, reasoning, stop strings) is
forced through constrained output or logit bias.
"""
from __future__ import annotations

import functools
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "test-key"

TEMPLATE = """\
{%- if tools %}{{- '<|im_start|>system\\n' }}{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}\
{{- '\\nAnswer calls as <tool_call>{...}</tool_call><|im_end|>\\n' }}{%- endif %}\
{%- for message in messages %}\
{{- '<|im_start|>' + message.role + '\\n' + message.content }}\
{%- for call in message.tool_calls or [] %}{{- '<tool_call>' + call.function.name }}\
{%- for key, value in call.function.arguments.items() %}{{- ' ' + key + '=' + value | string }}{%- endfor %}\
{{- '</tool_call>' }}{%- endfor %}{{- '<|im_end|>\\n' }}{%- endfor %}\
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}\
{%- if enable_thinking is defined and enable_thinking %}{{- '<think>\\n' }}\
{%- elif enable_thinking is defined %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"""

_CORPUS = """The quick brown fox jumps over the lazy dog. {"name": "get_weather", "arguments": {"city": "Taipei"}}
Pack my box with five dozen liquor jugs. true false null 0 1 2 3 4 5 6 7 8 9 10 [1, 2, 3] an answer is yes or no
def main(): return the value of a function that is not a number; 今天天氣很好 你好 世界 """ * 4


@functools.lru_cache(maxsize=None)
def served_model() -> str:
    path = os.path.join(tempfile.gettempdir(), "sagrada-tiny-models", "served")
    if os.path.isfile(os.path.join(path, "done")):
        return path
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator([_CORPUS], trainers.BpeTrainer(
        vocab_size=360, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"]))
    tokenizer.add_tokens([AddedToken(text, special=False, normalized=False)
                          for text in ("<think>", "</think>", "<tool_call>", "</tool_call>")])
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = TEMPLATE
    fast.save_pretrained(path)

    torch.manual_seed(7)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=384, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=False,
        eos_token_id=fast.convert_tokens_to_ids("<|im_end|>"), bos_token_id=None)).float()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.mul_(4.0)
    model.save_pretrained(path)
    with open(os.path.join(path, "done"), "w", encoding="ascii") as handle:
        handle.write("ok")
    return path


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def gone(pids: list[int], timeout: float = 15) -> bool:
    """Whether all of these processes have ended."""
    def alive(pid: int) -> bool:
        try:
            with open(f"/proc/{pid}/status", encoding="ascii") as handle:
                return "Z (" not in handle.read()
        except OSError:
            return False

    deadline = time.monotonic() + timeout
    while any(alive(pid) for pid in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


class Server:

    def __init__(self, *options: str, model: str | None = None, key: str | None = KEY, wait: bool = True,
                 names: tuple[str, ...] = ("tiny", "tiny-alias"), environment: dict[str, str] | None = None):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path = os.path.join(tempfile.mkdtemp(prefix="sagrada-server-"), "log")
        env = {**os.environ, "SAGRADA_API_KEY": key or "", "SAGRADA_CPU_KV_GB": "0.2", "PYTHONPATH": ROOT,
               **(environment or {})}
        command = [sys.executable, "-m", "sagrada", "serve", model or served_model(), "--device", "cpu",
                   "--enforce-eager", "--host", "127.0.0.1", "--port", str(self.port), "--max-model-len", "512",
                   "--max-num-batched-tokens", "128", "--block-size", "16",
                   *(("--served-model-name", *names) if names else ()), *options]
        with open(self.log_path, "w", encoding="utf-8") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=log, env=env)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.Client(base_url=self.url, headers=headers, timeout=120, trust_env=False)
        if wait:
            self.wait_ready()

    @property
    def log(self) -> str:
        with open(self.log_path, encoding="utf-8") as handle:
            return handle.read()

    def wait_ready(self, timeout: float = 120) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"the server exited with {self.process.returncode}:\n{self.log}")
            try:
                if self.http.get("/health").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise AssertionError(f"the server did not get ready:\n{self.log}")

    def post(self, path: str, **body):
        return self.http.post(path, json=body)

    def chat(self, content="Hello there", **options) -> dict:
        response = self.post("/v1/chat/completions", messages=[{"role": "user", "content": content}],
                             **{"temperature": 0, "max_tokens": 24, **options})
        assert response.status_code == 200, response.text
        return response.json()

    def stream(self, path: str, **body) -> list[dict]:
        import json
        events, done = [], False
        with self.http.stream("POST", path, json={**body, "stream": True}) as response:
            assert response.status_code == 200, response.read()
            assert response.headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("data: "):
                    assert not done
                    if line == "data: [DONE]":
                        done = True
                    else:
                        events.append(json.loads(line[6:]))
        assert done, "the stream did not end with [DONE]"
        return events

    def metric(self, name: str, **labels) -> float:
        total = 0.0
        for line in self.http.get("/metrics").text.splitlines():
            match = re.fullmatch(rf"sagrada_{name}(\{{.*\}})? (\S+)", line)
            if match and all(f'{k}="{v}"' in (match[1] or "") for k, v in labels.items()):
                total += float(match[2])
        return total

    def children(self) -> list[int]:
        """All descendants of the server process."""
        parents = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as handle:
                        parents[int(entry)] = int(handle.read().rpartition(")")[2].split()[1])
                except OSError:
                    pass
        found, frontier = [], [self.process.pid]
        while frontier:
            frontier = [pid for pid, parent in parents.items() if parent in frontier]
            found += frontier
        return found

    def stop(self, timeout: float = 60) -> int:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        self.http.close()
        try:
            return self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise
