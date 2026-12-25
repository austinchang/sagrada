"""The deployment kit: settings, compose file, sagradactl and entrypoint, with a stand-in for docker and hl-smi."""
import json
import os
import shutil
import subprocess
import sys

import pytest
from served import ROOT, free_port, served_model

DOCKER = shutil.which("docker")
WORKING = DOCKER is not None and subprocess.run([DOCKER, "compose", "version"], capture_output=True, check=False
                                                ).returncode == 0
pytestmark = pytest.mark.skipif(not WORKING, reason="needs the docker compose command (no daemon)")
# index, module: deliberately not the same, as on a real server
CARDS = ((0, 5), (1, 4), (2, 7), (3, 6), (4, 2), (5, 1), (6, 0), (7, 3))


class Host:
    """A made-up Gaudi server."""

    def __init__(self, path):
        self.path = path
        self.deploy = path / "project" / "deploy"
        shutil.copytree(os.path.join(ROOT, "deploy"), self.deploy, ignore=shutil.ignore_patterns(".env", ".state"))
        self.bin = path / "bin"
        self.bin.mkdir()
        self.state = path / "docker.json"
        self.write_state(images=[], containers={})
        docker = self.bin / "docker"
        docker.write_text(f"#!/bin/sh\nexec {sys.executable} {os.path.join(ROOT, 'tests', 'fake_docker.py')} \"$@\"\n")
        docker.chmod(0o755)
        self.memory = {module: 700 for _, module in CARDS}
        self.driver = "1.24.3-abc"
        self.port = free_port()
        self.settings = dict(MODULES="4", MODEL_ROOT=os.path.dirname(served_model()), MODEL="served",
                             SERVED_NAME="tiny", PORT=self.port, CONTAINER_NAME="sagrada-test", SAGRADA_API_KEY="k1",
                             MAX_MODEL_LEN=512, MAX_NUM_SEQS=16, MAX_NUM_BATCHED_TOKENS=128, EXTRA_ARGS="",
                             SAGRADA_IMAGE="sagrada:test",
                             BASE_IMAGE="intel/gaudi-pytorch-installer:1.24.3-270-ptfork-2.14.1-ubuntu24.04")

    def write_state(self, **values) -> None:
        self.state.write_text(json.dumps(values))

    def docker_state(self) -> dict:
        return json.loads(self.state.read_text())

    def run(self, *arguments: str, answer: str | None = None, **settings) -> subprocess.CompletedProcess:
        self.settings.update(settings)
        (self.deploy / ".env").write_text("".join(f"{key}={value}\n" for key, value in self.settings.items()))
        script = self.bin / "hl-smi"
        rows = "".join(f"{i}, {m}, {self.memory[m]} MiB, 131072 MiB, {self.driver}\\n" for i, m in CARDS)
        script.write_text(f"#!/bin/sh\nprintf '{rows}'\n")
        script.chmod(0o755)
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "POLL_S": "1", "PYTHONPATH": ROOT,
               "FAKE_DOCKER_STATE": str(self.state), "REAL_DOCKER": DOCKER}
        return subprocess.run([str(self.deploy / "sagradactl"), *arguments], capture_output=True, text=True, env=env,
                              timeout=180, check=False, input=answer)


@pytest.fixture
def host(tmp_path):
    machine = Host(tmp_path)
    yield machine
    machine.run("down")


def test_first_deployment_update_failure_and_rollback(host):
    assert host.run("check").returncode == 0
    assert "does not exist" in host.run("up").stderr  # no image yet
    assert host.run("build").returncode == 0
    refused = host.run("build")
    assert refused.returncode == 1 and "exists" in refused.stderr and host.docker_state()["builds"] == 1

    first = host.run("up")
    assert first.returncode == 0, first.stdout + first.stderr
    assert "Ready after" in first.stdout and "[PASS] JSON schema" in first.stdout
    environment = host.docker_state()["containers"]["sagrada-test"]["env"]
    # Module 4 is card number 1. The runtime needs the index, the bridge the module.
    assert "HABANA_VISIBLE_DEVICES=1" in environment and "HABANA_VISIBLE_MODULES=4" in environment
    status = host.run("status")
    assert status.returncode == 0 and "sagrada_requests_running" in status.stdout
    assert "module 4 is used by sagrada-test itself" in host.run("check").stdout
    soak = host.run("soak", "--hours", "0.003", "--concurrency", "4", "--context", "256", "--interval", "1")
    report = next(line.split(": ", 1)[1] for line in soak.stdout.splitlines() if line.startswith("Report on this"))
    assert soak.returncode == 0 and "0 failed" in soak.stdout and json.load(open(report, encoding="utf-8"))["counts"]

    second = host.run("up", MAX_NUM_SEQS=8, EXTRA_ARGS="--default-chat-template-kwargs '{\"enable_thinking\": false}'")
    assert second.returncode == 0, second.stdout + second.stderr

    broken = host.run("up", EXTRA_ARGS="--num-kv-blocks 3")
    assert broken.returncode == 1 and "cannot hold one sequence" in broken.stdout
    assert "sagradactl rollback" in broken.stderr
    back = rollback(host)
    assert back.returncode == 0, back.stdout + back.stderr
    assert "-EXTRA_ARGS=--num-kv-blocks 3" in back.stdout and "k1" not in back.stdout
    assert "enable_thinking" in (host.deploy / ".env").read_text()

    again = rollback(host)  # one step further back, to the very first settings
    assert again.returncode == 0 and "MAX_NUM_SEQS=16" in (host.deploy / ".env").read_text()

    down = host.run("down")
    assert down.returncode == 0 and host.docker_state()["containers"] == {}


def rollback(host: Host) -> subprocess.CompletedProcess:
    """Like Host.run, but leaves the settings file as the script last wrote it."""
    lines = (host.deploy / ".env").read_text().splitlines()
    host.settings = dict(line.split("=", 1) for line in lines)
    unattended = host.run("rollback")
    assert unattended.returncode == 1 and "--yes" in unattended.stderr
    result = host.run("rollback", "--yes")
    host.settings = dict(line.split("=", 1) for line in (host.deploy / ".env").read_text().splitlines())
    return result


def test_occupied_cards_are_left_alone(host):
    other = {"runtime": "habana", "image": "vllm", "env": ["HABANA_VISIBLE_DEVICES=1", "X=1"]}
    host.write_state(images=["sagrada:test"], containers={"production-vllm": other})
    listing = host.run("cards").stdout
    assert "production-vllm" in next(line for line in listing.splitlines() if line.split()[1] == "4")
    result = host.run("up")
    assert result.returncode == 1 and "belongs to the running container production-vllm" in result.stdout
    assert list(host.docker_state()["containers"]) == ["production-vllm"]
    assert host.run("check", MODULES="5").returncode == 0
    host.memory[5] = 90000  # in use, but not by a container
    result = host.run("check")
    assert result.returncode == 1 and "90000 MiB in use" in result.stdout


@pytest.mark.parametrize("settings,message", [
    (dict(MODULES="1,2"), "not supported by Gaudi"),
    (dict(MODULES="4,4"), "twice"),
    (dict(MODULES="9"), "from 0 to 7"),
    (dict(MODEL="missing"), "config.json not found"),
    (dict(MODEL="a b"), "not allowed"),
    (dict(PORT="http"), "must be a number"),
    (dict(SPEED="11"), "unknown setting"),
    (dict(SAGRADA_API_KEY="pa$word"), "single quotes"),
    (dict(BASE_IMAGE="intel/gaudi-pytorch-installer:1.23.0-1-x"), "different releases"),
])
def test_wrong_settings_are_reported(host, settings, message):
    result = host.run("check", **settings)
    assert result.returncode == 1 and message in result.stdout + result.stderr
    host.settings.update(MODULES="4", PORT=host.port)
    host.settings.pop("SPEED", None)


def test_settings_are_read_as_compose_reads_them(host):
    """What the script checks and what the container gets must be the same."""
    values = dict(MODEL='"served"  # quoted', SERVED_NAME="tiny   # costs $5", SAGRADA_API_KEY="'pa$word'  # secret",
                  MODEL_ROOT=f"'{host.settings['MODEL_ROOT']}'")
    host.run("build")
    done = host.run("up", **values)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SAGRADA_API_KEY=pa$word" in host.docker_state()["containers"]["sagrada-test"]["env"]


def test_the_right_image_for_another_driver(host):
    host.driver = "1.24.1-xyz"
    wrong = host.run("check")
    line = next(line for line in wrong.stdout.splitlines() if line.startswith("BASE_IMAGE="))
    assert wrong.returncode == 1 and "intel/gaudi-pytorch-installer:1.24.1-482-ptfork-2.11.0-ubuntu24.04" in line
    assert line in host.run("cards").stdout.splitlines()
    assert host.run("check", BASE_IMAGE=line.split("=", 1)[1]).returncode == 0
    host.driver = "1.19.0-1"
    assert "no longer publishes an image for driver 1.19.0-1" in host.run("cards").stdout


def test_several_cards(host):
    host.run("build")
    host.run("doctor", MODULES="4,5")
    arguments = host.docker_state()["runs"][-1]
    assert "HABANA_VISIBLE_DEVICES=1,0" in arguments and "HABANA_VISIBLE_MODULES=4,5" in arguments
    assert arguments[arguments.index("--cards") + 1] == "2"


def test_where_the_acceptance_report_is(host):
    host.run("build")
    assert "without a report" in host.run("doctor").stdout  # the stand-in for docker writes none
    state = host.docker_state()
    host.write_state(**{**state, "reports": True})
    said = host.run("doctor", "--quick").stdout
    path = next(line.split(": ", 1)[1] for line in said.splitlines() if line.startswith("Report on this host"))
    assert os.path.isfile(path) and host.docker_state()["runs"][-1][-1] == "--quick"


@pytest.mark.parametrize("architecture,family", [
    ("Qwen3ForCausalLM", []), ("GptOssForCausalLM", ["gpt-oss"]), ("GlmMoeDsaForCausalLM", ["glm-5"]),
    ("Qwen3_5MoeForConditionalGeneration", ["hybrid"]), ("Qwen3MoeForCausalLM", ["moe"])])
def test_the_acceptance_test_covers_the_model(host, tmp_path, architecture, family):
    model = tmp_path / "models" / "mine"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"architectures": [architecture], "text_config": {}}, indent=2))
    host.run("build")
    host.run("doctor", MODEL_ROOT=str(tmp_path / "models"), MODEL="mine")
    arguments = host.docker_state()["runs"][-1]
    assert arguments[arguments.index("--models") + 1:] == ["dense", *family]
    host.run("doctor", "--models", "moe")
    assert host.docker_state()["runs"][-1][-2:] == ["--models", "moe"]
    host.run("doctor", "--quick")
    assert "--models" not in host.docker_state()["runs"][-1]


def test_a_missing_weight_file_is_noticed(host, tmp_path):
    model = tmp_path / "models" / "partial"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (model / "model-00001-of-00002.safetensors").write_text("")
    result = host.run("check", MODEL_ROOT=str(tmp_path / "models"), MODEL="partial")
    assert result.returncode == 1 and "1 weight files" in result.stdout


def test_models_in_a_huggingface_cache(host, tmp_path):
    entry = tmp_path / "hub" / "models--Some-Org--Tiny"
    snapshot = entry / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    shutil.copytree(served_model(), entry / "blobs")
    for file in os.listdir(entry / "blobs"):
        (snapshot / file).symlink_to(f"../../blobs/{file}")
    for model in ("Some-Org/Tiny", "models--Some-Org--Tiny", "models--Some-Org--Tiny/snapshots/abc123"):
        done = host.run("check", MODEL_ROOT=str(tmp_path / "hub"), MODEL=model)
        assert done.returncode == 0 and f"model {snapshot}" in done.stdout, done.stderr
    # Only the snapshot would be visible in the container, not the files its links lead to.
    done = host.run("check", MODEL_ROOT=str(entry / "snapshots"), MODEL="abc123")
    assert done.returncode == 1 and "links to files outside of MODEL_ROOT" in done.stdout + done.stderr


@pytest.mark.parametrize("present,wanted,accepted", [
    ("4", "4", True), ("5\n4", "4,5", True), ("6", "4", False), ("4", "4,5", False), ("4", "", True), ("", "4", True)])
def test_entrypoint_refuses_the_wrong_card(tmp_path, present, wanted, accepted):
    for name, text in (("hl-smi", f"printf '{present}\n'"), ("sagrada", 'echo "started $@"')):
        (tmp_path / name).write_text(f"#!/bin/sh\n{text}\n")
        (tmp_path / name).chmod(0o755)
    done = subprocess.run(["bash", os.path.join(ROOT, "deploy", "entrypoint.sh"), "serve", "x"], capture_output=True,
                          text=True, check=False, env={"PATH": f"{tmp_path}:{os.environ['PATH']}",
                                                       "HABANA_VISIBLE_MODULES": wanted})
    assert (done.returncode == 0) == accepted
    assert ("started serve x" in done.stdout) == accepted and ("numbering" in done.stderr) != accepted
