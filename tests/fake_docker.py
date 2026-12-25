#!/usr/bin/env python3
"""Stands in for the docker command in test_deploy.py.

``compose up`` is taken seriously: the real docker compose resolves the project file, and what it says is started as a
local process on the CPU. So settings, compose file and script are tested together, only the container is missing.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time

STATE = os.environ["FAKE_DOCKER_STATE"]
REAL = os.environ["REAL_DOCKER"]


def load() -> dict:
    with open(STATE, encoding="utf-8") as handle:
        return json.load(handle)


def save(state: dict) -> None:
    with open(STATE, "w", encoding="utf-8") as handle:
        json.dump(state, handle)


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as handle:
            return "State:\tZ" not in handle.read()
    except OSError:
        return False


def status(container: dict) -> str:
    if "pid" not in container:
        return "running"
    return "running" if alive(container["pid"]) else "exited"


def stop(container: dict) -> None:
    if "pid" in container and alive(container["pid"]):
        os.kill(container["pid"], signal.SIGTERM)
        while alive(container["pid"]):
            time.sleep(0.1)


def start(options: list[str], state: dict) -> None:
    done = subprocess.run([REAL, "compose", *options, "config", "--format", "json"], capture_output=True, text=True,
                          check=False)
    if done.returncode:
        sys.exit(done.stderr)
    # "config" writes a $ as $$, so that its output can be used as a compose file again.
    service = json.loads(done.stdout.replace("$$", "$"))["services"]["engine"]
    assert service["runtime"] == "habana" and service["image"] in state["images"]
    name = service["container_name"]
    if name in state["containers"]:
        stop(state["containers"][name])
    command = [part.replace("/models/", service["volumes"][0]["source"] + "/") for part in service["command"]]
    port = service["ports"][0]["published"]
    log = f"{STATE}.{name}.log"
    with open(log, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "sagrada", *command, "--device", "cpu", "--enforce-eager", "--port", port, "--host",
             "127.0.0.1", "--block-size", "16"], stdout=handle, stderr=handle, start_new_session=True,
            env={**os.environ, **{k: str(v) for k, v in service["environment"].items()}, "SAGRADA_CPU_KV_GB": "0.2"})
    state["containers"][name] = {"pid": process.pid, "log": log, "runtime": "habana", "image": service["image"],
                                 "env": [f"{k}={v}" for k, v in service["environment"].items()]}


def compose(arguments: list[str], state: dict) -> None:
    if arguments == ["version"]:
        return
    options, action = arguments[:4], arguments[4]
    if action == "up":
        start(options, state)
        save(state)
    else:
        values = dict(line.split("=", 1) for line in open(options[1], encoding="utf-8").read().splitlines()
                      if "=" in line and not line.startswith("#"))
        container = state["containers"].get(values["CONTAINER_NAME"])
        if container:
            stop(container)
        if action == "down":
            state["containers"].pop(values["CONTAINER_NAME"], None)
            save(state)


def inspect(template: str, name: str, state: dict) -> None:
    container = state["containers"].get(name)
    if container is None:
        sys.exit(f"no such container: {name}")
    print({
        "{{.State.Running}}": str(status(container) == "running").lower(),
        "{{.State.Status}}": status(container),
        "{{.RestartCount}}": "0",
        "{{.Name}}": f"/{name}",
        "{{.HostConfig.Runtime}}": container["runtime"],
        "{{range .Config.Env}}{{println .}}{{end}}": "\n".join(container["env"]),
    }[template])


def main() -> None:
    command, *rest = sys.argv[1:]
    state = load()
    if command == "info":
        print("runc\nhabana\nio.containerd.runc.v2" if rest else "ok")
    elif command == "compose":
        compose(rest, state)
    elif command == "ps" and rest == ["-q"]:
        print("\n".join(name for name, c in state["containers"].items() if status(c) == "running"))
    elif command == "ps":
        print("\n".join(f"{name}  {c['image']}  {status(c)}" for name, c in state["containers"].items()))
    elif command == "inspect":
        inspect(rest[1], rest[2], state)
    elif command == "image":
        if rest[1] not in state["images"]:
            sys.exit(1)
    elif command == "build":
        state["images"].append(rest[rest.index("-t") + 1])
        state["builds"] = state.get("builds", 0) + 1
        save(state)
    elif command == "logs":
        with open(state["containers"][rest[-1]]["log"], encoding="utf-8") as handle:
            print("".join(handle.readlines()[-int(rest[rest.index("--tail") + 1]):]), end="")
    elif command == "run":
        image = next(part for part in rest if part in state["images"])
        state.setdefault("runs", []).append(rest)
        save(state)
        if "--entrypoint" in rest:
            folder = next((part[:-len(":/reports")] for part in rest if part.endswith(":/reports")), "")
            arguments = [re.sub("^/reports/", f"{folder}/", part) for part in rest[rest.index(image) + 1:]]
            os.execv(sys.executable, [sys.executable, "-m", "sagrada", *arguments])
        if state.get("reports"):
            folder = next(part for part in rest if part.endswith(":/reports"))[:-len(":/reports")]
            name = os.path.basename(rest[rest.index("--json") + 1])
            with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                handle.write("{}")
    else:
        sys.exit(f"the fake docker does not know {command!r}")


if __name__ == "__main__":
    main()
