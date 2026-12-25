"""``sagrada doctor``: is this machine fit to serve?

Runs the real engine on small random models on the cards and compares every token with the plain CPU implementation.
Each check has its own process and a time limit, so a crash or a hang in a driver becomes a line in the report
instead of the end of it.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import multiprocessing as mp
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from sagrada import __version__
from sagrada.config import EngineConfig, prepare_hpu_environment
from sagrada.log import failure_text, setup_logging

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
BUSY_MIB = 4096
TIMEOUT_S = 3600


@dataclass
class Check:
    name: str
    status: str
    detail: str
    data: dict = field(default_factory=dict)


# --- machine ---------------------------------------------------------------------------------------------------------


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _settings() -> dict[str, str]:
    """Environment variables that change how the card or the host behaves. No keys."""
    prefixes = ("PT_", "HABANA_", "HCCL_", "LOG_LEVEL_", "SAGRADA_", "ENABLE_", "FUSER_", "OMP_", "TCMALLOC_",
                "LD_PRELOAD")
    return {key: value for key, value in sorted(os.environ.items()) if key.startswith(prefixes) and "KEY" not in key}


def query_cards() -> tuple[list[dict] | None, str]:
    """The cards ``hl-smi`` sees, or None and the reason why it cannot say."""
    if shutil.which("hl-smi") is None:
        return None, "hl-smi is not installed here"
    fields = ("index", "module_id", "driver_version", "memory.used", "memory.total")
    try:
        done = subprocess.run(["hl-smi", "-Q", ",".join(fields), "-f", "csv,noheader"], capture_output=True, text=True,
                              timeout=60, check=True)
    except subprocess.CalledProcessError as error:
        said = (error.stderr or error.stdout or "").strip().splitlines()
        return None, f"hl-smi failed with code {error.returncode}: {said[-1][:200] if said else 'it said nothing'}"
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"hl-smi failed: {error}"
    cards = []
    for line in done.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == len(fields) and parts[0].isdigit():
            used, total = (int(re.sub(r"\D", "", part) or 0) for part in parts[3:])
            cards.append({"index": int(parts[0]), "module": parts[1], "driver": parts[2], "used_mib": used,
                          "total_mib": total})
    return cards, ""


def check_machine(device: str) -> list[Check]:
    bridge = None
    if importlib.util.find_spec("habana_frameworks") is not None:
        bridge = _version("habana-torch-plugin") or "of unknown version"
    versions = {"sagrada": __version__, "python": platform.python_version(), "torch": _version("torch"),
                "bridge": bridge, "transformers": _version("transformers"), "xgrammar": _version("xgrammar"),
                "kernel": platform.release(), "system": platform.platform()}
    checks = [Check("software", PASS, f"sagrada {__version__}, torch {versions['torch']}, bridge {bridge or 'none'}",
                    {"versions": versions, "settings": _settings()})]
    if device == "cpu":
        return checks
    if bridge is None:
        checks.append(Check("bridge", FAIL if device == "hpu" else SKIP,
                            "habana_frameworks is not installed: not an Intel Gaudi PyTorch image"))
    cards, reason = query_cards()
    if cards is None:
        checks.append(Check("cards", WARN if bridge else SKIP, f"{reason}; the cards were not listed"))
    elif not cards:
        checks.append(Check("cards", FAIL, "hl-smi lists no card"))
    else:
        busy = [card["index"] for card in cards if card["used_mib"] > BUSY_MIB]
        text = ", ".join(f"#{c['index']} module {c['module']}: {c['used_mib']}/{c['total_mib']} MiB" for c in cards)
        checks.append(Check("cards", WARN if busy else PASS,
                            text + (f" - already in use: {busy}" if busy else ""), {"cards": cards}))
        driver = cards[0]["driver"]
        if bridge:
            same = driver.startswith(".".join(bridge.split(".")[:3]))
            checks.append(Check("driver", PASS if same else WARN, f"driver {driver}, bridge {bridge}" + (
                "" if same else ": driver and container should be the same release")))
    shared = shutil.disk_usage("/dev/shm").total / 2**30
    checks.append(Check("shared memory", PASS if shared >= 1 else WARN,
                        f"/dev/shm has {shared:.1f} GiB" + ("" if shared >= 1 else "; start the container with "
                                                            "--ipc=host")))
    return checks


# --- checks that run in their own process ----------------------------------------------------------------------------


def _child(target: Callable, arguments: tuple, connection) -> None:
    os.environ.setdefault("SAGRADA_LOG_LEVEL", "WARNING")
    setup_logging("doctor")
    try:
        connection.send(("ok", target(*arguments)))
    except BaseException as error:  # noqa: BLE001 - reported by the parent
        connection.send(("error", failure_text(error)))


def _isolated(name: str, target: Callable, *arguments) -> tuple[dict | None, Check | None]:
    """Runs ``target`` in a new process. Returns its result or the check that describes why there is none."""
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(target, arguments, sender), name=name)
    process.start()
    sender.close()
    try:
        if not receiver.poll(TIMEOUT_S):
            return None, Check(name, FAIL, f"no result after {TIMEOUT_S} s; the process was stopped")
        kind, payload = receiver.recv()
    except EOFError:
        process.join(30)
        return None, Check(name, FAIL, f"the process died with exit code {process.exitcode}")
    finally:
        process.join(30)
        if process.is_alive():
            process.kill()
            process.join(10)
    if kind == "error":
        return None, Check(name, FAIL, _gist(payload), {"error": payload})
    return payload, None


def _gist(text: str, limit: int = 400) -> str:
    """What an exception says, out of a traceback. Its last line can be a remark that helps nobody."""
    lines = text.strip().splitlines()
    begins = [index for index, line in enumerate(lines) if re.match(r"[A-Za-z_][\w.]*(Error|Exception|Failed|Exit|Interrupt"
                                                                    r"|Unsupported)\b", line)]
    said = [line.strip() for line in lines[begins[-1] if begins else -1:]]
    said = [line for line in said if line and not line.startswith(("Set TORCHDYNAMO_VERBOSE", "For even more", "You can"))]
    gist = " ".join(said) or lines[-1]
    return gist if len(gist) <= limit else f"{gist[:limit]} ..."


def _kernels(device: str) -> dict:
    config = EngineConfig(model="-", device=device)
    prepare_hpu_environment(config)
    from sagrada.backend.runtime import HpuRuntime, create_runtime
    from sagrada.backend.selfcheck import check_graphs, check_kernels, check_sampling

    settings = _settings()
    runtime = create_runtime(config)
    kernels = runtime.kernels
    if isinstance(runtime, HpuRuntime):
        from sagrada.backend.hpu_kernels import HpuKernels
        runtime.kernels = kernels = HpuKernels()
    reports = {(report.kernel, report.case): report for report in check_graphs(runtime)}
    for report in check_kernels(runtime, kernels):
        reports[(report.kernel, report.case)] = report
    for report in check_sampling(runtime, vocab_size=151936):
        reports[(report.kernel, report.case)] = report
    return {"runtime": runtime.describe(), "settings": settings,
            "kernels": [asdict(report) for report in reports.values()]}


_PROMPTS = (1, 60, 128, 129, 300, 500)
_OUTPUT = 24
_ALTERNATIVES = 20


def _small_engine(model: str, options: dict):
    from sagrada.core.engine import Engine
    return Engine(EngineConfig(model=model, max_model_len=1024, max_num_seqs=4, max_num_batched_tokens=512,
                               max_prefill_seqs=2, num_kv_blocks=65, **options).validate())


def _serve(engine, prompts: dict[str, list[int]], logprobs: int | None) -> tuple[dict, dict]:
    """Overlapping greedy requests. Returns the tokens and, if asked for, the best alternatives at every step."""
    from sagrada.core.params import SamplingParams
    from sagrada.core.sequence import EngineRequest

    outputs: dict[str, list[int]] = {key: [] for key in prompts}
    tables: dict[str, list[dict[int, float]]] = {key: [] for key in prompts}
    waiting = list(prompts.items())
    while waiting or engine.has_work:
        if waiting:
            key, tokens = waiting.pop(0)
            engine.add_request(EngineRequest(key, tokens, SamplingParams(
                max_tokens=_OUTPUT, temperature=0.0, ignore_eos=True, logprobs=logprobs), 0))
        for _ in range(3 if waiting else 1):
            for event in engine.step():
                if event.error:
                    raise RuntimeError(f"request {event.request_id}: {event.error}")
                outputs[event.request_id].append(event.token)
                if event.logprobs is not None:
                    tables[event.request_id].append(dict(event.logprobs.top))
    return outputs, tables


def _step_time(engine, prompt: list[int]) -> float:
    """Milliseconds between two tokens of a single sequence: the cost of a step without any real work in it."""
    from sagrada.core.params import SamplingParams
    from sagrada.core.sequence import EngineRequest

    engine.add_request(EngineRequest("timing", prompt, SamplingParams(max_tokens=300, temperature=0.0,
                                                                      ignore_eos=True), 0))
    gaps, last = [], None
    while engine.has_work:
        if engine.step():
            now = time.perf_counter()
            if last is not None:
                gaps.append(now - last)
            last = now
    return 1e3 * statistics.median(gaps[20:])


def _run_on_card(model: str, options: dict) -> dict:
    """Everything that happens on the card under test. What it means is decided elsewhere."""
    prepare_hpu_environment(EngineConfig(model=model, **options))
    from sagrada.tools.synthetic import VOCAB

    engine = _small_engine(model, options)
    before = _compilations(engine)
    prompts = {str(n): [3 + (n * 31 + i * i * 7 + i) % (VOCAB - 3) for i in range(n)] for n in _PROMPTS}
    prompts["again"] = prompts["500"]  # served from the prefix cache
    outputs, _ = _serve(engine, prompts, None)
    probed, tables = _serve(engine, prompts, _ALTERNATIVES)
    # Once more with nobody else around: decoding a single sequence uses graphs of its own.
    alone = {"alone": prompts["300"]}
    outputs.update(_serve(engine, alone, None)[0])
    more, more_tables = _serve(engine, alone, _ALTERNATIVES)
    probed.update(more)
    tables.update(more_tables)
    prompts.update(alone)
    step_ms = _step_time(engine, prompts["60"])
    after, stats = _compilations(engine), engine.stats()
    result = {"prompts": prompts, "outputs": outputs, "probed": probed, "tables": tables, "step_ms": step_ms,
              "device": engine.device.description, "warmup_s": engine.device.warmup["seconds"],
              "programs": engine.device.warmup["programs"], "late_compiles": stats.late_compiles,
              "late_graphs": None if before is None or after is None else after - before,
              "cached_tokens": stats.cached_prompt_tokens}
    engine.close()
    return result


# These only describe a part of a tensor that is there already. Nothing is computed, in a graph or outside.
_VIEWS = {"alias", "expand", "permute", "select", "slice", "split", "squeeze", "t", "transpose", "unsqueeze", "view"}


def _outside_of_graphs(model: str, options: dict) -> dict:
    """Operators the bridge cannot compile. It runs them on their own, which splits the graph and costs speed. With
    its fallback switched off it names them instead."""
    os.environ["PT_HPU_USE_EAGER_FALLBACK"] = "0"
    config = EngineConfig(model=model, max_model_len=512, max_num_seqs=2, max_num_batched_tokens=256,
                          max_prefill_seqs=1, num_kv_blocks=17, warmup=False, **options).validate()
    prepare_hpu_environment(config)
    from sagrada.backend import selfcheck
    from sagrada.runner.model_runner import ModelRunner

    selfcheck.check_graphs = selfcheck.check_kernels = selfcheck.check_sampling = lambda *_, **__: []
    runner = ModelRunner(config)
    runner.allocate(config.num_kv_blocks)
    found: dict[str, set[str]] = {}
    compiled = runner.programs.get

    def get(fn: Callable, *key) -> Callable:
        program = compiled(fn, *key)

        def call(*args):
            try:
                return program(*args)
            except Exception as error:  # noqa: BLE001
                # Releases differ: EagerFallback(node='topk_1', ...) or Eager fallback in nodes: ['topk_1:torch.ops...']
                names = re.findall(r"EagerFallback\(node='([^']+)'", str(error))
                names += re.findall(r"'(\w+):torch\.ops\.", str(error))
                if not names:
                    raise
                names = {re.sub(r"_\d+$", "", name) for name in names} - _VIEWS
                if names:
                    found.setdefault(fn.__name__, set()).update(names)
                return fn(*args)

        return call

    runner.programs.get = get
    runner.warm_all()
    return {name: sorted(operators) for name, operators in sorted(found.items())}


def _compilations(engine) -> int | None:
    runner = getattr(engine.executor, "runner", None)
    return None if runner is None else runner.runtime.graph_compilations()


class _Judge:
    """The CPU engine in fp32. It is asked, token by token, what it thinks of somebody else's output."""

    MISSING = 10.0

    def __init__(self, model: str, quantization: str):
        from sagrada.core.engine import Engine
        self.engine = Engine(EngineConfig(model=model, device="cpu", exec_mode="eager", dtype="float32",
                                          max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=512, block_size=16,
                                          num_kv_blocks=600, quantization=quantization))

    def tables(self, prompts: dict, outputs: dict) -> dict[tuple[str, int], dict[int, float]]:
        from sagrada.core.params import SamplingParams
        from sagrada.core.sequence import EngineRequest
        for key, tokens in prompts.items():
            for index in range(len(outputs[key])):
                self.engine.add_request(EngineRequest(f"{key}/{index}", tokens + outputs[key][:index], SamplingParams(
                    max_tokens=1, temperature=0.0, logprobs=_ALTERNATIVES), 0))
        found = {}
        while self.engine.has_work:
            for event in self.engine.step():
                key, _, index = event.request_id.rpartition("/")
                found[key, int(index)] = dict(event.logprobs.top)
        return found

    def token_loss(self, prompts: dict, outputs: dict) -> tuple[float, list[str]]:
        """How much worse than the best choice the tokens are: mean over all, and the places of the worst ones."""
        losses = {}
        for (key, index), table in self.tables(prompts, outputs).items():
            best = max(table.values())
            losses[f"{key}/{index}"] = min(self.MISSING, best - table.get(outputs[key][index], float("-inf")))
        worst = sorted((place for place, loss in losses.items() if loss > 0.3), key=lambda place: -losses[place])
        return statistics.fmean(losses.values()), worst[:5]

    def logprob_error(self, prompts: dict, outputs: dict, tables: dict) -> float:
        """Mean absolute difference of the log-probabilities."""
        differences = []
        for (key, index), expected in self.tables(prompts, outputs).items():
            floor = min(expected.values())
            for token, value in tables[key][index].items():
                # A token outside the judge's list has at most the lowest listed value.
                difference = abs(value - expected[token]) if token in expected else max(0.0, value - floor)
                differences.append(min(self.MISSING, difference))
        return statistics.fmean(differences)


def _judge(model: str, result: dict, quantization: str) -> dict:
    """Measures the card's deviation from fp32, and that of plain BF16 arithmetic on the host as the yardstick."""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"  # this process stays away from the cards
    prompts = result["prompts"]
    judge = _Judge(model, quantization)
    host = _small_engine(model, {"device": "cpu", "exec_mode": "eager", "dtype": "bfloat16",
                                 "quantization": quantization})
    host_outputs, host_tables = _serve(host, prompts, _ALTERNATIVES)
    loss, worst = judge.token_loss(prompts, result["outputs"])
    host_loss, _ = judge.token_loss(prompts, host_outputs)
    error = judge.logprob_error(prompts, result["probed"], result["tables"])
    host_error = judge.logprob_error(prompts, host_outputs, host_tables)
    return {"tokens": sum(map(len, result["outputs"].values())), "token_loss": loss, "host_token_loss": host_loss,
            "logprob_error": error, "host_logprob_error": host_error, "worst": worst,
            "accurate": loss <= 3 * host_loss + 0.1 and error <= 1.5 * host_error + 0.02}


# --- report ----------------------------------------------------------------------------------------------------------


def _kernel_checks(device: str) -> list[Check]:
    result, problem = _isolated("kernels", _kernels, device)
    if problem:
        return [problem]
    checks = [Check("device", PASS, ", ".join(f"{key} {value}" for key, value in result["runtime"].items()),
                    {**result["runtime"], "settings": result["settings"]})]
    for report in result["kernels"]:
        if report["kernel"] == "graph":  # nothing can take its place
            checks.append(Check("graphs", PASS if report["ok"] else FAIL,
                                f"{report['case']}: {report['detail'] or 'right'}", report))
            continue
        value = "did not run" if report["error"] is None else f"relative error {report['error']:.5f}"
        # A failing kernel is replaced by plain operators, so it costs speed, not correctness.
        cost = "" if report["ok"] or report["kernel"] != "mxfp4_moe" else "; --quantization mxfp4 cannot be used"
        checks.append(Check(f"kernel {report['kernel']}", PASS if report["ok"] else WARN,
                            f"{report['case']}: {value} {report['detail']}".strip() + cost, report))
    return checks


def _fallback_check(name: str, model: str, options: dict) -> Check:
    found, problem = _isolated(name, _outside_of_graphs, model, options)
    if problem:
        return Check(name, WARN, f"could not be checked: {problem.detail}", problem.data)
    if not found:
        return Check(name, PASS, "every operator is part of a compiled graph")
    return Check(name, WARN, "run outside of the compiled graphs, which costs speed: " + "; ".join(
        f"{', '.join(operators)} in {graph}" for graph, operators in found.items()), found)


def _engine_check(name: str, model: str, options: dict) -> Check:
    check = _measure(name, model, options)
    if check.status == FAIL:
        # Whoever has to find the cause is probably not at this machine, so narrow it down right away.
        clues = {}
        for change, text in ((dict(exec_mode="eager"), "without the graph compiler"),
                             (dict(kernels="reference"), "with plain operators")):
            other = _measure(name, model, {**options, **change})
            clues[text] = {"status": other.status, "detail": other.detail}
            check.detail += f"; {text}: {'also fails' if other.status == FAIL else 'right'}"
        check.data["clues"] = clues
    return check


def _measure(name: str, model: str, options: dict) -> Check:
    result, problem = _isolated(name, _run_on_card, model, options)
    if problem:
        return problem
    verdict, problem = _isolated(name, _judge, model, result, options.get("quantization", "auto"))
    if problem:
        return problem
    data = {**{key: value for key, value in result.items() if key not in ("prompts", "outputs", "probed", "tables")},
            **verdict}
    detail = (f"logprob error {verdict['logprob_error']:.3f} (host {verdict['host_logprob_error']:.3f}), "
              f"{result['programs']} programs in {result['warmup_s']:.0f} s, {result['step_ms']:.2f} ms per step")
    status = PASS
    if result["late_compiles"] or result["late_graphs"]:
        status = WARN
        detail += f", {result['late_graphs'] or result['late_compiles']} graphs compiled after warm-up"
    if not verdict["accurate"]:
        status = FAIL
        detail += (f", token loss {verdict['token_loss']:.3f} (host {verdict['host_token_loss']:.3f}), worst at "
                   f"{verdict['worst']}")
    return Check(name, status, detail, data)


def run_checks(device: str, cards: int, families: list[str], report: Callable[[Check], None]) -> list[Check]:
    checks: list[Check] = []

    def add(*new: Check) -> None:
        checks.extend(new)
        for check in new:
            report(check)

    add(*check_machine(device))
    if any(check.status == FAIL for check in checks):
        return checks
    kernels = _kernel_checks(device)
    add(*kernels)
    if not families or kernels[0].status == FAIL:
        return checks
    on_card = kernels[0].data["device"] != "cpu"
    with tempfile.TemporaryDirectory(prefix="sagrada-doctor-") as root:
        result, problem = _isolated("test models", _write_models, root)
        if problem:
            add(problem)
            return checks
        for family in families:
            add(_engine_check(f"engine, {family} model", result[family], {"device": device}))
            if on_card:
                add(_fallback_check(f"operators, {family} model", result[family], {"device": device}))
            if family in ("moe", "qwen4", "glm-5"):
                add(_engine_check(f"engine, {family} model in fp8", result[family],
                                  {"device": device, "quantization": "fp8"}))
            if family == "gpt-oss" and not any(check.name == "kernel mxfp4_moe" and check.status != PASS
                                               for check in kernels):
                add(_engine_check("engine, gpt-oss model in mxfp4", result[family],
                                  {"device": device, "quantization": "mxfp4"}))
            if cards > 1:
                add(_engine_check(f"{cards} cards, {family} model", result[family],
                                  {"device": device, "tensor_parallel_size": cards}))
    return checks


def _write_models(root: str) -> dict[str, str]:
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    from sagrada.tools.synthetic import FAMILIES, write_checkpoint
    return {family: write_checkpoint(os.path.join(root, family), family) for family in FAMILIES}


def main(args: argparse.Namespace) -> int:
    started = time.time()
    colors = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m", SKIP: "\033[90m"} if os.isatty(1) else {}

    def show(check: Check) -> None:
        mark = f"{colors.get(check.status, '')}{check.status}{chr(27) + '[0m' if colors else ''}"
        print(f"[{mark}] {check.name}: {check.detail}", flush=True)

    checks = run_checks(args.device, args.cards, [] if args.quick else args.models, show)
    counts = {status: sum(check.status == status for check in checks) for status in (PASS, WARN, FAIL, SKIP)}
    print(f"\n{counts[PASS]} passed, {counts[WARN]} warnings, {counts[FAIL]} failed "
          f"({time.time() - started:.0f} s)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "summary": counts,
                       "checks": [asdict(check) for check in checks]}, handle, indent=1, ensure_ascii=False)
        print(f"report written to {args.json}")
    return 1 if counts[FAIL] else 0
