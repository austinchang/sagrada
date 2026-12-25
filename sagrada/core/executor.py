"""Runs step plans on one card in this process, or on several cards with one worker process each."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

from sagrada.config import EngineConfig, prepare_hpu_environment, rank_environment
from sagrada.core.plan import BatchResult, StepPlan
from sagrada.log import dump_stacks_on_signal, failure_text, get_logger, setup_logging

logger = get_logger(__name__)


class ExecutorDied(RuntimeError):
    """A worker process ended or reported an error. The engine cannot continue."""
    operator_error = True  # the message already contains the worker's own report


@dataclass
class DeviceInfo:
    num_blocks: int
    warmup: dict
    description: dict


class InlineExecutor:
    """One card, driven from the engine's own process."""

    def __init__(self, config: EngineConfig):
        from sagrada.runner.model_runner import ModelRunner
        self.runner = ModelRunner(config)
        self._pending: deque = deque()
        self._prepared: queue.SimpleQueue = queue.SimpleQueue()

    def start(self) -> DeviceInfo:
        num_blocks = self.runner.available_blocks()
        self.runner.allocate(num_blocks)
        return DeviceInfo(num_blocks, self.runner.warmup(), self.runner.runtime.describe())

    def submit(self, plan: StepPlan) -> None:
        self._pending.extend(self.runner.execute(plan))

    def next_result(self) -> BatchResult:
        return self._pending.popleft().wait()

    def load_guides(self) -> None:
        """Gets ready for output constraints, in the background."""
        self.runner.host_sampler.guides.load()

    def prepare_guide(self, guide: tuple[str, str]) -> None:
        """Compiles an output constraint in the background; ``prepared_guides`` reports when it is done."""
        self.runner.host_sampler.guides.prepare(guide, self._prepared.put)

    def prepared_guides(self, timeout: float = 0.0) -> list[str]:
        keys = []
        try:
            if timeout:
                keys.append(self._prepared.get(timeout=timeout))
            while True:
                keys.append(self._prepared.get_nowait())
        except queue.Empty:
            return keys

    def late_compiles(self) -> int:
        return self.runner.late_compiles()

    def close(self) -> None:
        self.runner.close()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _worker_main(config_json: str, rank: int, port: int, commands, results, log_level: str) -> None:
    """Entry point of a worker process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    setup_logging(f"card{rank}", log_level)
    dump_stacks_on_signal()
    exit_with_parent()
    try:
        config = EngineConfig.from_json(config_json)
        os.environ.update(rank_environment(rank, config.tensor_parallel_size, port))
        prepare_hpu_environment(config)
        from sagrada.runner.model_runner import ModelRunner
        runner = ModelRunner(config, rank=rank, port=port)
        results.put(("available", rank, runner.available_blocks()))
        command, num_blocks = commands.get()
        if command != "allocate":
            return
        runner.allocate(num_blocks)
        warmup = runner.warmup()
        results.put(("ready", rank, (warmup, runner.runtime.describe())))
        # Waiting for a result must not keep the next plan from being issued, so it happens on its own thread.
        finished: queue.Queue = queue.Queue()

        def forward() -> None:
            try:
                while (item := finished.get()) is not None:
                    results.put(("result", rank, (item.wait(), runner.late_compiles())))
            except Exception as error:  # noqa: BLE001
                results.put(("error", rank, failure_text(error)))

        sender = threading.Thread(target=forward, name="results", daemon=True)
        sender.start()
        while True:
            command, payload = commands.get()
            if command == "stop":
                break
            if command == "load_guides":
                runner.host_sampler.guides.load()
                continue
            if command == "guide":
                runner.host_sampler.guides.prepare(payload, lambda key: results.put(("prepared", rank, key)))
                continue
            for pending in runner.execute(payload):
                finished.put(pending)
        finished.put(None)
        sender.join(timeout=30)
        runner.close()
    except Exception as error:  # noqa: BLE001 - everything has to reach the parent
        results.put(("error", rank, failure_text(error)))
        time.sleep(1)  # let the queue's feeder thread flush
        os._exit(1)


def exit_with_parent() -> None:
    """Ends this process if its parent disappears, so no card stays occupied by an orphan."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


class MultiCardExecutor:
    """One worker process per card. Plans go to all of them, results come from the first."""

    START_TIMEOUT_S = 6 * 3600.0

    def __init__(self, config: EngineConfig):
        context = mp.get_context("spawn")
        size = config.tensor_parallel_size
        self._commands = [context.Queue() for _ in range(size)]
        self._results = context.Queue()
        self._inbox: deque = deque()
        self._prepared: list[str] = []
        self._late_compiles = 0
        port = _free_port()
        level = os.environ.get("SAGRADA_LOG_LEVEL", "INFO")
        self._workers = [
            context.Process(target=_worker_main, name=f"sagrada-card{rank}",
                            args=(config.to_json(), rank, port, self._commands[rank], self._results, level))
            for rank in range(size)
        ]
        for worker in self._workers:
            worker.start()

    def _receive(self, expected: str, timeout: float | None = None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                kind, rank, payload = self._inbox.popleft() if self._inbox else self._results.get(timeout=1.0)
            except queue.Empty:
                dead = [w.name for w in self._workers if not w.is_alive()]
                if dead:
                    raise ExecutorDied(f"worker process {dead[0]} ended unexpectedly") from None
                if deadline is not None and time.monotonic() > deadline:
                    raise ExecutorDied(f"no {expected!r} message within {timeout:.0f} s") from None
                continue
            if kind == "error":
                raise ExecutorDied(f"card {rank} failed: {payload}")
            if kind == "prepared":
                self._prepared.append(payload)
            if kind == expected:
                return rank, payload

    def start(self) -> DeviceInfo:
        available = [self._receive("available", self.START_TIMEOUT_S)[1] for _ in self._workers]
        num_blocks = min(available)
        self._broadcast("allocate", num_blocks)
        ready = dict(self._receive("ready", self.START_TIMEOUT_S) for _ in self._workers)
        return DeviceInfo(num_blocks, *ready[0])

    def _broadcast(self, command: str, payload=None) -> None:
        for commands in self._commands:
            commands.put((command, payload))

    def submit(self, plan: StepPlan) -> None:
        self._broadcast("execute", plan)

    def next_result(self) -> BatchResult:
        _, (result, self._late_compiles) = self._receive("result")
        return result

    def load_guides(self) -> None:
        self._commands[0].put(("load_guides", None))  # only the first card samples

    def prepare_guide(self, guide: tuple[str, str]) -> None:
        self._commands[0].put(("guide", guide))

    def prepared_guides(self, timeout: float = 0.0) -> list[str]:
        try:
            while True:
                message = self._results.get(timeout=timeout) if timeout else self._results.get_nowait()
                timeout = 0.0
                if message[0] == "prepared":
                    self._prepared.append(message[2])
                else:
                    self._inbox.append(message)
        except queue.Empty:
            keys, self._prepared = self._prepared, []
            return keys

    def late_compiles(self) -> int:
        return self._late_compiles

    def close(self) -> None:
        self._broadcast("stop")
        for worker in self._workers:
            worker.join(timeout=30)
        for worker in self._workers:
            if worker.is_alive():
                logger.warning("%s did not stop in time and is terminated", worker.name)
                worker.terminate()
                worker.join(timeout=10)


def create_executor(config: EngineConfig):
    if config.tensor_parallel_size == 1:
        return InlineExecutor(config)
    if sys.platform != "linux":
        raise RuntimeError("tensor parallelism is only supported on Linux")
    return MultiCardExecutor(config)
