"""The API process's handle on the engine process."""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
from typing import AsyncIterator, Callable

from sagrada.config import EngineConfig
from sagrada.core.params import OverloadedError
from sagrada.core.scheduler import TokenEvent
from sagrada.core.sequence import EngineRequest
from sagrada.core.service import engine_main
from sagrada.log import get_logger

logger = get_logger(__name__)


class EngineDead(RuntimeError):
    """The engine is not (or no longer) able to serve requests."""


def _descendants(pid: int) -> list[int]:
    """All processes below ``pid``: with several cards the engine has one worker per card."""
    parents = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as handle:
                    parents[int(entry)] = int(handle.read().rpartition(")")[2].split()[1])
            except OSError:  # it has just ended
                pass
    found, frontier = [], [pid]
    while frontier:
        frontier = [child for child, parent in parents.items() if parent in frontier]
        found += frontier
    return found


def _private_memory(pid: int) -> int:
    """Bytes that belong to this process alone. Files mapped into memory, like the weights, do not count."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class Places:
    """The places one request holds in the queue, from its arrival until its answer is complete."""

    def __init__(self, client: "EngineClient", count: int):
        self._client = client
        self._count = count
        client.taken += count

    def release(self) -> None:
        self._client.taken -= self._count
        self._count = 0


class EngineClient:

    def __init__(self, config: EngineConfig, on_death: Callable[[], None] | None = None):
        self.config = config
        self.info: dict | None = None
        self.stats = None
        self.failure: str | None = None
        self._on_death = on_death
        self.taken = 0  # places in the queue; more than there are streams while requests are being prepared
        self._streams: dict[str, asyncio.Queue] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._process = None
        self._watcher: asyncio.Task | None = None
        self._stopping = self._gone = False
        # When the engine was last heard of, and since when there has been something to do without interruption.
        self._last_sign = self._busy_since = time.monotonic()
        # Writing to a full pipe blocks, and that must not happen on the event loop.
        self._outbox: queue.SimpleQueue = queue.SimpleQueue()

    @property
    def ready(self) -> bool:
        return self.info is not None and self.failure is None and not self._stopping

    @property
    def stalled_for(self) -> float:
        """Seconds the engine has been silent although it has work. It reports after every step, so while requests are
        in progress a long silence means that a step does not come back."""
        if not self.ready or not self._streams:
            return 0.0
        return time.monotonic() - max(self._last_sign, self._busy_since)

    # --- life cycle ----------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Starts the engine process. Must run inside the event loop that will serve requests."""
        self._loop = asyncio.get_running_loop()
        context = mp.get_context("spawn")
        self._connection, remote = context.Pipe(duplex=True)
        level = os.environ.get("SAGRADA_LOG_LEVEL", "INFO")
        # Not a daemon: with several cards it has child processes of its own.
        self._process = context.Process(target=engine_main, name="sagrada-engine",
                                        args=(self.config.to_json(), remote, level))
        self._process.start()
        remote.close()
        threading.Thread(target=self._read, name="engine-reader", daemon=True).start()
        threading.Thread(target=self._write, name="engine-writer", daemon=True).start()
        self._watcher = asyncio.create_task(self._watch())

    def _read(self) -> None:
        try:
            while True:
                message = self._connection.recv()
                self._last_sign = time.monotonic()
                self._loop.call_soon_threadsafe(self._dispatch, message)
        except (EOFError, OSError):
            pass
        except RuntimeError:  # the loop is closed
            return
        self._outbox.put(None)
        self._process.join(timeout=30)
        try:
            self._loop.call_soon_threadsafe(self._engine_gone)
        except RuntimeError:
            pass

    def _write(self) -> None:
        try:
            while (message := self._outbox.get()) is not None:
                self._connection.send(message)
        except OSError:
            pass  # the reader notices as well and deals with it

    async def _watch(self) -> None:
        """Ends the engine if it is stuck. A card or a driver that hangs never reports an error, it just stays silent;
        without this the server would accept requests forever and answer none."""
        limit = self.config.stall_timeout
        while limit and not self._gone:
            await asyncio.sleep(1.0)
            if self.stalled_for <= limit:
                continue
            self.failure = (f"no progress for {limit:.0f} s: a card or its driver hangs. The stack traces of the "
                            "engine are in the log above")
            await asyncio.to_thread(self._dump_and_kill)
            # A process that hangs inside the driver may not even die now. Do not wait for it.
            self._engine_gone()

    def _dump_and_kill(self) -> None:
        """Lets every engine process write down where it is stuck, then kills them."""
        processes = [*_descendants(self._process.pid), self._process.pid]
        for number, pause in ((signal.SIGUSR1, 2.0), (signal.SIGKILL, 1.0)):
            for pid in processes:
                try:
                    os.kill(pid, number)
                except OSError:
                    pass
            time.sleep(pause)

    def _engine_gone(self) -> None:
        if self._stopping or self._gone:
            return
        self._gone = True
        if self.failure is None:
            self.failure = f"the engine process ended with exit code {self._process.exitcode}"
        logger.error("engine lost: %s", self.failure)
        self.end_streams("the engine stopped unexpectedly")
        if self._on_death is not None:
            self._on_death()

    def end_streams(self, reason: str) -> None:
        """Ends all requests in progress with an error the client can understand."""
        for stream in self._streams.values():
            stream.put_nowait(EngineDead(reason))

    async def stop(self) -> None:
        self._stopping = True
        if self._watcher is not None:
            self._watcher.cancel()
        if self._process is None or self._gone:
            return
        if self.info is None:  # still loading: nothing to finish, and it would not listen anyway
            self._process.terminate()
        self._outbox.put(("stop",))
        await asyncio.to_thread(self._process.join, 60)
        if self._process.is_alive():
            logger.warning("the engine did not stop in time and is terminated")
            self._process.kill()
            await asyncio.to_thread(self._process.join, 10)

    def memory(self) -> dict[str, int]:
        """Private host memory of this process, the engine, and the workers of a multi-card engine together."""
        sizes = {"api": _private_memory(os.getpid())}
        if self._process is not None and self._process.pid is not None:
            sizes["engine"] = _private_memory(self._process.pid)
            if self.config.tensor_parallel_size > 1:
                sizes["cards"] = sum(_private_memory(pid) for pid in _descendants(self._process.pid))
        return sizes

    # --- requests ------------------------------------------------------------------------------------------------

    def _dispatch(self, message: tuple) -> None:
        kind, *payload = message
        if kind == "events":
            for event in payload[0]:
                stream = self._streams.get(event.request_id)
                if stream is not None:  # the client may have left in the meantime
                    stream.put_nowait(event)
        elif kind == "stats":
            self.stats = payload[0]
        elif kind == "rejected":
            stream = self._streams.get(payload[0])
            if stream is not None:
                stream.put_nowait(payload[1])
        elif kind == "ready":
            self.info = payload[0]
            logger.info("ready to serve requests")
        elif kind == "fatal":
            self.failure = payload[0]

    def check_ready(self) -> None:
        if not self.ready:
            raise EngineDead("the engine stopped" if self.failure else "the model is still loading")

    def reserve(self, sequences: int) -> Places:
        """Places for a request, or a refusal, before any work is spent on it and any part of the answer is out."""
        self.check_ready()
        limit = self.config.max_waiting
        if limit and self.taken + sequences > self.config.max_num_seqs + limit:
            raise OverloadedError(f"the server is overloaded: {self.taken} requests are in progress")
        return Places(self, sequences)

    async def generate(self, request: EngineRequest) -> AsyncIterator[list[TokenEvent]]:
        """Yields the request's tokens, all that have arrived at a time. Leaving the iterator early aborts it."""
        if not self.ready:
            raise EngineDead("the engine is not available")
        stream: asyncio.Queue = asyncio.Queue()
        if not self._streams:
            self._busy_since = time.monotonic()
        self._streams[request.request_id] = stream
        finished = False
        try:
            self._outbox.put(("add", request))
            while not finished:
                items = [await stream.get()]
                while not stream.empty():
                    items.append(stream.get_nowait())
                failure = next((item for item in items if isinstance(item, Exception)), None)
                if failure is not None:
                    finished = True
                    raise failure
                finished = items[-1].finish_reason is not None
                yield items
        finally:
            del self._streams[request.request_id]
            if not finished:
                self._outbox.put(("abort", request.request_id))

    def reset_prefix_cache(self) -> None:
        self._outbox.put(("reset_prefix_cache",))
