"""The engine in its own process.

HTTP handling, tokenisation and text processing stay in the API process. Python runs one thread at a time, so sharing
a process would make every request compete with the loop that keeps the cards busy.
"""
from __future__ import annotations

import os
import signal
import time

from sagrada.config import EngineConfig, prepare_hpu_environment
from sagrada.core.executor import exit_with_parent
from sagrada.core.params import RequestError
from sagrada.core.sequence import FinishReason
from sagrada.log import dump_stacks_on_signal, failure_text, get_logger, setup_logging

logger = get_logger(__name__)

STATS_INTERVAL_S = 0.5


def engine_main(config_json: str, connection, log_level: str) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the API process decides when to stop
    setup_logging("engine", log_level)
    dump_stacks_on_signal()
    exit_with_parent()
    try:
        config = EngineConfig.from_json(config_json)
        prepare_hpu_environment(config)
        _serve(config, connection)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        logger.warning("the API process is gone, stopping")
        os._exit(1)
    except BaseException as error:  # noqa: BLE001 - the reason must reach the API process
        try:
            connection.send(("fatal", failure_text(error)))
            connection.close()
        except OSError:
            logger.error("the engine stopped: %s", failure_text(error))
        # Not a normal exit: that would wait for worker processes which may hang in a collective operation.
        os._exit(1)


def _serve(config: EngineConfig, connection) -> None:
    from sagrada.core.engine import Engine

    engine = Engine(config)
    engine.executor.load_guides()
    connection.send(("ready", {"max_model_len": engine.max_model_len, "vocab_size": engine.spec.vocab_size,
                               "eos_token_ids": engine.spec.eos_token_ids, "num_blocks": engine.device.num_blocks,
                               "device": engine.device.description, "warmup": engine.device.warmup}))
    last_stats = 0.0
    while True:
        # Block while idle; otherwise only pick up what has already arrived.
        while connection.poll(0 if engine.has_work else None):
            if not _handle(engine, connection, connection.recv()):
                engine.close()
                return
        events = engine.step()
        if events:
            connection.send(("events", events))
        now = time.monotonic()
        if now - last_stats > STATS_INTERVAL_S or not engine.has_work:
            last_stats = now
            connection.send(("stats", engine.stats()))


def _handle(engine, connection, message: tuple) -> bool:
    """Processes one message from the API process; returns False if the engine should stop."""
    kind, *payload = message
    if kind == "add":
        request = payload[0]
        try:
            engine.add_request(request)
        except RequestError as error:
            connection.send(("rejected", request.request_id, error))
        except Exception as error:  # noqa: BLE001 - one odd request must not cost everybody else a restart
            logger.exception("request %s could not be accepted", request.request_id)
            engine.abort_request(request.request_id)
            connection.send(("rejected", request.request_id, RuntimeError(f"{type(error).__name__}: {error}")))
    elif kind == "abort":
        engine.abort_request(payload[0], FinishReason.ABORT)
    elif kind == "reset_prefix_cache":
        engine.reset_prefix_cache()
    elif kind == "stop":
        return False
    else:
        raise ValueError(f"unknown message {kind!r}")
    return True
