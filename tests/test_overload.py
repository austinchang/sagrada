"""More requests than the queue holds, clients that hang, streams that wait: nobody else may notice."""
import asyncio
import contextlib
import json
import socket
import threading
import time

import aiohttp
import pytest
from served import KEY, Server, gone

import sagrada.server.app as app
from sagrada.server.app import _drop_dead_clients, _EventStream

RUNNING, WAITING = 4, 12


@pytest.fixture(scope="module")
def server():
    running = Server("--max-num-seqs", str(RUNNING), "--max-waiting", str(WAITING), "--max-model-len", "4096",
                     "--shutdown-timeout", "2")
    yield running
    running.stop()


def body(**options) -> dict:
    return {"messages": [{"role": "user", "content": "Hello there"}], "max_tokens": 40, "ignore_eos": True,
            "temperature": 0, **options}


def burst(server, count: int, **options) -> tuple[list[tuple[int, str | None]], list[float]]:
    """Sends all requests at the same moment; returns (status, Retry-After) of each and the load seen meanwhile."""
    loads = []

    async def ask(session, number: int) -> tuple[int, str | None]:
        path = "/v1/completions" if number % 2 else "/v1/chat/completions"
        request = body(stream=number % 3 == 0, **options)
        if number % 2:
            request["prompt"] = request.pop("messages")[0]["content"]
        async with session.post(server.url + path, json=request) as response:
            text = await response.text()
            assert "error" not in text or response.status != 200, text
            return response.status, response.headers.get("Retry-After")

    async def observe(session) -> None:
        while True:
            async with session.get(server.url + "/metrics") as response:
                lines = (await response.text()).splitlines()
            loads.append(sum(float(line.split()[-1]) for line in lines
                             if line.startswith(("sagrada_requests_running{", "sagrada_requests_waiting{"))))
            await asyncio.sleep(0.02)

    async def run() -> list[tuple[int, str | None]]:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), trust_env=False,
                                         headers={"Authorization": f"Bearer {KEY}"}) as session:
            observer = asyncio.ensure_future(observe(session))
            try:
                return await asyncio.gather(*(ask(session, number) for number in range(count)))
            finally:
                observer.cancel()

    return asyncio.run(run()), loads


def test_a_burst_is_cut_off_exactly(server):
    for _ in range(3):  # a place that is not given back would be missing the next time
        answers, loads = burst(server, 300)
        accepted = [status for status, _ in answers if status == 200]
        refused = [(status, retry) for status, retry in answers if status != 200]
        assert len(accepted) >= RUNNING + WAITING and refused and set(refused) == {(503, "5")}
        assert max(loads) <= RUNNING + WAITING
        full, _ = burst(server, RUNNING + WAITING)
        assert [status for status, _ in full] == [200] * (RUNNING + WAITING)
    # Several answers or prompts in one request need as many places.
    assert server.post("/v1/chat/completions", **body(n=8)).status_code == 200
    assert server.post("/v1/completions", prompt=["a"] * 17, max_tokens=2).status_code == 503
    assert server.post("/v1/completions", prompt=[[5, 6]] * 16, max_tokens=2).status_code == 200
    assert "Traceback" not in server.log


def raw_request(server, **options) -> bytes:
    content = json.dumps(body(**options)).encode()
    return (f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(content)}\r\n\r\n").encode() + content


def hang(server, count: int) -> list[socket.socket]:
    """Clients that never read their answer, which is longer than what fits into the buffers in between."""
    clients = []
    for _ in range(count):
        client = socket.socket()
        client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        client.connect(("127.0.0.1", server.port))
        client.sendall(raw_request(server, stream=True, max_tokens=1000))
        clients.append(client)
    return clients


def test_hanging_clients_hold_up_nobody(server):
    """Some never read their answer, some never finish their request, some vanish in the middle."""
    hanging = hang(server, 6)
    for _ in range(3):
        hanging.append(socket.create_connection(("127.0.0.1", server.port)))
        hanging[-1].sendall(raw_request(server)[:-30])
    assert burst(server, RUNNING)[0] == [(200, None)] * RUNNING
    for number, client in enumerate(hanging):
        if number % 2:  # reset instead of an orderly end
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
        client.close()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and server.metric("requests_running") + server.metric("requests_waiting"):
        time.sleep(0.1)
    assert burst(server, RUNNING + WAITING)[0] == [(200, None)] * (RUNNING + WAITING)
    assert "Traceback" not in server.log


def test_hanging_clients_do_not_stop_the_shutdown():
    server = Server("--shutdown-timeout", "2", "--max-model-len", "4096")
    clients = hang(server, 3)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and server.metric("generated_tokens_total") < 500:
        time.sleep(0.1)
    children, started = server.children(), time.monotonic()
    server.stop()
    assert time.monotonic() - started < 30
    assert children and gone(children)
    for client in clients:
        client.close()


def test_connections_nobody_is_on_are_closed(monkeypatch):
    monkeypatch.setattr(app, "CLIENT_TIMEOUT_S", 5)
    with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as listener:
        _drop_dead_clients(listener)
        with contextlib.closing(socket.create_connection(listener.getsockname())):  # reads nothing
            accepted, _ = listener.accept()
            assert accepted.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            with contextlib.closing(accepted), pytest.raises(TimeoutError):  # raised by the kernel: ETIMEDOUT
                started = time.monotonic()
                while time.monotonic() - started < 30:
                    accepted.sendall(b"x" * 2**20)
            assert 4 < time.monotonic() - started < 20


def test_waiting_streams_show_signs_of_life(monkeypatch):
    monkeypatch.setattr(app, "KEEP_ALIVE_S", 0.05)
    ended = []

    async def events():
        for wait in (0.0, 0.01, 0.01, 0.3, 0.0):
            await asyncio.sleep(wait)
            yield b"data: x\n\n"

    async def deliver(disconnect_at_once: bool) -> list[bytes]:
        stream, sent = _EventStream(events()), []
        stream.on_end = lambda: ended.append(threading.get_ident())

        async def receive() -> dict:
            if not disconnect_at_once:
                await asyncio.sleep(60)
            return {"type": "http.disconnect"}

        async def send(message) -> None:
            sent.append(message)

        await stream({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        await asyncio.sleep(0.15)  # nothing may follow the end
        assert disconnect_at_once or sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
        return [message["body"] for message in sent[1:-1]]

    parts = asyncio.run(deliver(False))
    assert parts[:3] == [b"data: x\n\n"] * 3 and parts[-2:] == [b"data: x\n\n"] * 2
    assert 3 <= parts.count(b": keep-alive\n\n") == len(parts) - 5 <= 7
    asyncio.run(deliver(True))
    assert len(ended) == 2
