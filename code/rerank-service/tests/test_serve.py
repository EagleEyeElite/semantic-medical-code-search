"""The launcher, and the one property that justifies it: the port speaks HTTP/2.

No model is loaded here. A trivial ASGI app stands in for the service, because
what is under test is the server in front of it -- the piece uvicorn could not
provide.
"""

import asyncio
import os
import socket
import threading

import httpx
import pytest

from rerank.serve import KEEP_ALIVE_S, build_config, run


async def _echo(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    assert scope["type"] == "http"
    body = scope["http_version"].encode()
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"text/plain"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def served():
    """The launcher's server, on a free port, torn down after the test."""
    port = _free_port()
    loop = asyncio.new_event_loop()
    stop = None

    def _run():
        nonlocal stop
        asyncio.set_event_loop(loop)
        stop = asyncio.Event()

        async def trigger():
            await stop.wait()

        loop.run_until_complete(run(_echo, build_config("127.0.0.1", port), trigger))

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    deadline = 50
    while deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            deadline -= 1
            threading.Event().wait(0.1)
    yield f"http://127.0.0.1:{port}"
    loop.call_soon_threadsafe(stop.set)
    thread.join(timeout=10)
    loop.close()


def test_config_binds_where_it_is_told():
    config = build_config("0.0.0.0", 8090)
    assert config.bind == ["0.0.0.0:8090"]
    assert config.keep_alive_timeout == KEEP_ALIVE_S
    assert config.accesslog is None


def test_answers_http2_prior_knowledge(served):
    # What Node's http2 client and httpx(http2=True) do over cleartext: no
    # upgrade, the connection preface straight away.
    with httpx.Client(http1=False, http2=True) as client:
        r = client.get(served + "/")
    assert r.http_version == "HTTP/2"
    assert r.text == "2"


def test_still_answers_http1(served):
    # The old callers, and the tunnel's nginx, keep working unchanged.
    with httpx.Client(http1=True, http2=False) as client:
        r = client.get(served + "/")
    assert r.http_version == "HTTP/1.1"
    assert r.text == "1.1"


def test_main_accepts_uvicorn_spelling(monkeypatch):
    # Whatever starts the service says where it listens in uvicorn's
    # spelling; the launcher translates it for hypercorn.
    seen = {}

    async def fake_run(app, config, shutdown_trigger=None):
        seen["bind"] = config.bind

    import sys

    import rerank.serve as serve_module

    monkeypatch.setattr(serve_module, "run", fake_run)
    monkeypatch.setattr(serve_module, "_exit", lambda code: None)
    monkeypatch.setattr("rerank.pins.require", lambda: None)
    fake_main = type("M", (), {"app": object(), "stop_streams": staticmethod(lambda: None)})
    monkeypatch.setitem(sys.modules, "rerank.main", fake_main)
    serve_module.main(["--host", "0.0.0.0", "--port", "31162"])
    assert seen["bind"] == ["0.0.0.0:31162"]


def test_main_refuses_to_start_on_a_model_nobody_pinned(monkeypatch):
    """Before anything is started: the reason is the job's last line, which
    is what slurm-proxy logs and /system shows."""
    import rerank.serve as serve_module
    from rerank import pins

    pins._pins.cache_clear()
    monkeypatch.setenv("EMBED_MODELS", "model-a@1.0.0,model-b@1.0.0")
    monkeypatch.delenv("RERANK_MODELS_ALLOWED", raising=False)
    monkeypatch.delenv("MODEL_PINS", raising=False)
    with pytest.raises(SystemExit, match="refusing to start: MODEL_PINS is not set"):
        serve_module.main(["--port", "1"])
    monkeypatch.setenv("MODEL_PINS", f"model-a@1.0.0#1={'c' * 64}")
    pins._pins.cache_clear()
    with pytest.raises(SystemExit, match="refusing to start: model-b@1.0.0 not pinned"):
        serve_module.main(["--port", "1"])
    pins._pins.cache_clear()


def test_on_a_unix_socket_when_told_to(tmp_path):
    """``--uds``, uvicorn's spelling: the GPU job's wrapper gives the service a
    socket in the job's private directory and keeps the port for itself."""
    config = build_config("127.0.0.1", 8090, str(tmp_path / "service.sock"))
    assert config.bind == [f"unix:{tmp_path / 'service.sock'}"]
    asyncio.run(_answers_on_the_socket(str(tmp_path / "service.sock")))


async def _answers_on_the_socket(path: str):
    stop = asyncio.Event()
    server = asyncio.create_task(run(_echo, build_config("127.0.0.1", 0, path), stop.wait))
    for _ in range(50):
        if os.path.exists(path):
            break
        await asyncio.sleep(0.1)
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=path), base_url="http://job") as c:
        assert (await c.get("/version")).status_code == 200
    stop.set()
    await server


STOPPABLE = r"""
import asyncio, sys, threading, time, types

import rerank.pins
import rerank.serve

rerank.pins.require = lambda: None
stopping = threading.Event()


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                # A model load: a thread on the default executor, which
                # asyncio.run joins at exit -- for a minute, here.
                asyncio.get_running_loop().run_in_executor(None, time.sleep, 60)
                await send({"type": "lifespan.startup.complete"})
            else:
                await send({"type": "lifespan.shutdown.complete"})
                return
    # /events as slurm-proxy holds it: open until the service ends it.
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"text/event-stream")]})
    while not stopping.is_set():
        await send({"type": "http.response.body", "body": b"data: {}\n\n", "more_body": True})
        await asyncio.sleep(0.1)
    await send({"type": "http.response.body", "body": b""})


sys.modules["rerank.main"] = types.SimpleNamespace(app=app, stop_streams=stopping.set)
rerank.serve.main(["--host", "127.0.0.1", "--port", "0"])
"""


def test_sigterm_stops_it_with_a_stream_open_and_a_load_running(tmp_path):
    """What scancel sends. Before: hypercorn waited for slurm-proxy's /events
    stream to close, which it never does, and asyncio.run for the load's
    thread; the job outlived every SIGTERM until SLURM killed it."""
    import re
    import signal
    import subprocess
    import sys
    import time

    script = tmp_path / "stoppable.py"
    script.write_text(STOPPABLE)
    proc = subprocess.Popen(
        [sys.executable, str(script)], stderr=subprocess.PIPE, text=True,
        env={**__import__("os").environ, "PYTHONPATH": "src"},
    )
    try:
        port = None
        for line in proc.stderr:
            m = re.search(r"Running on http://127\.0\.0\.1:(\d+)", line)
            if m:
                port = int(m.group(1))
                break
        assert port, "the server never said where it listens"
        with httpx.stream("GET", f"http://127.0.0.1:{port}/events", timeout=10) as r:
            next(r.iter_bytes())
            started = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5)
        assert time.monotonic() - started < 5
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
