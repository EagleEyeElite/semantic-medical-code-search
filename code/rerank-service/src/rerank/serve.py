"""Start the service: ``python -m rerank.serve --host 0.0.0.0 --port 8090``.

Hypercorn rather than uvicorn, and a launcher rather than hypercorn's own CLI.

WHY HYPERCORN. uvicorn implements no HTTP/2 at any version -- it ships h11 and
httptools and nothing else -- so this service was the reason nothing on the
system could speak it: a client that asked for h2c was refused on every
request, and the search-service had to be pinned to HTTP/1.1 to keep the log
readable. hypercorn runs the same ASGI app, honours the same lifespan, and
answers HTTP/1.1, h2c by upgrade (what java.net.http does over cleartext) and
h2c by prior knowledge (what Node and httpx do) on one plain port.

WHY A LAUNCHER. Whatever starts the service says where it listens in
uvicorn's spelling -- ``--host X --port N``, or ``--uds PATH`` for a unix
socket -- and hypercorn spells the same things ``--bind X:N`` and
``--bind unix:PATH``. Accepting uvicorn's flags keeps every way of starting
the service (the GPU job, the benchmark's stack, a local run) the same.
"""

from __future__ import annotations

import os

# Before torch is imported anywhere in this process: let the allocator grow
# its segments instead of reserving fresh ones, so several models sharing a
# card fragment it less. Set here rather than in the submit script so every
# way of starting the service gets it; an operator's own value wins.
#
# PYTORCH_ALLOC_CONF since torch 2.9, which logs "PYTORCH_CUDA_ALLOC_CONF is
# deprecated" at every start for the old name. An operator who still sets the
# old one is carried over to the new, rather than warned at.
_legacy_alloc_conf = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("PYTORCH_ALLOC_CONF", _legacy_alloc_conf or "expandable_segments:True")

import argparse
import asyncio
import logging
import signal
import threading
from collections.abc import Awaitable, Callable

from hypercorn.asyncio import serve
from hypercorn.config import Config

#: How long an idle connection is kept open, in seconds.
#:
#: HTTP/2 puts every request from one client on one connection, so the value
#: decides whether the second search of a session pays the handshake again.
#: hypercorn's default is 5 s, tuned for browsers; the callers here are two
#: long-lived services and a benchmark sweep, and 75 s outlasts the pauses
#: between their requests.
KEEP_ALIVE_S = 75


#: How long the process may take to stop once told to, in seconds. Ten: well
#: inside SLURM's KillWait (30 s), after which the job is killed anyway and
#: its last words are lost. Normally it stops at once (stop_on_signal).
STOP_GRACE_S = 10.0


def build_config(host: str, port: int, uds: str | None = None) -> Config:
    config = Config()
    config.bind = [f"unix:{uds}"] if uds else [f"{host}:{port}"]
    config.keep_alive_timeout = KEEP_ALIVE_S
    # No access log: a sweep sends tens of thousands of requests, and the line
    # that says which model failed to load must stay findable. What each
    # request cost is reported by GET /metrics instead.
    config.accesslog = None
    config.errorlog = "-"
    return config


async def run(
    app: object,
    config: Config,
    shutdown_trigger: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Serve ``app`` until ``shutdown_trigger`` resolves (SIGTERM/SIGINT when
    None, which is what scancel sends)."""
    await serve(app, config, shutdown_trigger=shutdown_trigger)  # type: ignore[arg-type]


#: How the process ends once served; a seam for the tests, which run main()
#: in-process.
_exit = os._exit


def stop_on_signal(stop_streams: Callable[[], None]) -> Callable[[], Awaitable[None]]:
    """hypercorn's shutdown trigger: SIGTERM (what scancel sends) or SIGINT.

    On the signal: every /events stream is ended, since hypercorn waits for
    open connections before its own graceful timeout applies and slurm-proxy
    holds one open for the job's whole life; and a watchdog is armed that
    ends the process after STOP_GRACE_S whatever is still running -- a load
    on its thread, a CUDA call. The job is being stopped; nothing it is doing
    is worth more than stopping. Before this, rerank.serve outlived every
    SIGTERM, loading or serving (gpu-node-1, 2026-10-19), until SLURM killed it.
    """

    async def trigger() -> None:
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        logging.getLogger("rerank.serve").warning("told to stop: stopping")
        watchdog = threading.Timer(STOP_GRACE_S, os._exit, args=(0,))
        watchdog.daemon = True
        watchdog.start()
        stop_streams()

    return trigger


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="serve the rerank/embed service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--uds", help="listen on this unix socket instead of --host/--port")
    args = parser.parse_args(argv)

    # PINNED MODELS ONLY, checked before anything is started: a job whose
    # configuration names a model the release did not pin -- or that got no
    # pins at all -- ends here with the reason as its last line, which is
    # what slurm-proxy logs and /system shows, instead of coming up and
    # failing model by model.
    from rerank import pins

    try:
        pins.require()
    except RuntimeError as e:
        raise SystemExit(f"refusing to start: {e}") from None

    # Before the app -- and so before torch -- is imported here: start
    # core-lib's fork server, the process every embedding worker is forked
    # from. It spends its first seconds importing torch and
    # sentence-transformers, exactly what this process is about to do too;
    # started now, the two import chains run side by side, and by the time
    # the first model is placed a worker costs a fork, a CUDA context and
    # its weights. Reaching prepare_workers imports nothing heavy (core-lib
    # keeps it in a module of its own for this reason).
    from semsearch_embedding import prepare_workers

    prepare_workers()

    # Imported here and not at module level: importing the app constructs the
    # readiness machinery, which `--help` and the tests have no use for.
    from rerank.main import app, stop_streams

    async def serve_until_stopped() -> None:
        await run(
            app,
            build_config(args.host, args.port, args.uds),
            shutdown_trigger=stop_on_signal(stop_streams),
        )
        # Served and shut down. What may remain is a load on its thread, which
        # asyncio.run would wait for (the default executor is joined at exit),
        # and the embedding workers, which end with this process's pipes.
        logging.shutdown()
        _exit(0)

    asyncio.run(serve_until_stopped())


if __name__ == "__main__":
    main()
