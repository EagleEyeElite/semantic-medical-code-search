"""How embedding workers are started -- and importable WITHOUT torch.

``spawn`` gives every worker a fresh interpreter, which then imports torch,
transformers and sentence-transformers before it can load anything: ~10 s
of pure import per worker, paid again for every model and every device, and
the reason a 118M-parameter model "loaded" in the same 15 s as one five
times its size. ``forkserver`` starts ONE such interpreter, tells it to
import :mod:`semsearch_embedding.embedder` (and so everything a worker
needs), and forks each worker from it. The imports are paid once per job.

That server has never created a CUDA context and never run an op: the only
threads in it are the idle BLAS/OpenMP pools every process that imports
numpy and torch holds (measured: 127 on a 72-core box, the same in a bare
``import sentence_transformers``), which is the state every PyTorch
DataLoader forks from. What deadlocked before was forking the PARENT
mid-work, with 700 live threads and their locks (see ``embed`` in
embedder.py).

This module deliberately imports nothing heavy, so a service can call
:func:`prepare_workers` as its very first act -- before it imports torch
itself -- and the server's imports run beside the service's own instead of
after them. rerank-service does exactly that in ``serve.py``.

The env var is an escape hatch for a machine where forkserver misbehaves,
not a tuning knob: the worker's own code path is identical either way, so
the vectors are too (checked byte for byte, 2026-09-11).
"""

from __future__ import annotations

import multiprocessing
import os

START_METHOD = os.environ.get("SEMSEARCH_WORKER_START_METHOD", "forkserver")

#: What the fork server imports before serving: the embedder module, and
#: with it torch and sentence-transformers. NOT ``__main__`` (multiprocessing's
#: own default), which would re-run the caller's entry point in the server.
PRELOAD = ["semsearch_embedding.embedder"]


def context():
    """The multiprocessing context workers are started from."""
    ctx = multiprocessing.get_context(START_METHOD)
    if START_METHOD == "forkserver":
        ctx.set_forkserver_preload(PRELOAD)
    return ctx


def prepare_workers() -> None:
    """Start the fork server now, ahead of the first model, so its imports
    overlap with whatever else the caller is doing at startup.

    Returns at once; the server imports in the background and the first
    worker start waits for it if it is not done. Idempotent and cheap once
    the server runs; a no-op under ``spawn``.
    """
    if START_METHOD != "forkserver":
        return
    from multiprocessing import forkserver

    context()
    forkserver.ensure_running()
