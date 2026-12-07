"""How workers are started: from a fork server that has this module imported.

The point of the fork server is that a worker does not pay a fresh
interpreter's ``import torch`` (about 10 s) before it can load a model.
These tests pin the mechanism -- the context, what it preloads, the escape
hatch -- without a GPU; the determinism tests cover that the vectors do not
change, and were run under both start methods against the same bytes.
"""

from __future__ import annotations

import importlib
import multiprocessing

import subprocess
import sys

import semsearch_embedding.workers as W
import semsearch_embedding.embedder as E


def test_workers_come_from_a_forkserver_that_preloads_the_embedder() -> None:
    ctx = W.context()
    assert ctx.get_start_method() == "forkserver"
    assert E._worker_context is W.context
    # The preload is what makes a fork cheap: the embedder module, hence torch
    # and sentence-transformers. Never __main__: that re-runs the caller's
    # entry point inside the server.
    assert W.PRELOAD == ["semsearch_embedding.embedder"]
    assert "__main__" not in W.PRELOAD


def test_prepare_workers_is_reachable_without_importing_torch() -> None:
    """The whole point of the split: a service starts the server BEFORE it
    pays its own torch import, so the two run side by side."""
    code = (
        "import sys; from semsearch_embedding import prepare_workers; "
        "print('torch' in sys.modules, 'semsearch_embedding.embedder' in sys.modules)"
    )
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.split() == ["False", "False"], out.stdout


def test_prepare_workers_starts_the_server_and_is_idempotent() -> None:
    from multiprocessing import forkserver

    W.prepare_workers()
    pid = forkserver._forkserver._forkserver_pid
    assert pid, "ensure_running left no server behind"
    W.prepare_workers()
    assert forkserver._forkserver._forkserver_pid == pid


def test_the_escape_hatch_falls_back_to_spawn(monkeypatch) -> None:
    monkeypatch.setenv("SEMSEARCH_WORKER_START_METHOD", "spawn")
    mod = importlib.reload(W)
    try:
        assert mod.context().get_start_method() == "spawn"
        # Nothing to prepare under spawn; must not raise.
        mod.prepare_workers()
    finally:
        monkeypatch.delenv("SEMSEARCH_WORKER_START_METHOD")
        importlib.reload(W)
    assert W.context().get_start_method() == "forkserver"


def test_a_pooled_worker_is_a_child_of_the_server_not_of_us() -> None:
    """Under forkserver the worker's parent is the server; under spawn it would
    be this process. This is the observable difference, and the cheap one to
    check without a model."""
    from multiprocessing import forkserver

    ctx = E._worker_context()
    q = ctx.Queue()
    p = ctx.Process(target=_report_ppid, args=(q,))
    p.start()
    ppid = q.get(timeout=120)
    p.join(timeout=30)
    assert ppid == forkserver._forkserver._forkserver_pid


def _report_ppid(q) -> None:
    import os

    q.put(os.getppid())
