"""The startup loads import transformers one at a time (rerank/heavy_imports.py).

Two threads initialising transformers at once fail with "cannot import name
'AutoConfig' from 'transformers'"; the load paths each take the lock
for their import. Checked at the import statement itself: what each path
imports is replaced by a stand-in, and the lock's state recorded when the
import runs.
"""

import builtins
import sys
import types

import pytest

from rerank import heavy_imports, main, models


@pytest.fixture
def imports_seen(monkeypatch):
    """(module, lock held) for every import of a load path's heavy module."""
    seen: list[tuple[str, bool]] = []
    real = builtins.__import__

    def recording(name, globals=None, locals=None, fromlist=(), level=0):
        if name in ("semsearch_embedding", "reranker") and fromlist:
            seen.append((name, heavy_imports.LOCK.locked()))
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", recording)
    return seen


class _Stub:
    def __init__(self, *args, **kwargs):
        pass


def test_an_embedder_imports_under_the_lock(monkeypatch, imports_seen):
    monkeypatch.setattr(sys.modules["semsearch_embedding"], "EmbedderWrapper", _Stub,
                        raising=False)
    models.make_embedder("/nowhere")
    assert imports_seen == [("semsearch_embedding", True)]
    assert not heavy_imports.LOCK.locked()


def test_the_reranker_imports_under_the_lock(monkeypatch, imports_seen):
    stand_in = types.ModuleType("rerank.reranker")
    stand_in.load_reranker = _Stub
    monkeypatch.setitem(sys.modules, "rerank.reranker", stand_in)
    monkeypatch.setattr(sys.modules["rerank"], "reranker", stand_in, raising=False)
    main.load_reranker("/nowhere")
    assert imports_seen == [("reranker", True)]
    assert not heavy_imports.LOCK.locked()
