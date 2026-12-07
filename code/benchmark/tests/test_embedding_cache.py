"""The encoded-text cache must return what encoding would have returned.

A cache that is merely fast is a way to publish a stale number, so the test that
matters is not "does it hit" but "does a hit equal a miss" -- and that a key
which should miss does.
"""

from __future__ import annotations

import numpy as np

_TINY = "sentence-transformers/all-MiniLM-L6-v2"


def _model(tmp_path=None):
    from retrieval_benchmark.eval.model import PrefixedSentenceBERT

    # No model cached and no network is a failure, not a skip.
    return PrefixedSentenceBERT(
        _TINY, device="cpu", cache_dir=str(tmp_path) if tmp_path else None
    )


DOCS = [{"title": "Angina pectoris", "text": "instabile Form"},
        {"title": "Diabetes", "text": "mellitus Typ 2"},
        {"title": "Asthma", "text": "bronchiale"}]
QUERIES = ["instabile Angina", "Zuckerkrankheit"]


def test_cached_encoding_equals_uncached(tmp_path):
    plain = _model()
    cached = _model(tmp_path)

    want_d = np.asarray(plain.encode_corpus(DOCS, batch_size=2))
    want_q = np.asarray(plain.encode_queries(QUERIES, batch_size=2))

    miss_d = np.asarray(cached.encode_corpus(DOCS, batch_size=2))   # writes
    hit_d = np.asarray(cached.encode_corpus(DOCS, batch_size=2))    # reads
    miss_q = np.asarray(cached.encode_queries(QUERIES, batch_size=2))
    hit_q = np.asarray(cached.encode_queries(QUERIES, batch_size=2))

    assert np.array_equal(miss_d, hit_d) and np.array_equal(miss_q, hit_q)
    assert np.allclose(want_d, hit_d, rtol=0, atol=1e-6)
    assert np.allclose(want_q, hit_q, rtol=0, atol=1e-6)
    assert list(tmp_path.rglob("*.npy")), "nothing was actually written"


def test_documents_and_queries_do_not_share_a_key(tmp_path):
    """Same strings, different role -> different vectors for an E5-style model,
    so the role has to be part of the key even when the text is identical."""
    cached = _model(tmp_path)
    same = ["Angina pectoris"]
    as_query = np.asarray(cached.encode_queries(same, batch_size=1))
    as_doc = np.asarray(cached.encode_corpus([{"title": "Angina pectoris", "text": ""}],
                                             batch_size=1))
    # Two entries, not one reused: the doc text is "Angina pectoris" after the
    # strip, i.e. byte-identical to the query.
    assert len({p.name for p in tmp_path.rglob("*.npy")}) == 2
    assert as_query.shape == as_doc.shape


def test_changing_a_text_changes_the_key(tmp_path):
    cached = _model(tmp_path)
    cached.encode_queries(["Angina pectoris"], batch_size=1)
    cached.encode_queries(["Angina pectoriz"], batch_size=1)
    assert len(list(tmp_path.rglob("*.npy"))) == 2


def test_cached_tensor_lands_on_the_same_device_as_an_uncached_one(tmp_path):
    """A cache must not move the computation.

    beir keeps what encode_corpus returns and computes the query x corpus
    similarity on whatever device it is on. torch.from_numpy returns a CPU
    tensor, so a cached run scored on the CPU where an uncached one scored on
    the GPU -- same vectors, different accumulation order, metrics moved in the
    fourth decimal. Identical numbers are the entire promise of this cache.
    """
    import torch

    plain = _model()
    cached = _model(tmp_path)
    want = plain.encode_corpus(DOCS, batch_size=2, convert_to_tensor=True)
    cached.encode_corpus(DOCS, batch_size=2, convert_to_tensor=True)      # writes
    hit = cached.encode_corpus(DOCS, batch_size=2, convert_to_tensor=True)  # reads
    assert isinstance(want, torch.Tensor) and isinstance(hit, torch.Tensor)
    assert hit.device == want.device, (
        f"cached tensor on {hit.device}, uncached on {want.device}")
