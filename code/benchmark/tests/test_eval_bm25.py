"""Offline integration test: build a tiny dataset, run the BM25 baseline on it.

Exercises the builder -> eval path without any model download or network. BM25 is
lexical, so the synthetic synonyms share words with their preferred term to give a
retrievable signal.
"""

from __future__ import annotations

from retrieval_benchmark.beir import SYNONYM, build_dataset
from retrieval_benchmark.concept import Concept
from retrieval_benchmark.eval import evaluate_bm25


def test_build_then_bm25(tmp_path):
    concepts = {
        "I20.0": Concept("I20.0", "Instabile Angina pectoris",
                         ["Angina pectoris instabil", "instabile Angina"], kind="category"),
        "E11": Concept("E11", "Diabetes mellitus Typ 2",
                       ["Diabetes mellitus Typ zwei"], kind="category"),
        "J45": Concept("J45", "Asthma bronchiale", ["Asthma"], kind="category"),
    }
    out = tmp_path / "ds"
    stats = build_dataset(concepts, out, corpus_kinds={"category"})
    assert stats.queries[SYNONYM] == 4

    result = evaluate_bm25(str(out), split=SYNONYM)
    # The evaluator returns the standard metric dicts + raw results/qrels.
    assert "NDCG@10" in result.ndcg and "Recall@10" in result.recall
    assert result.n_docs == 3 and result.n_queries == 4
    assert result.results and result.qrels
    # Lexically overlapping queries ("Angina pectoris instabil" -> I20.0) are retrievable.
    assert result.recall["Recall@10"] > 0.0

    # The scorer is our own inverted index rather than rank_bm25, so the thing
    # worth asserting is that it computes rank_bm25's function. This used to
    # assert that 1 worker matched 3, which stopped meaning anything when the
    # fast implementation removed the need for workers at all.
    import numpy as np
    from rank_bm25 import BM25Okapi

    from retrieval_benchmark.concept import tokens
    from retrieval_benchmark.eval.runner import _load_beir, _SparseBM25

    corpus, queries, _ = _load_beir(str(out), SYNONYM)
    doc_ids = list(corpus.keys())
    tok = [sorted(tokens(corpus[d].get("title", "") + " " + corpus[d].get("text", "")))
           for d in doc_ids]
    reference = BM25Okapi(tok)
    ours = _SparseBM25(tok)
    qtok = [sorted(tokens(q)) for q in queries.values()]
    mine = ours.score_all(qtok).toarray()
    for row, qt in zip(mine, qtok):
        assert np.allclose(row, reference.get_scores(qt), rtol=0, atol=1e-9)


def test_sparse_top_k_matches_dense_selection():
    """top_k over the stored scores must pick what _stable_top_k picks densely.

    The sparse selection looks at ~4% of the corpus. It is only allowed to do
    that because a document with no stored score is both zero and higher-indexed
    than one of the padding documents, so it can never place -- this is the test
    that the reasoning holds, ties and short rows included.
    """
    import numpy as np
    from scipy import sparse

    from retrieval_benchmark.eval.runner import _SparseBM25, _stable_top_k

    rng = np.random.default_rng(11)
    for n_docs, density, k in [(500, 0.05, 10), (500, 0.9, 10), (50, 0.02, 100), (200, 0.3, 100)]:
        dense = np.where(rng.random(n_docs) < density,
                         rng.integers(1, 4, size=n_docs).astype(float), 0.0)
        row = sparse.csr_matrix(dense)
        row.sort_indices()
        fake = _SparseBM25.__new__(_SparseBM25)
        fake.n_docs = n_docs
        idx, val = _SparseBM25.top_k(fake, row, k)
        assert list(idx) == _stable_top_k(dense, k)
        assert np.allclose(val, dense[list(idx)])


def test_stable_top_k_matches_stable_sort():
    """_stable_top_k replicates sorted(range(n), key=..., reverse=True)[:k],
    tie order included — heavy ties are the case that argpartition alone breaks."""
    import numpy as np

    from retrieval_benchmark.eval.runner import _stable_top_k

    rng = np.random.default_rng(4)
    for n, k in [(50, 10), (200, 100), (30, 100), (100, 100)]:
        # few distinct values -> many ties, including at the k boundary
        scores = rng.integers(0, 4, size=n).astype(float)
        expect = sorted(range(n), key=scores.__getitem__, reverse=True)[:k]
        assert _stable_top_k(scores, k) == expect
