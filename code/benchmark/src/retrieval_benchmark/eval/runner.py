"""Reusable BEIR evaluation runners (dense + BM25 lexical baseline).

Both evaluators load a local BEIR-format dataset (``corpus.jsonl``,
``queries.jsonl``, ``qrels/<split>.tsv``), run retrieval, and return the same
:class:`EvalResult` shape: the standard IR metrics (nDCG / MAP / Recall /
Precision / MRR at several cutoffs) plus the raw per-query ``results`` and the
``qrels`` they were scored against — so downstream analysis (e.g.
:func:`stratify_by_overlap`) works identically for either retriever.

No CLI here on purpose: a top-level CLI imports these functions. Heavy imports
(beir -> torch etc.) happen inside the functions so importing this module is
cheap in unrelated code paths.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import os
from collections import defaultdict
from dataclasses import dataclass, field

from ..concept import tokens
from ..datasets import CROSS_LINGUAL, dataset_languages

log = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Metrics + raw retrieval output shared by all evaluators.

    ``ndcg`` / ``map`` / ``recall`` / ``precision`` / ``mrr`` are beir metric
    dicts, e.g. ``{"NDCG@10": 0.71, ...}``. ``results`` is the raw beir results
    dict ``{qid: {docid: score}}``; ``qrels`` the relevance judgments it was
    scored against. ``n_docs`` / ``n_queries`` describe the evaluated dataset.
    """

    ndcg: dict[str, float]
    map: dict[str, float]
    recall: dict[str, float]
    precision: dict[str, float]
    mrr: dict[str, float]
    results: dict[str, dict[str, float]]
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    n_docs: int = 0
    n_queries: int = 0
    # What this number was measured against — filled by evaluators that have
    # provenance to report (the search-service runner: index metadata incl.
    # embedding fingerprints, mode, base URL). The sweep writes it into
    # results.jsonl; without it a recorded metric cannot be tied to an index
    # or model version later.
    provenance: dict = field(default_factory=dict)


def _load_beir(data_path: str, split: str, sample_queries: "int | None" = None,
               seed: int = 0):
    """Load a local BEIR-format folder into (corpus, queries, qrels).

    ``sample_queries`` evaluates a random subset of the QUERIES, deterministically
    (seeded, so two runs of the same number compare). It exists because the
    obvious way to make this benchmark cheaper -- use a smaller corpus -- is the
    one way that invalidates it: removing documents removes distractors, so every
    score rises and nothing is comparable to a full run or to any other subset.

    Sampling queries has no such effect. Each query is scored against the whole
    corpus exactly as it would be otherwise, so the metric is the same quantity
    measured on fewer samples, and the only cost is confidence -- about
    +/- 1/sqrt(n) on a proportion, so 2,000 queries put nDCG within roughly a
    point. The corpus still has to be encoded, which is why this pairs with
    ``cache_dir``: the corpus vectors are identical across sample sizes and are
    read back rather than recomputed.
    """
    from beir.datasets.data_loader import GenericDataLoader

    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)
    if sample_queries and sample_queries < len(queries):
        import random

        keep = set(random.Random(seed).sample(sorted(queries), sample_queries))
        queries = {q: t for q, t in queries.items() if q in keep}
        qrels = {q: r for q, r in qrels.items() if q in keep}
        log.info("Sampled %d of the queries (seed %d); the corpus is untouched",
                 len(queries), seed)
    log.info("Loaded %s [%s]: %d documents, %d queries",
             os.path.basename(os.path.normpath(data_path)), split, len(corpus), len(queries))
    return corpus, queries, qrels


def evaluate_dense(
    data_path: str,
    model_id: str,
    split: str = "test",
    *,
    batch_size: int = 64,
    device: str | None = None,
    devices: list[str] | None = None,
    corpus_chunk_size: int | None = None,
    cache_dir: str | None = None,
    sample_queries: int | None = None,
    encode_block_size: int | None = None,
) -> EvalResult:
    """Exact (brute-force) dense retrieval with a SentenceTransformer model.

    Parameters
    ----------
    data_path:
        Local BEIR-format folder (corpus.jsonl, queries.jsonl, qrels/<split>.tsv).
    model_id:
        HuggingFace SentenceTransformer model id. E5-style prefixes are added
        automatically when the id contains "e5" (see ``eval.model``).
    split:
        qrels split to evaluate: lookup (primary, = test) or synonym.
    batch_size:
        Encoding batch size.
    device:
        Force compute device: cpu / cuda / mps. Default: auto — with a guard
        that falls back to CPU on Apple MPS for large query sets (>10k), where
        MPS can silently miscompute the big query x corpus similarity matrix.
    devices:
        Encode across several devices, e.g. ``["cuda:0", ..., "cuda:7"]``. A
        dense evaluation is dominated by corpus encoding, which ran on a single
        GPU no matter how many the node had. Pass ``"all"`` from the CLI to use
        every visible CUDA device. Ignored when it names fewer than two.
    cache_dir:
        Directory for cached document/query embeddings. A sweep re-encodes the
        same corpora every time it runs, which is almost all of its wall time;
        with this set, a repeat of the same (model, texts, device count) reads
        the vectors back instead. Off by default -- a cache that nobody asked
        for is a way to serve a stale number after a change this key cannot see
        (see ``_CACHE_VERSION`` in eval/model.py).
    corpus_chunk_size:
        How many documents to score against all queries at once. Default: auto
        — beir's own default is a fixed 50,000, which materialises a
        ``len(queries) x 50,000`` float32 matrix; on snomed-de (77,278 queries)
        that is a 14.4 GB allocation and a 24 GB card OOMs. We instead spend a
        quarter of free VRAM on that matrix, which both avoids the OOM on a
        small card and uses a big one: fewer, larger chunks mean fewer rounds of
        beir's per-chunk Python top-k merge, which is what actually costs time
        (7x end to end between a 24 GB card at 18 chunks and a 48 GB one at 3).
    """
    from beir.retrieval.evaluation import EvaluateRetrieval
    from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES

    from .model import PrefixedSentenceBERT

    corpus, queries, qrels = _load_beir(data_path, split, sample_queries)

    # Apple-MPS guard: on auto device selection, large query sets can silently
    # produce all-zero similarity scores on MPS — force CPU instead.
    if device is None and len(queries) > 10000:
        try:
            import torch
            if torch.backends.mps.is_available():
                device = "cpu"
                log.warning("Large query set (%d) on Apple MPS — forcing CPU: MPS can "
                            "silently miscompute the big query×corpus matrix (all-zero "
                            "scores). Override with --device mps.", len(queries))
        except Exception:
            pass

    # Size the query x chunk score matrix to the card, so corpus size can never
    # OOM us (beir's fixed 50k chunk does: 14.4 GB for snomed-de) and a big card
    # is not wasted. The chunk count drives beir's per-chunk Python top-k merge,
    # which dominates wall time at scale — measured on snomed-de / BioLORD
    # (118,790 docs x 77,278 queries) on an RTX 6000 Ada:
    #     18 chunks (2 GB budget)  770 s     5 chunks  331 s     3 chunks  229 s
    # all three scoring identically (nDCG@10 0.8713). Peak VRAM at 3 chunks was
    # 32.8 GB, i.e. ~2x the score matrix, hence the quarter-of-free budget.
    if corpus_chunk_size is None:
        budget_bytes = 2 * 1024**3
        try:
            import torch
            if torch.cuda.is_available() and (device is None or "cuda" in str(device)):
                budget_bytes = int(torch.cuda.mem_get_info()[0] * 0.25)
        except Exception:  # no torch CUDA build, no device, driver trouble — keep 2 GB
            pass
        corpus_chunk_size = max(1000, min(50_000, budget_bytes // 4 // max(1, len(queries))))
        log.info("corpus_chunk_size=%d for %d queries (%.1f GB score-matrix budget)",
                 corpus_chunk_size, len(queries), budget_bytes / 1e9)

    # NOTE: this is deliberately derived from FREE VRAM, and it is deliberately
    # not pinned when caching. Pinning it was tried and reverted: holding the
    # budget at the 2 GB fallback so the chunk layout would be identical between
    # runs (and therefore hit the cache) gave 18 chunks on snomed-de where the
    # adaptive value gives 4, and the comment above already measures what that
    # costs -- 770 s against 229 s. snomed-de/inclusion with e5-small went from
    # 220 s to 1414 s before it was caught.
    #
    # The consequence of leaving it adaptive is that the cache keys on the text
    # list handed to encode_corpus, which depends on the chunk layout, which
    # depends on how much VRAM happened to be free. A run that starts with a
    # fuller card chunks differently and misses the cache. That is a hit-rate
    # problem, not a correctness one -- and it is the right way round: the cache
    # never changes a number, it just sometimes fails to help.
    #
    # For the best of both, start a sweep on an idle GPU. See README, "Getting
    # the benchmark to run fast".

    encoder = PrefixedSentenceBERT(model_id, device=device, devices=devices,
                                   encode_block_size=encode_block_size,
                                   cache_dir=cache_dir)
    if encoder.devices and len(encoder.devices) > 1:
        log.info("Encoding across %d devices: %s", len(encoder.devices), encoder.devices)
    model = DRES(encoder, batch_size=batch_size, corpus_chunk_size=corpus_chunk_size)
    retriever = EvaluateRetrieval(model, score_function="cos_sim")

    log.info("Encoding + retrieving with %s ...", model_id)
    try:
        results = retriever.retrieve(corpus, queries)
    finally:
        # The workers hold a model each; leaking them would strand GPU memory
        # for the rest of a sweep, which runs many evaluations in one process.
        encoder.close()
    ndcg, _map, recall, precision = retriever.evaluate(qrels, results, retriever.k_values)
    mrr = retriever.evaluate_custom(qrels, results, retriever.k_values, metric="mrr")

    # Record what encoded this, because the device count changes the numbers.
    # encode_multi_process length-sorts within each worker's chunk, so how many
    # workers there were decides which texts share a batch, and therefore the
    # padding and reduction each text sees: 4 devices is not bit-identical to 1
    # (measured at 4e-4 on MRR@10, NDCG and Recall unchanged). That is small
    # enough to be invisible in a comparison and large enough to explain a
    # difference someone would otherwise attribute to a model or an index. The
    # caveat was documented in --devices help, which nothing reads while diffing
    # two result rows; in provenance it shows up next to the number it moved.
    return EvalResult(ndcg=ndcg, map=_map, recall=recall, precision=precision, mrr=mrr,
                      results=results, qrels=qrels, n_docs=len(corpus), n_queries=len(queries),
                      provenance={
                          "execution": "in-process-dense",
                          "model_id": model_id,
                          "batch_size": batch_size,
                          "devices": list(encoder.devices) if encoder.devices else [device or "auto"],
                          "device_count": len(encoder.devices) if encoder.devices else 1,
                          "cached_embeddings": bool(cache_dir),
                          "sampled_queries": sample_queries,
                      })


class _SparseBM25:
    """Okapi BM25 over an inverted index, scoring every query in one sparse product.

    Numerically the same function as ``rank_bm25.BM25Okapi`` -- same k1, b and
    epsilon, same negative-idf floor -- but it touches only the postings of the
    query's terms instead of walking the whole corpus per term. That is the
    difference between 36 billion dict lookups and 0.6 billion postings on
    snomed-de, and it is why the fork-based worker pool this replaced is gone:
    the fast version does not need one.

    One simplification is licensed by the caller, not assumed: documents and
    queries are tokenized with ``concept.tokens``, which returns a SET, so every
    term frequency is 0 or 1. With tf fixed at 1 the BM25 term weight

        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    factors into a per-term idf and a per-document length norm, and the whole
    scoring reduces to (binary doc-term matrix @ query idf vector) * norm.
    Assert rather than trust: the constructor rejects a corpus with a repeated
    term, so a future tokenizer that stops de-duplicating fails loudly here
    instead of silently scoring differently.
    """

    K1 = 1.5
    B = 0.75
    EPSILON = 0.25

    def __init__(self, tokenized_corpus):
        import numpy as np
        from scipy import sparse

        n_docs = len(tokenized_corpus)
        vocab: dict[str, int] = {}
        indptr = [0]
        indices: list[int] = []
        for doc in tokenized_corpus:
            if len(set(doc)) != len(doc):
                raise ValueError(
                    "_SparseBM25 assumes tf==1 per term (concept.tokens returns a set); "
                    "this corpus has a document with a repeated term")
            for term in doc:
                indices.append(vocab.setdefault(term, len(vocab)))
            indptr.append(len(indices))

        doc_len = np.diff(np.asarray(indptr, dtype=np.int64)).astype(np.float64)
        avgdl = doc_len.mean() if n_docs else 0.0

        # Binary doc x term matrix. Sorted indices so the product is deterministic
        # -- float addition is not associative, and an arbitrary postings order
        # would make scores wobble in the last bits between runs.
        m = sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.float64), np.asarray(indices), np.asarray(indptr)),
            shape=(n_docs, len(vocab)),
        )
        m.sort_indices()

        # idf, exactly as rank_bm25 computes it: log((N - df + 0.5) / (df + 0.5)),
        # with non-positive values floored at epsilon * mean(idf). The mean is
        # over ALL terms including the negative ones, which is what rank_bm25
        # does and is easy to get wrong by averaging the floored values.
        df = np.asarray(m.sum(axis=0)).ravel()
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        self._idf = np.where(idf < 0, self.EPSILON * idf.mean(), idf)

        # tf == 1, so the length normalisation is one scalar per document.
        self._norm = (self.K1 + 1.0) / (
            1.0 + self.K1 * (1.0 - self.B + self.B * doc_len / avgdl))
        # Stored transposed, ONCE. `m.T` is a lazy CSC view and scipy converts it
        # to CSR inside every product -- with 118,790 documents that conversion
        # cost more than the whole of rank_bm25 it replaced (snomed-de went from
        # 38 s to 20 min before this line existed). Transposing here makes it a
        # one-off.
        self._mT = m.T.tocsr()
        self._mT.sort_indices()
        self._vocab = vocab
        self.n_docs = n_docs

    def score_all(self, query_token_lists):
        """Scores for a block of queries as a SPARSE (n_queries, n_docs) matrix.

        Sparse on purpose, and it is not a memory optimisation. A document that
        shares no term with the query scores exactly zero, and on a real corpus
        that is the overwhelming majority -- 95.4% of the matrix on snomed-de.
        Densifying it and calling ``np.argpartition`` on each row makes the
        selection cost 15.8 ms per query, because introselect degrades badly
        when almost every value is the same one. Keeping it sparse means the
        selection looks at the ~4% of documents that can actually place.
        """
        import numpy as np
        from scipy import sparse

        cols, rows = [], []
        for qi, qtokens in enumerate(query_token_lists):
            for t in qtokens:
                j = self._vocab.get(t)
                if j is not None:
                    cols.append(j)
                    rows.append(qi)
        q = sparse.csr_matrix(
            (np.ones(len(cols), dtype=np.float64), (rows, cols)),
            shape=(len(query_token_lists), self._mT.shape[0]),
        )
        weighted = q.multiply(self._idf[None, :]).tocsr()
        scores = (weighted @ self._mT).tocsr()          # (queries, docs), sparse
        # Length normalisation is per document, i.e. per column.
        scores = scores.multiply(self._norm[None, :]).tocsr()
        scores.sort_indices()
        return scores

    def top_k(self, row, k):
        """Top-k document indices of one sparse score row, ordered (-score, index).

        Identical to running :func:`_stable_top_k` on the dense row -- same set,
        same tie order -- because the candidate set is chosen to provably contain
        the answer: every document with a stored score, plus the k
        lowest-numbered documents without one. A document outside that set scores
        zero AND has a higher index than one of the padding documents, so under
        the (-score, index) order it can never place.
        """
        import numpy as np

        nz_idx, nz_val = row.indices, row.data
        n = self.n_docs
        # The k lowest document indices that carry no stored score. They can only
        # lie below len(nz) + k, so that is as far as the mask has to reach.
        lim = min(n, len(nz_idx) + k)
        mask = np.ones(lim, dtype=bool)
        mask[nz_idx[nz_idx < lim]] = False
        zeros = np.flatnonzero(mask)[:k]

        cand_idx = np.concatenate([nz_idx, zeros])
        cand_val = np.concatenate([nz_val, np.zeros(len(zeros))])
        order = np.argsort(cand_idx, kind="stable")     # ascending doc index
        cand_idx, cand_val = cand_idx[order], cand_val[order]

        m = len(cand_idx)
        if k >= m:
            chosen = np.arange(m)
        else:
            part = np.argpartition(cand_val, m - k)[m - k:]
            thresh = cand_val[part].min()
            above = np.flatnonzero(cand_val > thresh)
            ties = np.flatnonzero(cand_val == thresh)
            chosen = np.concatenate([above, ties[: k - len(above)]])
        final = np.lexsort((cand_idx[chosen], -cand_val[chosen]))
        picked = chosen[final]
        return cand_idx[picked], cand_val[picked]


def evaluate_bm25(
    data_path: str,
    split: str = "test",
    k_values=(1, 3, 5, 10, 100),
    sample_queries: int | None = None,
) -> EvalResult:
    """BM25 lexical baseline (rank_bm25, in-memory, CPU only).

    Documents are tokenized as ``title + " " + text``, queries as their text,
    both with the same lowercased word-token function used for the dataset's
    overlap metadata (``concept.tokens``). The top ~100 documents per query are
    kept, which covers every cutoff in ``k_values``.

    Scoring goes through :class:`_SparseBM25`, an inverted index that computes
    the same Okapi function rank_bm25 does while touching only the postings of
    each query's terms. rank_bm25's ``get_scores`` walks *every* document per
    query term — on snomed-de, 36 billion dict lookups where an inverted index
    touches 0.6 billion postings — which is why this used to be forked across
    every core to stay tolerable and no longer needs to be.
    """
    from beir.retrieval.evaluation import EvaluateRetrieval

    corpus, queries, qrels = _load_beir(data_path, split, sample_queries)
    k_values = list(k_values)
    top_k = max(100, max(k_values))

    # Index: one token list per document, aligned with doc_ids. concept.tokens
    # returns a set (duplicate terms collapse), which is fine for the short
    # terminology strings this benchmark scores.
    doc_ids = list(corpus.keys())
    tokenized_corpus = [
        sorted(tokens(corpus[did].get("title", "") + " " + corpus[did].get("text", "")))
        for did in doc_ids
    ]
    log.info("Building BM25 index over %d documents ...", len(doc_ids))
    bm25 = _SparseBM25(tokenized_corpus)

    log.info("Scoring %d queries with BM25 ...", len(queries))
    items = list(queries.items())
    results: dict[str, dict[str, float]] = {}
    # Blocked so the query-side sparse matrix stays small; the score block is
    # sparse, so the corpus size no longer decides how much memory a block costs.
    block = 1024
    for start in range(0, len(items), block):
        chunk = items[start:start + block]
        scores = bm25.score_all([sorted(tokens(qtext)) for _, qtext in chunk])
        for i, (qid, _) in enumerate(chunk):
            idx, val = bm25.top_k(scores.getrow(i), top_k)
            results[qid] = {doc_ids[j]: float(v) for j, v in zip(idx, val)}

    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results, k_values)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, results, k_values, metric="mrr")

    return EvalResult(ndcg=ndcg, map=_map, recall=recall, precision=precision, mrr=mrr,
                      results=results, qrels=qrels, n_docs=len(corpus), n_queries=len(queries))



def _stable_top_k(scores, k: int) -> list[int]:
    """Top-k indices, identical to ``sorted(range(n), key=scores.__getitem__,
    reverse=True)[:k]`` — including tie order.

    Python's stable sort keeps equal-scored documents in ascending-index order;
    argpartition alone would break ties arbitrarily, which would let the kept
    top-k *set* differ at the boundary and metrics drift between runs. So:
    everything strictly above the kth score, then boundary ties in ascending
    index order, then the same (-score, index) final ordering. O(n + k log k)
    instead of the original O(n log n).
    """
    import numpy as np

    n = len(scores)
    if k >= n:
        return sorted(range(n), key=scores.__getitem__, reverse=True)
    part = np.argpartition(scores, n - k)[n - k:]
    thresh = scores[part].min()
    above = np.flatnonzero(scores > thresh)
    ties = np.flatnonzero(scores == thresh)  # ascending index, like the stable sort
    chosen = np.concatenate([above, ties[: k - len(above)]])
    return sorted(chosen.tolist(), key=lambda i: (-scores[i], i))


# CodeSystem canonical URL per dataset folder name — the `systems` filter to pass so the
# service searches (approximately) the same document universe the local qrels grade
# against. Versions can still differ between index and dataset; /api/v1/index +
# provenance make that visible instead of silent.
DATASET_CODE_SYSTEMS = {
    "snomed-de": "http://snomed.info/sct",
    "icd10gm-de": "http://fhir.de/CodeSystem/bfarm/icd-10-gm",
    "icd10who-de": "http://hl7.org/fhir/sid/icd-10",  # German displays via the applied BfArM supplement
    "ops-de": "http://fhir.de/CodeSystem/bfarm/ops",
    "icdo3-de": "http://terminology.hl7.org/CodeSystem/icd-o-3",
    "icf-de": "http://hl7.org/fhir/sid/icf",
    "orpha-de": "http://www.orpha.net",
    "loinc-de": "http://loinc.org",
    "snomed-en": "http://snomed.info/sct",
    "snomed-de2en": "http://snomed.info/sct",
    "snomed-en2de": "http://snomed.info/sct",
    "loinc-en": "http://loinc.org",
    "loinc-de2en": "http://loinc.org",
    "loinc-en2de": "http://loinc.org",
    "orpha-en": "http://www.orpha.net",
    "orpha-de2en": "http://www.orpha.net",
    "orpha-en2de": "http://www.orpha.net",
}


def pipeline_label(pipeline: str | dict) -> str:
    """The canonical one-string name of a pipeline.

    Mirrors the ``id`` the service echoes back on every result, so a row in
    results.jsonl and a pipeline in a response are labelled identically and can
    be joined without a lookup table.
    """
    if isinstance(pipeline, str):
        return pipeline
    label = pipeline["retrieve"]
    if pipeline.get("expand"):
        label = f"{pipeline['expand']}>{label}"
    rerank = pipeline.get("rerank")
    if rerank:
        # `rerank` is either an id or {"id", "candidates"} -- candidates lives inside the
        # stage it sizes, so there is no such thing as a pool without a reranker.
        if isinstance(rerank, str):
            rerank = {"id": rerank}
        label += "+" + rerank["id"]
        if rerank.get("candidates"):
            label += f"@{rerank['candidates']}"
    return label


def evaluate_search_service(
    data_path: str,
    split: str = "test",
    k_values=(1, 3, 5, 10, 100),
    *,
    base_url: str = "http://localhost:8080",
    search_path: str = "/api/v1/search",
    pipeline: str | dict = "sapbert",
    systems: list[str] | None = None,
    # TODO: also evaluate at the limits production actually uses.
    #
    # 100 measures a regime no caller is in. The retrieval depth doubles as the
    # ANN beam width (search-service asks Lucene for limit * DESIGNATION_OVERFETCH,
    # so k = 400 here), and a beam that wide hides recall failures that a real
    # request would hit. It did: an approximate-search bug that dropped the two
    # best hits of a filtered query at limit 5 was invisible from this evaluator --
    # aggregate NDCG@10 differed by 0.0000 between the ANN and exhaustive
    # retrievers over 8,993 ICD-10-GM queries while the defect was live in
    # production. The FHIR facade in front of the service caps _count at 10, so
    # every real query runs at a depth this number never touches.
    #
    # Sweeping limit in (5, 10, 100) and reporting each would make that class of
    # bug visible here rather than in a user's search box. It is a real cost --
    # three passes instead of one -- which is why it is a TODO and not a default.
    # tests/test_e2e_regressions.py pins the property at 5 and 10 in the meantime,
    # but it checks one query rather than a whole split.
    limit: int = 100,
    batch_size: int = 256,
    timeout: float = 600.0,
    sample_queries: int | None = None,
) -> EvalResult:
    """Evaluate THROUGH the deployed search-service instead of in-process.

    Same datasets, same qrels, same metrics as the other evaluators — but
    retrieval happens in the running system: its Lucene index, its analyzers,
    its embedding pipeline, its ANN graph.

    ``pipeline`` names what to measure, and is either a retriever id or a full
    pipeline object. Ids are published by GET /api/v1/retrievers and depend on
    what the loaded index was built with; typical ones:

      sapbert         approximate vector search, what production serves
      sapbert_exact   brute-force vector scan (the model-quality upper bound)
      sapbert_bare    the bare-variant embedding field of the same model
      bm25_word       word-level BM25 over the lexical chain (counterpart of the rank_bm25 column)
      bm25_3gram_wb   BM25 over padded character 3-grams (xMEN-style)

      {"retrieve": "sapbert", "rerank": {"id": "qwen3_reranker", "candidates": 200}}

    The sapbert vs sapbert_exact delta on the same dataset is the ANN recall
    loss, measured inside the deployed system.

    Naming a retriever rather than a Lucene vector field is what keeps these
    numbers trustworthy. The predecessor of this function passed a raw field
    name while the query vector always came from whichever single model the
    embed service served, so pointing at another model's field silently
    produced cross-model scores that looked like ordinary results. The service
    now resolves an id to both halves and refuses the combination when the
    index fingerprint and the embed service disagree — so a wrong pairing is a
    400 here instead of a plausible number in results.jsonl.

    Queries go through POST {search_path} in ``batch_size`` chunks; ``limit``
    counts concepts (the service handles the designation over-fetch itself).
    ``systems`` should scope the index to the dataset's CodeSystem (see
    DATASET_CODE_SYSTEMS) — without it, hits from other terminologies push the
    graded codes down and the comparison against the in-process runners loses
    meaning. Entries are FHIR canonical, so "url" or "url|version". Matches are
    graded by concept code (the benchmark's doc id); if the index holds several
    versions of a system, the best score per code counts.

    The returned ``provenance`` carries GET /api/v1/index (index metadata incl.
    embedding fingerprints), the pipeline and the base URL — the sweep records
    it into results.jsonl.
    """
    label = pipeline_label(pipeline)
    return evaluate_search_service_many(
        data_path,
        split=split,
        k_values=k_values,
        base_url=base_url,
        search_path=search_path,
        pipelines=[pipeline],
        systems=systems,
        limit=limit,
        batch_size=batch_size,
        timeout=timeout,
        sample_queries=sample_queries,
    )[label]


# Phase timings the service reported, summed over a whole evaluation. Keyed by
# phase; `wall` and `batches` are this client's own view, so the gap between
# `wall` and `total` is the transport.
_TIMINGS: dict[str, float] = {}
_TIMINGS_LOCK = threading.Lock()


def _record_timings(timings: "dict | None", wall_ms: float, queries: int) -> None:
    with _TIMINGS_LOCK:
        _TIMINGS["wall_ms"] = _TIMINGS.get("wall_ms", 0.0) + wall_ms
        _TIMINGS["batches"] = _TIMINGS.get("batches", 0.0) + 1
        _TIMINGS["queries"] = _TIMINGS.get("queries", 0.0) + queries
        for phase, ms in (timings or {}).items():
            try:
                _TIMINGS[f"{phase}_ms"] = _TIMINGS.get(f"{phase}_ms", 0.0) + float(ms)
            except (TypeError, ValueError):
                continue


def take_timings() -> dict:
    """The phase totals since the last call, and reset.

    Taken per (dataset, split, pipeline) row by the sweep, so each row carries
    the breakdown of its own measurement rather than of the whole run.
    """
    with _TIMINGS_LOCK:
        out = {k: round(v, 3) for k, v in _TIMINGS.items()}
        _TIMINGS.clear()
    return out


def evaluate_search_service_many(
    data_path: str,
    split: str = "test",
    k_values=(1, 3, 5, 10, 100),
    *,
    base_url: str = "http://localhost:8080",
    search_path: str = "/api/v1/search",
    pipelines: "list[str | dict]",
    systems: list[str] | None = None,
    limit: int = 100,
    batch_size: int = 256,
    timeout: float = 600.0,
    sample_queries: int | None = None,
    workers: int = 1,
    leave_one_out: bool = True,
    languages: list[str] | None = None,
) -> "dict[str, EvalResult]":
    """Every pipeline in ``pipelines``, from ONE pass of requests over the split.

    The search API takes a list of retrievers per request and the service is built for it:
    it embeds each query once per distinct MODEL (not once per retriever) and then runs the
    pipelines over the shared vectors. Asking for one retriever at a time -- which is what
    this evaluator used to do, once per (dataset, split, system) combo -- pays that embedding
    again for every variant of the same model. A full sweep has four variants per model
    (approximate/exhaustive x templated/bare), so nineteen of every twenty embeddings were
    of a query the service had already embedded moments earlier.

    Measured against the deployed int service, 256 ICD-10-GM queries: 57.7 s as twenty-three
    separate requests, 41.4 s as one. The saving is exactly the redundant embedding; what
    remains is per-retriever Lucene work, which is real and does not fold.

    It also loads the split once instead of once per system. At 23 systems x 9 splits that
    was 207 loads of the same corpus.

    ``workers`` sends that many request batches concurrently. The server arbitrates: a
    request alternates a GPU embed phase and a CPU search phase, so concurrent batches fill
    each other's idle half. Leave it at 1 to keep the load pattern of a single client.

    ``leave_one_out`` (default on) sends, per query, the relevant codes whose title is
    not the query itself (search-service ``leave_one_out``): a document whose text IS
    the query and whose code is one of those is left out before the service collapses
    documents to concepts. An index that holds every designation of a concept as a
    document of its own, where the queries ARE designations -- SNOMED CT's synonym
    split until 2026-11-04, when the index took SNOMED's titles only -- let every
    retriever find the query itself and score ~1.0 (BM25 included).
    A query equal to its concept's title is left alone: that is the "full overlap"
    case the benchmark means to measure, not a leak -- so on a dataset whose index
    holds titles only, nothing is left out at all. A cross-lingual dataset
    (datasets.CROSS_LINGUAL) leaves nothing out: its queries are not designations
    of the language searched.

    ``languages`` are the designation languages searched (search-service 0.2.8),
    by default the dataset's (datasets.DATASET_LANGUAGES; German). German alone is
    not sent at all, so a German run's requests are the ones from before languages.

    Returns one EvalResult per pipeline, keyed by ``pipeline_label``.
    """
    import threading

    import requests

    from beir.retrieval.evaluation import EvaluateRetrieval

    corpus, queries, qrels = _load_beir(data_path, split, sample_queries)
    k_values = list(k_values)
    labels = [pipeline_label(p) for p in pipelines]

    dataset_name = os.path.basename(os.path.normpath(data_path))
    if systems is None and dataset_name in DATASET_CODE_SYSTEMS:
        systems = [DATASET_CODE_SYSTEMS[dataset_name]]
        log.info("systems defaulted to %s", systems)
    if languages is None:
        languages = dataset_languages(dataset_name)
    if leave_one_out and dataset_name in CROSS_LINGUAL:
        leave_one_out = False
        log.info("leave_one_out off: %s asks across languages", dataset_name)

    qids = list(queries.keys())
    # One results map per pipeline. Chunks write disjoint query ids, so with several
    # workers the only shared state is the dict itself, which CPython's GIL makes safe for
    # whole-key assignment -- there is no read-modify-write here.
    results: dict[str, dict[str, dict[str, float]]] = {lab: {} for lab in labels}
    outside_corpus = 0
    outside_lock = threading.Lock()

    local = threading.local()

    def session() -> "requests.Session":
        s = getattr(local, "s", None)
        if s is None:
            s = requests.Session()
            # One pooled connection per worker; the default pool of 10 is shared per-Session
            # and a per-thread Session would otherwise open a new TCP+TLS connection per call.
            s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=4))
            s.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=4))
            local.s = s
        return s

    log.info(
        "Querying %s%s [%d pipelines] with %d queries ...",
        base_url, search_path, len(pipelines), len(qids),
    )

    def own_codes(qid: str) -> list[str]:
        text = queries[qid].strip().lower()
        return sorted(
            code for code, rel in (qrels.get(qid) or {}).items()
            if rel > 0 and ((corpus.get(code) or {}).get("title") or "").strip().lower() != text
        )

    def run_chunk(chunk: list[str]) -> None:
        nonlocal outside_corpus
        body = {
            "queries": [queries[qid] for qid in chunk],
            "retrievers": list(pipelines),
            "limit": limit,
            # Every retriever the way its id says (search-service c0ad8507): an
            # ANN id walks the graph at this depth and an `_exact` id scans,
            # so the two rows of a pair differ by exactly the ANN recall loss.
            # Under the service's default ("auto") a filtered request at this
            # limit is scanned either way and the pair would be two copies --
            # which is what it was in every run before 2026-09-16.
            "vector_mode": "named",
        }
        if systems:
            body["systems"] = systems
        if languages != ["de"]:
            body["languages"] = languages
        if leave_one_out:
            body["leave_one_out"] = [own_codes(qid) for qid in chunk]
        wall_started = time.perf_counter()
        resp = session().post(f"{base_url}{search_path}", json=body, timeout=timeout)
        wall_ms = (time.perf_counter() - wall_started) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"search failed: {resp.status_code} {resp.text[:500]}")
        payload = resp.json()
        # WHERE THE TIME WENT, as the service measured it.
        #
        # This client sees one number per batch: the wall time of a POST. Inside
        # it are an embed call to a GPU service, one Lucene search per pipeline
        # and possibly a rerank -- and no arithmetic on the total separates a
        # cold embedder from a slow ANN graph. The service reports its own
        # boundaries now, so they are collected here rather than inferred, and
        # the difference between the sum of them and the wall time is the
        # network and the JSON, which is itself worth seeing.
        _record_timings(payload.get("timings"), wall_ms, len(chunk))
        entries = payload.get("results") or []
        if len(entries) != len(chunk):
            raise RuntimeError(
                f"batch response has {len(entries)} entries for {len(chunk)} terms"
            )
        missed = 0
        for qid, entry in zip(chunk, entries):
            if entry.get("error"):
                log.warning("service error for %r: %s", queries[qid], entry["error"])
            per_pipeline: dict[str, dict[str, float]] = {lab: {} for lab in labels}
            for response in entry.get("retrievers") or []:
                rid = response.get("id")
                if rid not in per_pipeline:
                    # An id the request did not ask for, or one shaped differently from
                    # pipeline_label. Dropping it silently would land as a pipeline with no
                    # results and an nDCG of 0.0, which reads like a bad retriever.
                    log.warning("unexpected retriever id in response: %r", rid)
                    continue
                if response.get("error"):
                    log.warning(
                        "pipeline %s failed for %r: %s", rid, queries[qid], response["error"]
                    )
                scores = per_pipeline[rid]
                for match in response.get("matches") or []:
                    code = match.get("code")
                    if not code:
                        continue
                    if code not in corpus:
                        missed += 1
                    score = float(match.get("score", 0.0))
                    if score > scores.get(code, float("-inf")):
                        scores[code] = score
            for lab in labels:
                results[lab][qid] = per_pipeline[lab]
        if missed:
            with outside_lock:
                outside_corpus += missed

    chunks = [qids[i : i + batch_size] for i in range(0, len(qids), batch_size)]
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            # list() so the first exception is raised here rather than swallowed into a
            # half-measured split that still writes a row.
            list(pool.map(run_chunk, chunks))
    else:
        for chunk in chunks:
            run_chunk(chunk)

    if outside_corpus:
        # Expected, not a fault: the index holds whole terminologies, a dataset's
        # corpus is the part of one its questions are about (e.g. the explicit
        # ClaML classes), and a code outside it cannot be relevant -- so it is a
        # miss, exactly as a wrong code inside it would be. At WARNING this put
        # a warning into every row of every sweep that was the design working.
        log.info(
            "%d returned codes are outside the dataset's corpus (the index holds the "
            "whole terminology); they count as misses, like any non-relevant code",
            outside_corpus,
        )

    index_info = None
    try:
        index_info = requests.get(f"{base_url}/api/v1/index", timeout=30).json()
    except Exception as e:  # provenance is best-effort, the metrics stand either way
        log.warning("GET /api/v1/index failed: %s", e)

    out: dict[str, EvalResult] = {}
    for pipeline, lab in zip(pipelines, labels):
        ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results[lab], k_values)
        mrr = EvaluateRetrieval.evaluate_custom(qrels, results[lab], k_values, metric="mrr")
        out[lab] = EvalResult(
            ndcg=ndcg, map=_map, recall=recall, precision=precision, mrr=mrr,
            results=results[lab], qrels=qrels, n_docs=len(corpus), n_queries=len(queries),
            provenance={
                "execution": "search-service",
                "base_url": base_url,
                "pipeline": pipeline,
                **({"index_info": index_info} if index_info is not None else {}),
            },
        )
    return out


_OVERLAP_CACHE: "dict[str, dict[str, float] | None]" = {}


def _overlap_by_query(data_path: str) -> "dict[str, float] | None":
    """Query id -> lexical overlap, read once per dataset.

    Called once per (dataset, split, system), and the file it reads is the whole query
    set: 95,881 lines for icd10gm-de, parsed twenty-three times per split to produce
    twenty-three copies of the same dictionary. The map depends on the dataset alone, so
    it is cached on it. A sweep is a single process over datasets that do not change
    under it; nothing here rereads a file to notice an edit.
    """
    if data_path in _OVERLAP_CACHE:
        return _OVERLAP_CACHE[data_path]
    qfile = os.path.join(data_path, "queries.jsonl")
    if not os.path.exists(qfile):
        _OVERLAP_CACHE[data_path] = None
        return None
    overlap: "dict[str, float]" = {}
    with open(qfile, encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            ov = q.get("metadata", {}).get("overlap")
            if ov is not None:
                overlap[q["_id"]] = ov
    _OVERLAP_CACHE[data_path] = overlap
    return overlap


def stratify_by_overlap(results, qrels, data_path, k=10, overlap=None):
    """Bin Hits@k / MRR by query-answer lexical overlap (Ngo et al. Fig. 3).

    Shows where dense retrieval earns its keep: the low-overlap queries where a
    lexical baseline (BM25) collapses. Without `overlap`, reads the per-query
    word overlap from queries.jsonl (GenericDataLoader drops query metadata).
    With it -- {query id: overlap}, e.g. one axis of lexical_overlap.load() --
    bins by that instead.
    """
    if overlap is None:
        overlap = _overlap_by_query(data_path)
    if overlap is None:
        return None

    def bucket(ov):
        if ov == 0.0:
            return "0.0  (no overlap)"
        if ov < 0.5:
            return "(0, 0.5)"
        if ov < 1.0:
            return "[0.5, 1.0)"
        return "1.0  (full overlap)"

    agg = defaultdict(lambda: {"n": 0, "hits": 0, "rr": 0.0})
    for qid, rels in qrels.items():
        if qid not in overlap or qid not in results:
            continue
        gold = {d for d, r in rels.items() if r > 0}
        ranked = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)
        rank = next((i for i, (d, _) in enumerate(ranked, 1) if d in gold), None)
        b = agg[bucket(overlap[qid])]
        b["n"] += 1
        if rank and rank <= k:
            b["hits"] += 1
        if rank:
            b["rr"] += 1.0 / rank
    return agg


#: The bins of the fine stratification: queries strictly between 0 and 1, in steps
#: of this width. Exactly 0 and exactly 1 are points of their own.
FINE_WIDTH = 0.05


def first_relevant_ranks(results, qrels) -> "dict[str, int | None]":
    """Per query: the rank (1-based) of its first relevant document in what the
    system returned, or None when none of them came back (within the depth it
    was asked for). Every aggregate of a row -- Hits@k, MRR, the overlap
    strata -- is a function of these for a query with one relevant concept,
    and they are what an analysis the aggregates did not foresee needs
    (per-query.jsonl beside a run).
    """
    out: "dict[str, int | None]" = {}
    for qid, rels in qrels.items():
        if qid not in results:
            continue
        gold = {d for d, r in rels.items() if r > 0}
        ranked = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)
        out[qid] = next((i + 1 for i, (d, _) in enumerate(ranked) if d in gold), None)
    return out


def stratify_fine(results, qrels, overlap, k=10, width=FINE_WIDTH):
    """Hits@k by overlap in fine bins: the same numbers as stratify_by_overlap, with
    the middle two buckets cut into steps of ``width`` -- for a figure whose x axis
    is the overlap itself rather than four categories.

    Returns {"width", "zero": {n, hits@k}, "one": {n, hits@k}, "bins": [{lo, n,
    hits@k}, ...]}, bins in order and only those that hold a query.
    """
    import math

    bins: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    edge = {"zero": [0, 0], "one": [0, 0]}
    for qid, rels in qrels.items():
        if qid not in overlap or qid not in results:
            continue
        gold = {d for d, r in rels.items() if r > 0}
        ranked = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)[:k]
        hit = int(any(d in gold for d, _ in ranked))
        ov = overlap[qid]
        slot = edge["zero"] if ov <= 0.0 else edge["one"] if ov >= 1.0 else bins[min(int(math.floor(ov / width)), int(round(1 / width)) - 1)]
        slot[0] += 1
        slot[1] += hit
    rate = lambda n, h: round(h / n, 4) if n else None  # noqa: E731
    return {
        "width": width,
        "zero": {"n": edge["zero"][0], f"hits@{k}": rate(*edge["zero"])},
        "one": {"n": edge["one"][0], f"hits@{k}": rate(*edge["one"])},
        "bins": [
            {"lo": round(i * width, 4), "n": n, f"hits@{k}": rate(n, h)}
            for i, (n, h) in sorted(bins.items())
        ],
    }


def format_report(
    result: EvalResult,
    *,
    model: str,
    dataset: str,
    split: str,
    n_docs: int,
    n_queries: int,
    strat=None,
) -> str:
    """Render the human-readable summary block for one evaluation run.

    Mirrors the report the predecessor script printed: a header with model /
    dataset info, one line per metric family, and — if ``strat`` (the output of
    :func:`stratify_by_overlap`) is given — the overlap stratification table.
    """
    lines: list[str] = []
    lines.append("")
    lines.append("=" * 60)
    lines.append(f"  model:   {model}")
    lines.append(f"  dataset: {dataset} [{split}]  ({n_docs} docs, {n_queries} queries)")
    lines.append("=" * 60)
    for name, scores in [("nDCG", result.ndcg), ("MAP", result.map), ("Recall", result.recall),
                         ("P", result.precision), ("MRR", result.mrr)]:
        lines.append("  " + "   ".join(f"{k}: {v:.4f}" for k, v in scores.items()))
    lines.append("=" * 60)

    if strat:
        lines.append("  Hits@10 / MRR by query-answer lexical overlap:")
        for b in ["0.0  (no overlap)", "(0, 0.5)", "[0.5, 1.0)", "1.0  (full overlap)"]:
            if b in strat:
                s = strat[b]
                lines.append(f"    {b:<22} n={s['n']:<5} Hits@10={s['hits']/s['n']:.3f}"
                             f"   MRR={s['rr']/s['n']:.3f}")
        lines.append("=" * 60)

    return "\n".join(lines)
