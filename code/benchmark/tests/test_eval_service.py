"""Offline test for the search-service runner: a stub HTTP server speaks the
service's /api/v1 protocol, so the whole client path — chunking, pipeline
selection, code-level score mapping, version dedup, provenance — runs without the
real service, an index, or any model."""

from __future__ import annotations

import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from retrieval_benchmark.beir import SYNONYM, build_dataset
from retrieval_benchmark.concept import Concept
from retrieval_benchmark.eval import (
    evaluate_search_service,
    evaluate_search_service_many,
    pipeline_label,
)


class StubService(BaseHTTPRequestHandler):
    """Answers POST /api/v1/search by 'retrieving' the concept whose code is
    hidden in the query text (queries look like 'find <CODE>'), plus a decoy —
    and GET /api/v1/index with a fingerprint. Records requests for assertions."""

    requests: list[dict] = []
    #: retriever id, if any, whose matches come back in the wrong order
    weak: str | None = None
    #: retriever id, if any, that makes the whole request fail with a 400
    broken: str | None = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubService.requests.append(body)
        # A retriever the service refuses. The real one answers RFC 9457 problem+json
        # and fails the WHOLE request, which is exactly why one bad id must not be
        # allowed to take a split's other twenty-two rows with it.
        if StubService.broken and StubService.broken in body["retrievers"]:
            payload = json.dumps({"title": "unknown retriever",
                                  "detail": StubService.broken}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/problem+json")
            self.end_headers()
            self.wfile.write(payload)
            return
        results = []
        for term in body["queries"]:
            code = term.split()[-1]
            matches = [
                # same code from two index versions: the better score must win
                {"rank": 1, "code": code, "system": "urn:test", "version": "2026", "score": 0.9},
                {"rank": 2, "code": code, "system": "urn:test", "version": "2025", "score": 0.7},
                {"rank": 3, "code": "DECOY", "system": "urn:test", "version": "2026",
                 "score": 0.2},
            ]
            # One entry per REQUESTED retriever, which is what the real service does:
            # a batch may name several, and each is answered separately over vectors the
            # service embedded once per model.
            results.append(
                {"query": term,
                 "retrievers": [
                     {"id": pipeline_label(p), "score": "cosine",
                      # The decoy OUTSCORES the answer for one nominated id, so a test
                      # can tell the per-retriever results apart rather than assuming
                      # the demultiplexing worked because every score matched. Scores
                      # decide the ranking, not the order of this list.
                      "matches": ([dict(m, score=1.0 - m["score"]) for m in matches]
                                  if pipeline_label(p) == StubService.weak
                                  else matches)}
                     for p in body["retrievers"]]}
            )
        payload = json.dumps(
            {"results": results, "index": {"embedding_fingerprint": "stub-fp"}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        payload = json.dumps(
            {"embedding_fingerprint": "stub-fp", "documents": 3,
             "systems": [{"system": "urn:test", "version": "2026",
                          "canonical": "urn:test|2026", "documents": 3}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # keep pytest output clean
        pass


@pytest.fixture
def dataset(tmp_path):
    concepts = {
        "E11": Concept("E11", "Diabetes mellitus Typ 2", ["find E11"], kind="category"),
        "J45": Concept("J45", "Asthma bronchiale", ["find J45"], kind="category"),
        "I20": Concept("I20", "Angina pectoris", ["find I20"], kind="category"),
    }
    out = tmp_path / "ds"
    build_dataset(concepts, out, corpus_kinds={"category"})
    return str(out)


def _serve():
    server = HTTPServer(("127.0.0.1", 0), StubService)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_evaluate_through_stub_service(dataset):
    StubService.requests = []
    StubService.weak = None
    StubService.broken = None
    server = _serve()
    try:
        result = evaluate_search_service(
            dataset,
            split=SYNONYM,
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipeline="sapbert_exact",
            systems=["urn:test"],
            limit=10,
            batch_size=2,  # 3 queries -> 2 requests: chunking is exercised
        )
    finally:
        server.shutdown()

    # the stub always ranks the right code first -> perfect retrieval
    assert result.ndcg["NDCG@10"] == 1.0
    assert result.n_queries == 3

    # version dedup: best score per code survives
    scores = next(iter(result.results.values()))
    assert max(scores.values()) == pytest.approx(0.9)

    # chunking + request shape
    assert len(StubService.requests) == 2
    first = StubService.requests[0]
    assert first["retrievers"] == ["sapbert_exact"]
    assert first["systems"] == ["urn:test"]
    assert first["limit"] == 10
    # designationOverfetch is gone: limit counts concepts and the service handles
    # the over-fetch, so there is no knob here to get wrong.
    assert "designationOverfetch" not in first

    # provenance carries the index fingerprint for results.jsonl
    assert result.provenance["pipeline"] == "sapbert_exact"
    assert result.provenance["index_info"]["embedding_fingerprint"] == "stub-fp"


def test_rerank_pipeline_is_sent_as_an_object(dataset):
    """A pipeline with a reranker travels as {retrieve, rerank:{id, candidates}}.

    candidates lives inside the rerank stage, so a pool without a reranker cannot
    be expressed — there is no client-side rule to keep in sync with the server.
    """
    StubService.requests = []
    StubService.weak = None
    StubService.broken = None
    server = _serve()
    pipeline = {"retrieve": "sapbert", "rerank": {"id": "qwen3_reranker", "candidates": 50}}
    try:
        result = evaluate_search_service(
            dataset,
            split=SYNONYM,
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipeline=pipeline,
            systems=["urn:test|2026"],  # canonical form with a pinned version
            limit=10,
            batch_size=3,
        )
    finally:
        server.shutdown()

    sent = StubService.requests[0]
    assert sent["retrievers"] == [pipeline]
    assert sent["systems"] == ["urn:test|2026"]

    # The label the sweep records matches the canonical id the service echoes back,
    # so a results.jsonl row and a response pipeline are joinable.
    assert pipeline_label(pipeline) == "sapbert+qwen3_reranker@50"
    assert result.provenance["pipeline"] == pipeline


def test_service_error_is_raised_with_the_problem_detail(dataset):
    """A 4xx must fail loudly: the service's problem+json names the unavailable
    retriever, which is the whole point of asking it for ids."""

    class Rejecting(StubService):
        def do_POST(self):
            payload = json.dumps(
                {"status": 400, "title": "Unknown retriever",
                 "detail": "no retriever 'biolord'. Available: [bm25_word, sapbert]"}
            ).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/problem+json")
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Rejecting)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RuntimeError, match="biolord"):
            evaluate_search_service(
                dataset,
                split=SYNONYM,
                base_url=f"http://127.0.0.1:{server.server_port}",
                pipeline="biolord",
                systems=["urn:test"],
            )
    finally:
        server.shutdown()


def test_many_pipelines_travel_in_one_request_and_come_back_apart(dataset):
    """Several retrievers, one pass of requests, results kept separate.

    This is the sweep's fast path. It exists because the service embeds a query once per
    MODEL and then runs every named pipeline over that vector -- so asking for one
    retriever at a time re-embeds the same query for each of the four variants a model
    has. What must not happen is the saving arriving with the results mixed up, which
    would look like a retrieval difference rather than a bug, so the stub deliberately
    returns a DIFFERENT ranking for one of the ids.
    """
    StubService.requests = []
    StubService.weak = "sapbert_exact"
    server = _serve()
    try:
        got = evaluate_search_service_many(
            dataset,
            split=SYNONYM,
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipelines=["sapbert", "sapbert_exact", "bm25_word"],
            systems=["urn:test"],
            limit=10,
            batch_size=2,
        )
    finally:
        server.shutdown()

    assert sorted(got) == ["bm25_word", "sapbert", "sapbert_exact"]
    # one pass of requests for all three, not one pass each
    assert len(StubService.requests) == 2
    assert StubService.requests[0]["retrievers"] == ["sapbert", "sapbert_exact", "bm25_word"]

    # the two well-behaved ids retrieve perfectly; the nominated one does not, and the
    # difference lands on the right row
    assert got["sapbert"].ndcg["NDCG@10"] == 1.0
    assert got["bm25_word"].ndcg["NDCG@10"] == 1.0
    assert got["sapbert_exact"].ndcg["NDCG@10"] < 1.0

    # each result carries its own pipeline in provenance, not the batch's first
    assert got["bm25_word"].provenance["pipeline"] == "bm25_word"


def test_one_pipeline_through_many_matches_the_single_evaluator(dataset):
    """evaluate_search_service is now a wrapper. It must still answer the same.

    A refactor that changed the numbers by a rounding step would be invisible in a
    results file and fatal to comparing it with older ones.
    """
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        StubService.requests = []
        StubService.weak = None
        one = evaluate_search_service(
            dataset, split=SYNONYM, base_url=base, pipeline="sapbert",
            systems=["urn:test"], limit=10, batch_size=2,
        )
        StubService.requests = []
        many = evaluate_search_service_many(
            dataset, split=SYNONYM, base_url=base, pipelines=["sapbert"],
            systems=["urn:test"], limit=10, batch_size=2,
        )["sapbert"]
    finally:
        server.shutdown()

    assert one.ndcg == many.ndcg
    assert one.recall == many.recall
    assert one.results == many.results


def test_workers_do_not_change_the_answer(dataset):
    """Concurrent request batches must produce the same rows as sequential ones.

    Each chunk writes disjoint query ids, so this is a property of the code rather than
    a hope -- but it is the kind of property that stops holding silently the moment
    someone accumulates into a shared structure, and the failure would read as noise in
    a metric.
    """
    server = _serve()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        StubService.weak = None
        kw = dict(split=SYNONYM, base_url=base,
                  pipelines=["sapbert", "bm25_word"], systems=["urn:test"],
                  limit=10, batch_size=1)  # 3 queries -> 3 chunks -> real concurrency
        serial = evaluate_search_service_many(dataset, workers=1, **kw)
        parallel = evaluate_search_service_many(dataset, workers=3, **kw)
    finally:
        server.shutdown()

    for pipeline in ("sapbert", "bm25_word"):
        assert serial[pipeline].results == parallel[pipeline].results
        assert serial[pipeline].ndcg == parallel[pipeline].ndcg


def test_one_refused_retriever_does_not_lose_the_others(dataset, tmp_path, capsys):
    """A batch that fails is re-measured one at a time, so 22 good rows survive.

    The service fails a whole request when any named retriever is unavailable -- which
    is the right behaviour there, and the reason batching cannot be allowed to make one
    bad id cost a split. sweep.py's _through_service tries the batch and degrades.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sweep_mod", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "sweep.py")
    sweep_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep_mod)

    StubService.requests = []
    StubService.weak = None
    StubService.broken = "nope"
    server = _serve()

    class Args:
        index_url = f"http://127.0.0.1:{server.server_port}"
        sample_queries = None
        service_workers = 1
        limit = 10

    try:
        got = sweep_mod._through_service(
            Args(), pathlib.Path(dataset), SYNONYM, ["sapbert", "nope", "bm25_word"])
    finally:
        server.shutdown()

    assert sorted(got) == ["bm25_word", "sapbert"]
    assert got["sapbert"].ndcg["NDCG@10"] == 1.0
    # the batch was tried first, then each system on its own
    assert StubService.requests[0]["retrievers"] == ["sapbert", "nope", "bm25_word"]
    assert ["sapbert"] in [r["retrievers"] for r in StubService.requests]


def _hand_dataset(tmp_path):
    """A BEIR folder by hand: one query that is NOT its concept's title (a
    designation of it) and one that IS the title, case aside."""
    d = tmp_path / "hand"
    (d / "qrels").mkdir(parents=True)
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "237101004", "title": "Leukorrhö", "text": ""}) + "\n"
        + json.dumps({"_id": "E11", "title": "Diabetes mellitus Typ 2", "text": ""}) + "\n",
        encoding="utf-8")
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "find 237101004", "metadata": {"split": "synonym"}}) + "\n"
        + json.dumps({"_id": "q2", "text": "diabetes mellitus typ 2 ", "metadata": {"split": "synonym"}}) + "\n",
        encoding="utf-8")
    (d / "qrels" / "synonym.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\t237101004\t1\nq2\tE11\t1\n", encoding="utf-8")
    return str(d)


def test_leave_one_out_sends_each_querys_codes_unless_the_query_is_the_title(tmp_path):
    """The service leaves out a document only if its text is the query AND its code
    is one of these. A query equal to its concept's title sends none: the title is
    what the benchmark measures (the full-overlap case), not a leak."""
    StubService.requests = []
    StubService.weak = None
    StubService.broken = None
    server = _serve()
    try:
        evaluate_search_service_many(
            _hand_dataset(tmp_path), split="synonym",
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipelines=["bm25_word"], systems=["urn:test"], limit=10, batch_size=10,
        )
    finally:
        server.shutdown()
    body = StubService.requests[-1]
    by_query = dict(zip(body["queries"], body["leave_one_out"]))
    assert by_query["find 237101004"] == ["237101004"]
    assert by_query["diabetes mellitus typ 2 "] == []


def test_leave_one_out_can_be_turned_off(tmp_path):
    StubService.requests = []
    server = _serve()
    try:
        evaluate_search_service_many(
            _hand_dataset(tmp_path), split="synonym",
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipelines=["bm25_word"], limit=10, leave_one_out=False,
        )
    finally:
        server.shutdown()
    assert "leave_one_out" not in StubService.requests[-1]


def test_fine_stratification_bins_the_middle_and_keeps_the_edges_apart():
    from retrieval_benchmark.eval.runner import stratify_fine

    qrels = {q: {"A": 1} for q in ("z", "o", "m1", "m2", "m3")}
    results = {q: {"A": 1.0} for q in ("z", "o", "m1")}
    results.update({q: {"B": 1.0} for q in ("m2", "m3")})
    overlap = {"z": 0.0, "o": 1.0, "m1": 0.12, "m2": 0.14, "m3": 0.97}
    f = stratify_fine(results, qrels, overlap, k=10, width=0.05)
    assert f["zero"] == {"n": 1, "hits@10": 1.0}
    assert f["one"] == {"n": 1, "hits@10": 1.0}
    assert f["bins"] == [
        {"lo": 0.1, "n": 2, "hits@10": 0.5},
        {"lo": 0.95, "n": 1, "hits@10": 0.0},
    ]


def _named(tmp_path, name: str) -> str:
    """The hand dataset under a dataset's folder name, which is what the runner keys on."""
    import shutil

    return shutil.move(_hand_dataset(tmp_path), str(tmp_path / name))


def _last_body(path: str) -> dict:
    StubService.requests = []
    StubService.weak = None
    StubService.broken = None
    server = _serve()
    try:
        evaluate_search_service_many(
            path, split="synonym",
            base_url=f"http://127.0.0.1:{server.server_port}",
            pipelines=["bm25_word"], systems=["urn:test"], limit=10, batch_size=10,
        )
    finally:
        server.shutdown()
    return StubService.requests[-1]


def test_a_german_dataset_names_no_languages(tmp_path):
    # The request from before languages, byte for byte: German is the default.
    assert "languages" not in _last_body(_named(tmp_path, "snomed-de"))


def test_an_english_dataset_searches_english_and_leaves_its_own_designation_out(tmp_path):
    body = _last_body(_named(tmp_path, "snomed-en"))
    assert body["languages"] == ["en"]
    assert "leave_one_out" in body


def test_across_languages_nothing_is_left_out(tmp_path):
    # A German query is no English designation; an identical cognate is a find.
    body = _last_body(_named(tmp_path, "snomed-de2en"))
    assert body["languages"] == ["en"]
    assert "leave_one_out" not in body
    (tmp_path / "x").mkdir()
    en2de = _last_body(_named(tmp_path / "x", "snomed-en2de"))
    assert "languages" not in en2de and "leave_one_out" not in en2de
