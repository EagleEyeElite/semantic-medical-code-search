"""A job serves a SET of rerankers, and a request picks one.

WHY THIS SHAPE. Which reranker answered used to be a property of the JOB:
comparing two of them on one query meant restarting the job between them, so
the two answers could never be held side by side and nothing could say whether
a reranker helped. It is a property of the request now, which is what makes the
console's A/B possible at all.

The cases worth pinning are the ones where picking goes wrong quietly: a name
the job does not serve, and a request that names none.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rerank import main  # noqa: E402
from rerank.readiness import Readiness  # noqa: E402
from rerank.schemas import RerankedItem  # noqa: E402

BGE = "BAAI-bge-reranker-v2-m3"
QWEN = "Qwen-Qwen3-Reranker-0.6B"


class StubReranker:
    """Returns the documents unchanged, tagged with which model ran."""

    def __init__(self, name):
        self.name = name
        # The status rows read the wrapper's model for its device, exactly as
        # they do for a real one.
        self.model = type("M", (), {"device": "cuda:0", "parameters": staticmethod(lambda: iter(()))})()

    def rerank(self, request):
        return [RerankedItem(doc=f"{self.name}:{d}", score=1.0) for d in request.preliminaryResults]


@pytest.fixture
def serving(monkeypatch):
    monkeypatch.setattr(main, "_load_everything", lambda: None)
    monkeypatch.setattr(main, "readiness", Readiness(main.STEPS) if hasattr(main, "STEPS") else main.readiness)
    monkeypatch.setattr(main, "RERANK_SPECS", [f"{BGE}@1.0.0", f"{QWEN}@1.0.1"])
    monkeypatch.setattr(main, "RERANK_NAMES", [BGE, QWEN])
    monkeypatch.setattr(main, "RERANK_DEFAULT", BGE)
    monkeypatch.setattr(main, "rerankers", {BGE: StubReranker(BGE), QWEN: StubReranker(QWEN)})
    main.readiness.force_ready() if hasattr(main.readiness, "force_ready") else None
    with TestClient(main.app) as c:
        yield c


def _post(client, **kw):
    body = {"term": "Zuckerkrankheit", "preliminaryResults": ["a", "b"], **kw}
    return client.post("/rerank", json=body)


def test_the_set_is_parsed_in_order_and_each_name_appears_once():
    parse = lambda raw: [s.strip() for s in raw.split(",") if s.strip()]  # noqa: E731
    assert list(dict.fromkeys(parse(f" {BGE}@1.0.0 , {QWEN}@1.0.1 "))) == [
        f"{BGE}@1.0.0",
        f"{QWEN}@1.0.1",
    ]
    # Two specs of one model would be one wrapper under two names, and the
    # second would silently win.
    assert list(dict.fromkeys(parse(f"{BGE}@1.0.0,{BGE}@1.0.0"))) == [f"{BGE}@1.0.0"]


def test_a_request_that_names_a_reranker_gets_that_one(serving):
    r = _post(serving, model=QWEN)
    assert r.status_code == 200, r.text
    assert r.json()["model"] == f"{QWEN}@1.0.1"
    assert [i["doc"] for i in r.json()["rerankedResults"]] == [f"{QWEN}:a", f"{QWEN}:b"]


def test_the_full_spec_names_it_too(serving):
    # The frontend holds specs (name@version); the id is the bare name. Both
    # have to reach the same model, or a caller has to know which spelling the
    # service happens to want.
    r = _post(serving, model=f"{QWEN}@1.0.1")
    assert r.status_code == 200 and r.json()["model"] == f"{QWEN}@1.0.1"


def test_a_request_that_names_none_gets_the_first(serving):
    r = _post(serving)
    assert r.status_code == 200
    assert r.json()["model"] == f"{BGE}@1.0.0"


def test_a_reranker_this_job_does_not_serve_is_refused_not_substituted(serving):
    # The caller is comparing two rerankers. Answering with a different one
    # than was asked for looks exactly like an answer.
    r = _post(serving, model="BAAI-bge-reranker-base")
    assert r.status_code == 400
    assert "does not serve" in r.json()["detail"]
    assert BGE in r.json()["detail"] and QWEN in r.json()["detail"]


def test_a_job_with_no_reranker_says_so(serving, monkeypatch):
    monkeypatch.setattr(main, "RERANK_SPECS", [])
    monkeypatch.setattr(main, "RERANK_NAMES", [])
    monkeypatch.setattr(main, "RERANK_DEFAULT", None)
    monkeypatch.setattr(main, "rerankers", {})
    r = _post(serving)
    assert r.status_code == 503 and "without a reranker" in r.json()["detail"]


def test_status_lists_every_reranker_the_job_serves(serving, monkeypatch):
    monkeypatch.setattr(main, "_held", {})
    status = main.rerankers_status()
    assert sorted(status) == sorted([BGE, QWEN])
    assert status[BGE]["model"] == f"{BGE}@1.0.0"
    assert status[QWEN]["model"] == f"{QWEN}@1.0.1"
    assert status[BGE]["loaded"] is True


def test_status_is_none_when_the_job_serves_none(monkeypatch):
    monkeypatch.setattr(main, "RERANK_NAMES", [])
    assert main.rerankers_status() is None


def test_a_reranker_the_deployment_does_not_allow_is_refused_at_startup(monkeypatch):
    """The allowed set is the deployment's; the loaded set is a restart's.

    The profile is written by CI and carries RERANK_MODELS_ALLOWED; the set a
    job loads comes from a restart, which anyone with the proxy can ask for.
    Without this check the second could name a model the deployment never
    offered -- one with no declared footprint to plan the load against and no
    row on /system to show it.
    """
    monkeypatch.setattr(main, "RERANK_SPECS", [f"{QWEN}@1.0.1"])
    monkeypatch.setattr(main, "RERANK_NAMES", [QWEN])
    monkeypatch.setattr(main, "RERANK_ALLOWED", [f"{BGE}@1.0.0"])
    monkeypatch.setattr(main, "rerankers", {})
    with pytest.raises(RuntimeError, match="does not allow"):
        main._load_reranker()


def test_a_job_registered_without_an_allowed_set_refuses_to_start(monkeypatch):
    # A deployment that does not say what it allows has not said, and there is
    # nothing to hold the request against.
    monkeypatch.setattr(main, "RERANK_SPECS", [f"{BGE}@1.0.0"])
    monkeypatch.setattr(main, "RERANK_NAMES", [BGE])
    monkeypatch.setattr(main, "RERANK_ALLOWED", [])
    monkeypatch.setattr(main, "rerankers", {})
    with pytest.raises(RuntimeError, match="RERANK_MODELS_ALLOWED is empty"):
        main._load_reranker()


def test_a_subset_of_the_allowed_set_is_fine(monkeypatch):
    # A job holds what it was asked for, which is normally fewer than the
    # deployment offers -- the rest are a tick away on /system.
    loaded = []
    monkeypatch.setattr(main, "RERANK_SPECS", [f"{BGE}@1.0.0"])
    monkeypatch.setattr(main, "RERANK_NAMES", [BGE])
    monkeypatch.setattr(main, "RERANK_ALLOWED", [f"{BGE}@1.0.0", f"{QWEN}@1.0.1"])
    monkeypatch.setattr(main, "rerankers", {})
    monkeypatch.setattr(main, "_resolve_registry_model", lambda kind, spec, step=None: f"/models/{kind}")
    monkeypatch.setattr(main, "_reranker_reserve_bytes", lambda name: 1)
    monkeypatch.setattr(main, "load_reranker", lambda path: loaded.append(path) or StubReranker(BGE))
    monkeypatch.setattr(main, "_account_own_tenants", lambda: None)
    main._load_reranker()
    assert list(main.rerankers) == [BGE]


def test_two_rerankers_and_three_embedders_do_not_fit_one_card(monkeypatch):
    """int's own set, by the numbers the deployment declares.

    BioLORD 1.25 + arctic 2.30 + e5-large 2.25 = 5.80 on the embedders,
    bge 2.30 + Qwen3-0.6B 2.50 = 4.80 on the first card whatever the plan
    says. 10.60 GiB against an 11 GiB card leaves 0.40 --
    and the plan keeps 2 GiB free for the activations a query needs, so this
    wants two cards.

    int came back with all six on one card and every reranked search failed
    with "the rerank service returned no result". The arithmetic was never
    wrong; the plan was asked with the reservation of the ONE reranker the job
    happened to be running.
    """
    from rerank import placement

    GiB = 1024**3
    embedders = [int(1.25 * GiB), int(2.30 * GiB), int(2.25 * GiB)]
    with_both = int((2.30 + 2.50) * GiB)
    with_one = int(2.30 * GiB)
    card = 11 * GiB

    assert placement.cards_needed(embedders, card, with_both) == 2
    # One reranker is the set int starts with, and it fits.
    assert placement.cards_needed(embedders, card, with_one) == 1


def test_the_headroom_is_what_makes_the_difference(monkeypatch):
    # Without the 2 GiB kept free the six tenants "fit" 11 GiB with 0.40 to
    # spare, which is what the card actually showed: 11.0 of 11.0 used.
    from rerank import placement

    GiB = 1024**3
    embedders = [int(1.25 * GiB), int(2.30 * GiB), int(2.25 * GiB)]
    with_both = int((2.30 + 2.50) * GiB)
    assert sum(embedders) + with_both < 11 * GiB
    assert sum(embedders) + with_both > 11 * GiB - placement.HEADROOM_BYTES


class Boom:
    """A reranker that fails the way a packed card does."""

    def __init__(self, error):
        self._error = error
        self.model = type("M", (), {"device": "cuda:0", "parameters": staticmethod(lambda: iter(()))})()

    def rerank(self, request):
        raise self._error


def test_a_card_with_no_room_is_507_and_says_so(serving, monkeypatch):
    """The failure int actually had, answered in words.

    Every failure in here used to leave the endpoint as an unhandled exception
    -- a bare 500 -- and search-service reported "the rerank service returned
    no result" whatever had happened. That sentence was all int said while the
    real cause was a card at 11.0 of 11.0 GiB.
    """
    monkeypatch.setitem(main.rerankers, BGE, Boom(RuntimeError("CUDA out of memory. Tried to allocate 7.29 GiB")))
    r = _post(serving, model=BGE)
    assert r.status_code == 507
    detail = r.json()["detail"]
    assert BGE in detail
    # The number of candidates is the thing a caller can change, so it is said.
    assert "2 candidates" in detail
    assert "rerank fewer" in detail


def test_a_reranker_that_breaks_is_502_with_the_reason(serving, monkeypatch):
    monkeypatch.setitem(main.rerankers, BGE, Boom(ValueError("tokenizer exploded")))
    r = _post(serving, model=BGE)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "ValueError" in detail and "tokenizer exploded" in detail
    assert BGE in detail


def test_the_other_reranker_still_answers_when_one_fails(serving, monkeypatch):
    # A set means one bad reranker is one bad column, not a dead stage.
    monkeypatch.setitem(main.rerankers, BGE, Boom(RuntimeError("CUDA out of memory")))
    assert _post(serving, model=BGE).status_code == 507
    ok = _post(serving, model=QWEN)
    assert ok.status_code == 200 and ok.json()["model"] == f"{QWEN}@1.0.1"
