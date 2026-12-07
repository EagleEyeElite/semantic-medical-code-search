"""Offline tests for the embed request logic (``src/rerank/embedding.py``).

``main.py`` itself loads three models at import time and needs the GitLab
registry, so it is deliberately not imported here — the logic under test takes
the embedder as an argument, and these stubs stand in for them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rerank.embedding import embed_batch  # noqa: E402


class StubEmbedder:
    """Mimics core-lib's EmbedderWrapper: list[str] in, gzip-b64-ish str out."""

    fingerprint = "stub-fingerprint-1"

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [f"vec({t})" for t in texts]


def test_a_batch_is_the_terms_as_given_in_one_embed_call():
    embedder = StubEmbedder()
    terms = ["Herzinfarkt", "Diabetes mellitus Typ 2", "heart attack"]
    out = embed_batch(embedder, terms)
    assert out["terms"] == terms
    assert out["embeddings"] == [f"vec({t})" for t in terms]  # columnar: i -> i
    assert embedder.calls == [terms], "the whole batch must be ONE embedder call"


def test_no_fingerprint_rides_along_on_a_response():
    """Provenance belongs where it is checked, not on every vector.

    `embedding_fingerprint` was removed deliberately: it named the model and
    core-lib version that produced the vectors and nothing ever read it —
    search-service parsed it into a getter it never called. What replaced it is
    GET /version for what this service can embed with and the index metadata for
    what a stored vector was built with, which are the two places anything
    actually compares.

    Asserted rather than left implicit, because its tests spent
    months red for demanding it back, and the next person to "fix" them by
    re-adding the field would be undoing a decision rather than repairing a
    regression.
    """
    batch = embed_batch(StubEmbedder(), ["Herzinfarkt"])
    assert "embedding_fingerprint" not in batch


def test_a_batch_is_rendered_with_core_libs_query_template():
    embedder = StubEmbedder()
    out = embed_batch(
        embedder, ["Schlafapnoe"], template="arctic_query")
    assert out["rendered"] == ["query: Schlafapnoe"]
    assert out["template"] == "arctic_query"
    assert embedder.calls == [["query: Schlafapnoe"]]


def test_a_template_that_names_the_system_renders_it_or_refuses():
    icd = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"
    out = embed_batch(
        StubEmbedder(), ["Schlafapnoe"], template="label", system=icd)
    assert out["rendered"] == ["Schlafapnoe | ICD-10-GM"]
    with pytest.raises(ValueError):
        embed_batch(StubEmbedder(), ["x"], template="label")
    with pytest.raises(KeyError):
        embed_batch(StubEmbedder(), ["x"], template="nope")


def test_no_template_is_the_terms_as_given_and_the_old_response():
    out = embed_batch(StubEmbedder(), ["x"])
    assert set(out) == {"terms", "embeddings"}
