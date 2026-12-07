"""Live smoke test for the termzilla ``$expand`` source.

Hits the real termzilla terminology server. These tests are never skipped:
a server that cannot answer yet (no route, a 503 while its pod restarts) is
waited for, polling ``{base}/metadata`` for up to ``TERMZILLA_WAIT_SECONDS``
(default 120), and a server that still cannot answer then FAILS the tests,
naming what it last said -- a red job to run again once it is back, never a
green one that measured nothing.
"""

from __future__ import annotations

import os
import time

import pytest
import requests

from retrieval_benchmark.sources.termzilla import DEFAULT_BASE_URL, TermzillaClient

# Marker termzilla: what they test is dataset BUILDING (sources/termzilla.py,
# snomed.py, loinc.py), which no measurement does -- a sweep reads published
# datasets. So they run in their own CI job, which neither benchmark job
# waits for, and publish-datasets runs them first (.gitlab-ci.yml). Before
# 2026-11-18 they were in `test`, and a week-long outage of the public server
# stopped every measurement with it.
pytestmark = pytest.mark.termzilla

DIABETES_MELLITUS = "73211009"  # SNOMED CT: Diabetes mellitus (disorder)


def _probe(base_url: str) -> str | None:
    """None when the server serves; otherwise what it said instead."""
    try:
        response = requests.get(f"{base_url}/metadata", timeout=10)
    except requests.RequestException as exc:
        return f"{type(exc).__name__}: {exc}"
    return None if response.ok else f"HTTP {response.status_code}"


@pytest.fixture(scope="module", autouse=True)
def termzilla_serving():
    """Wait for the server to serve, or fail every test in this module."""
    if not DEFAULT_BASE_URL:
        pytest.skip("TERMZILLA_URL is not set (no public terminology server)")
    wait = float(os.environ.get("TERMZILLA_WAIT_SECONDS", "120"))
    deadline = time.monotonic() + wait
    while (said := _probe(DEFAULT_BASE_URL)) is not None:
        if time.monotonic() >= deadline:
            pytest.fail(
                f"termzilla at {DEFAULT_BASE_URL} did not serve within {wait:.0f} s "
                f"(last: {said}); run the job again once it is back",
                pytrace=False,
            )
        print(f"[termzilla] {said}; waiting for {DEFAULT_BASE_URL}", flush=True)
        time.sleep(max(1.0, min(30.0, deadline - time.monotonic())))


def test_expand_snomed_isa_small():
    client = TermzillaClient()
    concepts = client.expand_snomed_isa(DIABETES_MELLITUS, count=50)

    assert concepts, "expansion returned no concepts"
    assert len(concepts) <= 50

    for code, concept in concepts.items():
        assert code == concept.code
        assert code.isdigit(), f"not a SNOMED numeric id: {code!r}"
        assert concept.preferred, f"concept {code} has no preferred term"
        assert concept.preferred not in concept.synonyms

    # `kind` is the SNOMED semantic tag off the English FSN, which is what makes a
    # whole-tree corpus sliceable by hierarchy after the fact.
    assert {c.kind for c in concepts.values()} <= {"disorder", "finding", "situation", None}
    assert any(c.kind == "disorder" for c in concepts.values())

    # The German edition carries German designations for at least some concepts.
    assert any(c.synonyms for c in concepts.values()), "no concept has synonyms"


def test_untranslated_concepts_are_dropped_by_default():
    """Only 31% of the German edition has a German term; the rest are English-only.

    `$expand` omits `display` for exactly those, and the old fallback promoted an
    English designation into `preferred` -- English documents in a German corpus.
    """
    client = TermzillaClient()
    german = client.expand_snomed_isa(DIABETES_MELLITUS)
    mixed = client.expand_snomed_isa(DIABETES_MELLITUS, require_language=False)

    assert 0 < len(german) < len(mixed), "the diabetes subtree is partly untranslated"
    # Every kept concept is German-labelled, i.e. it came from `display`.
    assert all(c.preferred for c in german.values())
    english_only = set(mixed) - set(german)
    assert english_only, "expected concepts with no German term"
    assert all(mixed[code].preferred for code in english_only)


def test_build_writes_a_single_split_dataset(tmp_path):
    """`snomed.build(out)` is the whole build: expand -> BEIR folder."""
    from retrieval_benchmark.sources import snomed

    stats = snomed.build(tmp_path, root=DIABETES_MELLITUS)

    assert stats.corpus > 0
    # No German alphabetic index exists for SNOMED, so `synonym` is the only split
    # and `test.tsv` aliases it.
    assert stats.primary_split == "synonym"
    assert not stats.queries.get("lookup")
    assert (tmp_path / "qrels" / "test.tsv").exists()
    assert not (tmp_path / "qrels" / "lookup.tsv").exists()
    assert stats.ancestor_mapped["synonym"] == 0, "SNOMED ids have no ancestors to trim to"


def test_expand_loinc_is_the_german_slice_of_the_pinned_release():
    """Live: LOINC scoping against the real server, on the pinned release.

    The counts are the reason this test exists. `expand_loinc` has to reproduce the
    selection `lucene-index-builder` made when it built the deployed index — active
    concepts with a German LONG_COMMON_NAME — out of a value set where they are a
    sixth of the whole. A silent drift here is a benchmark grading the deployed
    system on a corpus it does not hold.
    """
    from retrieval_benchmark.sources.loinc import VERSION

    client = TermzillaClient()
    concepts = client.expand_loinc(version=VERSION, count=200)

    assert len(concepts) == 200
    for code, concept in concepts.items():
        assert code == concept.code
        assert "-" in code, f"not a LOINC code: {code!r}"
        assert concept.kind == "loinc"
        assert concept.preferred, f"concept {code} has no German label"
        assert concept.preferred not in concept.synonyms

    # Every German-labelled concept carries exactly one German FullySpecifiedName --
    # LOINC's six-axis colon string -- and it is the only intrinsic query material
    # there is. Without it the dataset would have a corpus and no queries.
    assert all(len(c.synonyms) == 1 for c in concepts.values())
    assert all(":" in c.synonyms[0] for c in concepts.values())
