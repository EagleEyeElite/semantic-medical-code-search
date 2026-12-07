"""LOINC source — the scoping rules that make it a German corpus, offline.

The three rules that turn "the LOINC value set" into "the German LOINC corpus the
deployed index holds" are `require_language`, `skip_inactive` and the release pin.
Each is pinned here against a stubbed `$expand`, because getting any of them wrong
is silent: the build still succeeds and still writes a dataset, just not one whose
documents are the indexed documents.

The live counterparts (real server, real release) are in `test_termzilla.py`.
"""

from __future__ import annotations

import json

import pytest

from retrieval_benchmark.sources.loinc import LOINC_ALL_CODES_VS, VERSION
from retrieval_benchmark.sources.termzilla import TermzillaClient


def _entry(code, *, display=None, de_fsn=None, short=None, inactive=False):
    """One `expansion.contains[]` entry shaped like termzilla's LOINC output.

    The designation set mirrors what the server actually returns for LOINC 2.82:
    en-US LONG_COMMON_NAME / FullySpecifiedName / ShortName for every concept, and
    de-DE LONG_COMMON_NAME / FullySpecifiedName only for the translated ones. There
    is no plain-synonym designation anywhere -- which is the trap `require_language`
    covers.
    """
    designations = [
        {"language": "en-US", "use": {"code": "LONG_COMMON_NAME"}, "value": f"EN LCN {code}"},
        {"language": "en-US", "use": {"code": "FullySpecifiedName"}, "value": f"EN:FSN:{code}"},
    ]
    if short:
        designations.insert(0, {"language": "en-US", "use": {"code": "ShortName"},
                                "value": short})
    if de_fsn:
        designations.append({"language": "de-DE", "use": {"code": "FullySpecifiedName"},
                             "value": de_fsn})
    if display:
        designations.append({"language": "de-DE", "use": {"code": "LONG_COMMON_NAME"},
                             "value": display})
    entry = {"code": code, "designation": designations, "inactive": inactive}
    if display:
        entry["display"] = display
    return entry


PAGE = [
    # German-labelled and active -> a corpus document plus one FSN query.
    _entry("1-8", display="Aciclovir [Empfindlichkeit]",
           de_fsn="Aciclovir:Empfindlichkeit (Mikroorganismen):Zeitpunkt:Isolat:Ordinal:"),
    # English-only. `display` is absent exactly for these, and the only designation
    # a fallback could reach is the English ShortName -- an abbreviation, not a label.
    _entry("10000-8", short="R wave dur L-AVR"),
    # German-labelled but deprecated.
    _entry("9999-9", display="Veralteter Test", de_fsn="Veraltet:Zeitpunkt:Ordinal:",
           inactive=True),
]


class _Response:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class _Session:
    """Stub `requests.Session` answering one page then an empty one."""

    def __init__(self, page):
        self.page = page
        self.calls = []

    def get(self, url, params=None, **kw):
        self.calls.append(("GET", url, params))
        contains = self.page if params.get("offset", 0) == 0 else []
        return _Response({
            "resourceType": "ValueSet",
            "expansion": {"total": len(self.page), "contains": contains},
        })

    def post(self, url, json=None, **kw):  # noqa: A002 - mirrors requests' signature
        raise AssertionError("LOINC expands by url via GET, not POST")


def _client(page=PAGE):
    session = _Session(page)
    return TermzillaClient(session=session), session


def test_english_only_concepts_are_dropped_and_never_fall_back_to_a_shortname():
    """The defect this rule prevents: an English abbreviation as a German document.

    `expand_loinc` defaults `require_language` on. Without it `_to_concept` falls
    back to a designation, and since LOINC has no SNOMED-style plain synonym
    (900000000000013009) the fallback reaches `designation[0]` -- the English
    ShortName. On release 2.82 that would put 90,613 strings like
    "R wave dur L-AVR" into a German corpus of 18,010 documents.
    """
    client, _ = _client()
    concepts = client.expand_loinc()

    assert "10000-8" not in concepts
    assert all("R wave dur" not in c.preferred for c in concepts.values())

    # ...and the fallback really would have fired without the rule.
    client, _ = _client()
    mixed = client.expand_loinc(require_language=False, skip_inactive=False)
    assert mixed["10000-8"].preferred == "R wave dur L-AVR"


def test_inactive_concepts_are_dropped_by_default():
    """702 of 2.82's 18,712 German-labelled codes are deprecated; the index drops them.

    A benchmark that grades a deprecated code as the right answer rewards a coding
    assistant for proposing one.
    """
    client, _ = _client()
    assert "9999-9" not in client.expand_loinc()

    client, _ = _client()
    assert "9999-9" in client.expand_loinc(skip_inactive=False)


def test_the_release_is_pinned_on_the_wire():
    """The server carries LOINC 2.76-2.82 and picks one when not told which.

    Unpinned, the corpus silently moves between runs while `qrels/` stays put. The
    pin has to reach the request, so assert on the wire, not on the default.
    """
    client, session = _client()
    client.expand_loinc(version=VERSION)

    _, url, params = session.calls[0]
    assert url.endswith("/ValueSet/$expand")
    assert params["url"] == LOINC_ALL_CODES_VS
    assert params["valueSetVersion"] == VERSION
    assert params["displayLanguage"] == "de-DE"
    assert params["includeDesignations"] == "true"

    # ...and an explicit empty version means "server's choice", not "version=''".
    client, session = _client()
    client.expand_loinc(version="")
    assert "valueSetVersion" not in session.calls[0][2]


def test_the_german_fsn_is_the_query_material():
    """One document per German LONG_COMMON_NAME, one query per German FSN.

    LOINC's German linguistic variant carries exactly two designation kinds, and the
    FSN always differs from the long common name (verified across all 18,010 active
    German-labelled concepts of 2.82), so the `synonym` split is 1 query per
    document and nothing is dropped as a trivial exact-title restatement. English
    designations must not leak in as German query material.
    """
    client, _ = _client()
    concept = client.expand_loinc()["1-8"]

    assert concept.kind == "loinc"
    assert concept.preferred == "Aciclovir [Empfindlichkeit]"
    assert concept.synonyms == [
        "Aciclovir:Empfindlichkeit (Mikroorganismen):Zeitpunkt:Isolat:Ordinal:"
    ]
    assert not any("EN" in s for s in concept.synonyms)


def test_build_writes_a_single_split_dataset(tmp_path, monkeypatch):
    """`loinc.build(out)` is the whole build: expand -> BEIR folder, `inclusion` only.

    LOINC has no German alphabetic index, so there is no `index` split and
    `test.tsv` aliases `inclusion`.
    """
    from retrieval_benchmark.sources import loinc

    client, _ = _client()
    monkeypatch.setattr(loinc, "TermzillaClient", lambda *a, **kw: client)

    stats = loinc.build(tmp_path)

    assert stats.corpus == 1                      # only the German-labelled active one
    assert stats.queries["synonym"] == 1
    assert stats.primary_split == "synonym"
    assert not stats.queries.get("lookup")
    assert (tmp_path / "qrels" / "test.tsv").exists()
    assert not (tmp_path / "qrels" / "lookup.tsv").exists()
    assert stats.ancestor_mapped["synonym"] == 0, "LOINC codes have no ancestors to trim to"

    corpus = [json.loads(line) for line in
              (tmp_path / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["_id"] for c in corpus] == ["1-8"]


def test_the_corpus_is_the_indexed_corpus():
    """Guards the property the whole exercise rests on.

    `lucene-index-builder`'s `loinc_source.py` indexes active concepts carrying a
    German LONG_COMMON_NAME, one document per designation, FSN only under
    `include_fsn`. This source has to select the same set from the same server, or
    the benchmark grades the deployed system on documents it was never given.
    """
    client, _ = _client()
    concepts = client.expand_loinc()

    assert set(concepts) == {"1-8"}, "same selection rule as the index builder"
    # The query material is held OUT of the index by default -- that is what makes
    # the split a fair test rather than a lookup of something already indexed.
    assert concepts["1-8"].synonyms, "the FSN is available as query material"


@pytest.mark.parametrize("keep_untranslated", [True, False])
def test_count_bounds_kept_concepts_not_pages(keep_untranslated):
    """`count` limits what is kept, so skipped concepts do not silently shrink it."""
    client, _ = _client()
    concepts = client.expand_loinc(count=1, require_language=not keep_untranslated)
    assert len(concepts) == 1
