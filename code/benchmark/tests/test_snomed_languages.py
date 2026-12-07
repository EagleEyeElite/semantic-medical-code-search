"""SNOMED CT in English and across languages (2026-10-25), without the network.

The English dataset is answered by the index's English designations, so it
must ask with exactly what the index holds of English: synonyms, never a fully
specified name. The cross-lingual ones join two editions on the concept id,
which is the one cross-reference SNOMED needs.
"""

from __future__ import annotations

from retrieval_benchmark.concept import Concept
from retrieval_benchmark.sources.snomed import cross_lingual
from retrieval_benchmark.sources.termzilla import _FSN_USE, _SYNONYM_USE, _to_concept

ASTHMA = {
    "code": "195967001",
    "display": "Asthma",
    "designation": [
        {"language": "en", "use": {"code": _FSN_USE}, "value": "Asthma (disorder)"},
        {"language": "en", "use": {"code": _SYNONYM_USE}, "value": "Asthma"},
        {"language": "en-GB", "use": {"code": _SYNONYM_USE}, "value": "Bronchial asthma"},
        {"language": "en", "value": "an untyped designation"},
        {"language": "de", "use": {"code": _SYNONYM_USE}, "value": "Asthma bronchiale"},
    ],
}


def test_english_asks_with_synonyms_only():
    c = _to_concept(ASTHMA, kind=None, language="en-US", synonyms_only=True)
    assert c.preferred == "Asthma"
    assert c.synonyms == ["Bronchial asthma"]
    # The semantic tag still comes from the FSN: the corpus can be sliced by it.
    assert c.kind == "disorder"


def test_without_the_rule_the_loader_is_what_it_was():
    # German datasets are published; their rule does not move.
    c = _to_concept(ASTHMA, kind=None, language="en-US")
    assert "Asthma (disorder)" in c.synonyms and "an untyped designation" in c.synonyms


def test_cross_lingual_joins_on_the_concept_id():
    german = {
        "195967001": Concept("195967001", "Asthma bronchiale", ["Asthma"]),
        "38341003": Concept("38341003", "Hypertonie", ["Bluthochdruck"]),
    }
    english = {
        "195967001": Concept("195967001", "Asthma", ["Bronchial asthma"], kind="disorder"),
        "73211009": Concept("73211009", "Diabetes mellitus", kind="disorder"),
    }
    de2en = cross_lingual(german, english)
    # The corpus is the English edition, every concept of it.
    assert set(de2en) == {"195967001", "73211009"}
    assert de2en["195967001"].preferred == "Asthma"
    # The German terms ask for it; "Asthma" equals the English display and is
    # dropped later by the builder as trivial, like any restated title.
    assert de2en["195967001"].synonyms == ["Asthma bronchiale", "Asthma"]
    # English-only concepts are distractors, with nothing asking for them.
    assert de2en["73211009"].synonyms == []
    # A German concept with no English counterpart has no target to ask for.
    assert "38341003" not in de2en


def test_english_loinc_asks_with_its_fsn_only():
    # LOINC 2.82, en-US: German has an FSN and nothing else, so English asks
    # with its FSN -- the ShortName is an abbreviation string, not a query.
    from retrieval_benchmark.sources.loinc import ENGLISH_QUERY_USES

    entry = {
        "code": "1-8", "display": "Acyclovir [Susceptibility]",
        "designation": [
            {"language": "en-US", "use": {"code": "FullySpecifiedName"},
             "value": "Acyclovir:Susc:Pt:Isolate:OrdQn:"},
            {"language": "en-US", "use": {"code": "ShortName"}, "value": "Acyclovir Susc Islt"},
            {"language": "en-US", "use": {"code": "LONG_COMMON_NAME"},
             "value": "Acyclovir [Susceptibility]"},
            {"language": "de-DE", "use": {"code": "FullySpecifiedName"}, "value": "Aciclovir:..."},
        ],
    }
    c = _to_concept(entry, kind="loinc", language="en-US", uses=ENGLISH_QUERY_USES)
    assert c.preferred == "Acyclovir [Susceptibility]"
    assert c.synonyms == ["Acyclovir:Susc:Pt:Isolate:OrdQn:"]


def test_retired_orphacodes_are_recognised_in_both_languages():
    # The German pack says "Inaktiv: ...", the English one "Inactive: ...".
    from retrieval_benchmark.tfc_bridge import _ORPHA_INACTIVE_PREFIX

    assert "Inaktiv: veraltet".lower().startswith(_ORPHA_INACTIVE_PREFIX)
    assert "Inactive: obsolete".lower().startswith(_ORPHA_INACTIVE_PREFIX)
    assert not "Active".lower().startswith(_ORPHA_INACTIVE_PREFIX)
