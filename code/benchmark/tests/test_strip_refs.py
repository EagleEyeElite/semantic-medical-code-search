"""Offline tests for cross-reference stripping in ClaML inclusion rubrics.

tfc renders ClaML <Reference> children into the rubric string it puts on the
`inclusion` property, parenthesized: "... Myokarditis (I41.2*)". Without stripping,
a query would carry a code — sometimes the code of its own answer. Every case below
is a verbatim string from the real ICD-10-GM 2026 conversion. Pure string logic: no
JVM, no jar, no licensed data.
"""

from __future__ import annotations

import pytest

from retrieval_benchmark.tfc_bridge import strip_reference_codes


@pytest.mark.parametrize("text,expected", [
    # the plain trailing dagger/star reference
    ("Akute Chagas-Krankheit mit: Myokarditis (I41.2*)",
     "Akute Chagas-Krankheit mit: Myokarditis"),
    ("Akute Chagas-Krankheit mit: kardiovaskulärer Beteiligung, anderenorts nicht "
     "klassifiziert (I98.1*)",
     "Akute Chagas-Krankheit mit: kardiovaskulärer Beteiligung, anderenorts nicht "
     "klassifiziert"),
    # a code RANGE inside the parenthesis
    ("Atemwegskrankheiten bei: Dermatomyositis (M33.0-M33.1†)",
     "Atemwegskrankheiten bei: Dermatomyositis"),
    # unspecified-subcode form "L51.-"
    ("Arthritis bei: Erythema: exsudativum multiforme (L51.-†)",
     "Arthritis bei: Erythema: exsudativum multiforme"),
    # three-character code, no decimal part
    ("Arthritis bei: Erythema: nodosum (L52†)", "Arthritis bei: Erythema: nodosum"),
    # reference in the MIDDLE, with an orphaned dagger left behind
    ("Arthritis (M01.3-*) † durch Salmonellen", "Arthritis durch Salmonellen"),
    ("Tubulointerstitielle Nierenkrankheit (N16.0*) † durch Salmonellen",
     "Tubulointerstitielle Nierenkrankheit durch Salmonellen"),
    # trailing dagger after the closing paren, at end of string
    ("Chagas-Krankheit (chronisch) (mit): Myokarditis (I41.2*) †",
     "Chagas-Krankheit (chronisch) (mit): Myokarditis"),
    # two references in one rubric
    ("Abszess der Lunge (und der Leber) durch Amöben (J99.8*)",
     "Abszess der Lunge (und der Leber) durch Amöben"),
])
def test_strips_parenthesized_references(text, expected):
    assert strip_reference_codes(text) == expected


@pytest.mark.parametrize("text", [
    # ordinary parentheticals — the classification's own qualifier notation
    "Chagas-Krankheit (chronisch) (mit): o.n.A.",
    "Kardiomyopathie (primär) (sekundär) o.n.A.",
    "Hypertonie (arteriell) (essentiell) (primär) (systemisch)",
    "Abszess der Lunge (und der Leber) durch Amöben",
    # a parenthetical that STARTS like a code but is a word
    "Mangel an Vitamin (B12-Mangel)",
    # bare codes in running prose: grammatically load-bearing, must NOT be touched
    "Zustände, klassifizierbar unter C50.-",
    "Unter A15.0 aufgeführte Zustände, nur durch Kultur gesichert",
    "Rheumatische Chorea mit Herzbeteiligung jeder Art, klassifizierbar unter I01.-",
    "Beispiele für den Gebrauch dieser Kategorie sind: Asthma F54 und J45.-",
    # no codes at all
    "Instabile Angina pectoris",
    "Spondylitis ankylosans HLA-B27",
])
def test_leaves_non_references_alone(text):
    assert strip_reference_codes(text) == text


def test_reference_only_rubric_is_returned_unchanged():
    """Stripping must never produce an empty string."""
    assert strip_reference_codes("(I41.2*)") == "(I41.2*)"
