"""Smoke test for the in-process tfc ClaML bridge.

Needs the vendored fat jar (vendor/tfc/) and real BfArM ClaML --
the synthetic fixtures are too loose for tfc's strict JAXB model. The full
classifications are licensed and only needed to build a dataset; these tests
load ClaML excerpts from vendor/claml-excerpts/ (ICD-10-GM 2026, 24 classes;
ICD-10-WHO 2019, 20 classes), which carry the three
things that matter here. Marker tfc: they fail, never skip, without them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from retrieval_benchmark.tfc_bridge import DEFAULT_JAR, load_claml

_EXCERPTS = Path(__file__).resolve().parents[1] / "vendor" / "claml-excerpts"
_GM = _EXCERPTS / "icd10gm2026" / "Klassifikationsdateien" / "icd10gm2026syst_claml_20250912.xml"
_WHO = _EXCERPTS / "icd10who2019" / "Klassifikationsdateien" / "icd10who2019syst_claml_20180824.xml"

pytestmark = pytest.mark.tfc


@pytest.fixture(autouse=True)
def _inputs():
    assert DEFAULT_JAR.exists(), f"marker tfc: {DEFAULT_JAR} missing"
    for path in (_GM, _WHO):
        assert path.exists(), f"{path} missing"


def _classes(path: Path) -> set[str]:
    return set(re.findall(r'<Class code="([^"]+)"', path.read_text(encoding="utf-8")))


def test_icd10gm_postcoordination_and_inclusions():
    concepts = load_claml(_GM, "icd10gm")
    assert {c.kind for c in concepts.values()} >= {"chapter", "block", "category"}

    # Post-coordinated codes are real corpus concepts, not collapsed into their
    # ancestors (what the predecessor benchmark did silently, and the whole reason for
    # using tfc): codes the ClaML never lists as a <Class>, made from a class
    # and its modifiers.
    expanded = set(concepts) - _classes(_GM)
    for code in ("E10.01", "E10.11", "M01.00", "C88.00", "T31.00"):
        assert code in expanded, f"{code} missing -- post-coordination not expanded"
        assert concepts[code].kind == "category"
        assert concepts[code].preferred

    # ClaML Inklusiva are extracted as `synonym`-split query material.
    assert "Klassische Cholera" in concepts["A00.0"].synonyms
    assert sum(len(c.synonyms) for c in concepts.values()) >= 12
    # A synonym is never a trivial copy of its own concept's title.
    assert all(s != c.preferred for c in concepts.values() for s in c.synonyms)


def test_icd10who_preferred_from_designation():
    concepts = load_claml(_WHO, "icd10who")
    # WHO leaves `display` empty; the preferred must come from the designation, so
    # every category still has a non-empty title (regression: this used to be empty
    # -> an all-zero corpus).
    categories = [c for c in concepts.values() if c.kind == "category"]
    assert len(categories) >= 10
    assert all(c.preferred for c in categories)
    assert concepts["A00"].preferred == "Cholera"
