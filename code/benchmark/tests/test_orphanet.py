"""Smoke test for the Orphanet (ORPHAcodes) source over the in-process tfc bridge.

Needs the vendored fat jar (vendor/tfc/) and a JVM (marker tfc). Unlike the
ClaML fixtures, the synthetic Orphanet pack in fixtures/ is faithful enough for
tfc's JAXB model, so no licensed file is required — the nomenclature is CC BY 4.0
anyway (see docs/downloads.md).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from retrieval_benchmark.sources import orphanet
from retrieval_benchmark.tfc_bridge import DEFAULT_JAR

FIX = Path(__file__).parent.parent / "fixtures" / "sample_orpha_nomenclature.xml"

pytestmark = pytest.mark.tfc


@pytest.fixture(autouse=True)
def _jar():
    assert DEFAULT_JAR.exists(), f"marker tfc: {DEFAULT_JAR} missing"


def test_maps_disorders_onto_the_shared_concept_model():
    concepts = orphanet.load(FIX)

    alexander = concepts["58"]
    assert alexander.preferred == "Alexander-Krankheit"
    assert alexander.synonyms == ["Alexander-Syndrom", "AxD"]
    assert alexander.kind == "Krankheit"
    assert alexander.parent is None  # Orphanet's hierarchy is not in the nomenclature

    # A disorder with no SynonymList must still load, with no `inclusion` queries.
    assert concepts["68366"].preferred == "Seltene genetische Augenkrankheit"
    assert concepts["68366"].synonyms == []
    assert concepts["68366"].kind == "Kategorie"


def test_retired_concepts_are_dropped_by_default():
    """`Totalstatus` marks retired concepts; the live server reports none of them.

    Both live spellings must survive ("Active" and "Aktiv" — the real pack uses both,
    so filtering on the active spelling would silently drop 358 valid concepts).
    """
    concepts = orphanet.load(FIX)
    assert set(concepts) == {"58", "100", "68366"}
    assert concepts["100"].preferred == "Ataxia-Teleangiectasia"   # Totalstatus "Aktiv"

    kept = orphanet.load(FIX, keep_inactive=True)
    assert set(kept) == {"58", "100", "173", "68366", "3168"}
    assert kept["173"].preferred == "Cholera"                      # "Inaktiv: Nicht selten..."
    assert kept["3168"].preferred == "Sillence-Syndrom"            # "Inaktiv: veraltet"


def test_builds_a_two_split_beir_dataset(tmp_path):
    """End-to-end: nomenclature + Alpha-ID-SE ORPHA column -> both query splits."""
    from retrieval_benchmark.beir import build_dataset
    from retrieval_benchmark.sources.alphaid import parse_alphaid

    pairs = parse_alphaid(FIX.parent / "sample_alphaidse_edvtxt.txt", target="orpha")
    stats = build_dataset(
        orphanet.load(FIX), tmp_path,
        corpus_kinds=None, index_pairs=pairs, ancestor_fallback=False,
    )

    assert stats.corpus == 3
    assert stats.primary_split == "lookup"
    # "Alexander-Krankheit" restates the preferred label -> dropped as trivial;
    # the Cholera rows target a retired code that is no longer in the corpus.
    assert stats.exact_title_dropped["lookup"] == 1
    assert stats.dropped_no_target["lookup"] == 2
    assert stats.queries["lookup"] == 3
    assert stats.queries["synonym"] == 3
    assert (tmp_path / "qrels" / "test.tsv").exists()
