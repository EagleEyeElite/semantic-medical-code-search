"""Offline smoke tests for the Alpha-ID / alphabet-index parser.

Runs entirely on the synthetic fixtures in fixtures/ (no licensed data, no
network), covering the auto-detected BfArM alphabet layouts: ops, who, and
the 8-field se/classic ICD-10-GM shape — including the Alpha-ID-SE
Orpha-Kennnummer column that feeds the ORPHA dataset's `index` split.

The fixtures reproduce the *structure* of the BfArM alphabet files — field
counts, marker suffixes, "siehe" cross-reference rows, validity flags — with
invented German phrases. No rubric text is copied from the licensed releases,
which is what lets them live in the repo at all (`data/` is git-ignored).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from retrieval_benchmark.sources.alphaid import (
    _alpha_lines,
    _detect_alphaid_format,
    parse_alphaid,
)

FIX = Path(__file__).parent.parent / "fixtures"


def test_ops_alphabet():
    pairs = parse_alphaid(FIX / "sample_ops_alpha_edvtxt.txt")
    assert _detect_alphaid_format(_alpha_lines(FIX / "sample_ops_alpha_edvtxt.txt")) == "ops"
    codes = {c for c, _ in pairs}
    # 4 coded rows (codingType 1/1/1/2); the two "0|…" siehe cross-refs are dropped.
    assert codes == {"1-100", "1-202.00", "1-202.01", "1-202.1"}
    assert ("1-100", "Klinische Untersuchung in Allgemeinanästhesie") in pairs
    assert not any("- s." in t for _, t in pairs), "cross-reference row leaked in"


def test_ops_laterality_marker_is_stripped():
    """OPS codes carry a trailing '#' when a side must be specified.

    Leaving it on makes the target miss the corpus, and the builder's ancestor
    fallback then silently grades the query against a coarser code -- 23,541 of
    48,539 rows on the real OPS 2026 alphabet.
    """
    from retrieval_benchmark.sources.alphaid import _CODE_SUFFIX
    assert _CODE_SUFFIX.sub("", "1-405.0#") == "1-405.0"
    assert _CODE_SUFFIX.sub("", "5-812.5*") == "5-812.5"
    assert _CODE_SUFFIX.sub("", "1-202.00") == "1-202.00"   # digits are never markers


def test_who_alphabet():
    pairs = parse_alphaid(FIX / "sample_icd10who_alpha_edvtxt.txt")
    assert _detect_alphaid_format(_alpha_lines(FIX / "sample_icd10who_alpha_edvtxt.txt")) == "who"
    assert ("A00.0", "Cholera durch Vibrio cholerae O:1, Biovar cholerae") in pairs
    assert ("A00.0", "Klassische Cholera") in pairs  # codingType flag 0 still kept
    assert ("A01.0", "Gastroenteritis durch Salmonella typhi") in pairs
    assert not any("- s." in t for _, t in pairs)


def test_alphaidse_orpha_column():
    """Alpha-ID-SE field 7 (index 6) is the Orpha-Kennnummer -> the ORPHA `index` split.

    Same file, same rows, different code column: `target="orpha"` must ignore the
    ICD-10-GM keys, skip rows that carry no Orpha-Kennnummer, and still honour the
    validity flag.
    """
    path = FIX / "sample_alphaidse_edvtxt.txt"
    assert _detect_alphaid_format(_alpha_lines(path)) == "se"

    orpha = parse_alphaid(path, target="orpha")
    assert ("58", "Alexander-Krankheit") in orpha
    assert ("58", "Fibrinoide Leukodystrophie") in orpha
    assert ("100", "Louis-Bar-Syndrom") in orpha
    assert ("68366", "Seltene erbliche Netzhautdystrophie") in orpha
    # Rows without an Orpha-Kennnummer are dropped, not mis-coded to the ICD key.
    assert not any(code.startswith(("I", "U")) for code, _ in orpha)
    assert not any("Crescendo" in text for _, text in orpha)
    # ... and validity 0 stays out, exactly as for the ICD target.
    assert not any("Marfan" in text for _, text in orpha)

    icd = parse_alphaid(path, target="icd")
    assert ("A00.0", "Klassische Cholera") in icd
    assert ("I20.0", "Crescendo-Angina pectoris") in icd
    assert ("U61.2", "200 bis 499 T-Helferzellen pro Mikroliter Blut bei HIV-Krankheit") in icd
    assert len(icd) > len(orpha), "every SE row has an ICD key, only some have an ORPHA one"


def test_orpha_target_rejected_for_layouts_without_the_column():
    with pytest.raises(ValueError, match="Orpha"):
        parse_alphaid(FIX / "sample_ops_alpha_edvtxt.txt", target="orpha")


def test_se_or_classic():
    path = FIX / "sample_icd10gm_alpha_edvtxt.txt"
    fmt = _detect_alphaid_format(_alpha_lines(path))
    assert fmt in ("se", "classic")
    pairs = parse_alphaid(path)
    assert pairs, "expected non-empty (code, phrase) pairs"
    assert all(code and phrase for code, phrase in pairs)
    assert ("I20.0", "Crescendo-Angina pectoris") in pairs
    # Dagger marker is stripped to the base code.
    assert ("S72.0", "Femurhalsfraktur bei Osteoporose") in pairs
    assert not any("siehe" in t for _, t in pairs), "cross-reference row leaked in"
