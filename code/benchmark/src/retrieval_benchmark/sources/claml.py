"""ClaML terminology source — BfArM ICD-10-GM / ICD-10-WHO / OPS / ICD-O-3 / ICF.

A thin, friendly wrapper over the in-process `tfc_bridge`: it loads a ClaML XML
file through the Java tfc converter (post-coordinated codes expanded, inclusion
terms enabled) and returns the shared `Concept` model, plus the default corpus
`kind` filter for each terminology.
"""

from __future__ import annotations

from pathlib import Path

from ..concept import Concept
import xml.etree.ElementTree as ET

from ..tfc_bridge import CONVERTERS, DEFAULT_JAR, load_claml

# Which concept `kind` values are the assignable "leaf" codes that form the corpus.
# ICD/OPS/ICD-O use ClaML `category`; ICF's leaves are the *digit kinds.
_CORPUS_KINDS: dict[str, set[str]] = {
    "icd10gm": {"category"},
    "icd10who": {"category"},
    "ops": {"category"},
    "icdo3": {"category"},
    "icf": {"fourdigit", "fivedigit", "sixdigit"},
}

TERMINOLOGIES = tuple(CONVERTERS)


def load(
    terminology: str,
    claml_xml: Path | str,
    *,
    jar: Path | str = DEFAULT_JAR,
) -> dict[str, Concept]:
    """Load a ClaML file as `{code: Concept}` via the tfc bridge."""
    return load_claml(claml_xml, terminology=terminology, jar=jar)


def corpus_kinds(terminology: str) -> set[str]:
    """Default corpus `kind` filter for a terminology (assignable leaf codes)."""
    return _CORPUS_KINDS.get(terminology, {"category"})


def terminology_version(claml_xml: Path | str) -> str | None:
    """The version the ClaML file states about itself.

    ClaML carries it: `<Title name="ICD-10-GM" version="2026" date="..."/>`.
    Reading it here means a dataset records the terminology it was ACTUALLY
    built from, rather than the one someone typed at publish time — and a value
    that has to be typed twice is one that eventually differs.

    This is what the compatibility check compares against the deployed index, so
    getting it from the source file is the difference between proving a match
    and asserting one. None when the file does not say; the check reports that
    as unverifiable, which is the truth and is not the same as a match.

    Parsed with iterparse and abandoned at the first Title: these files are
    hundreds of megabytes and the element is in the first few lines.
    """
    for _, element in ET.iterparse(str(claml_xml), events=("start",)):
        if element.tag == "Title":
            return element.get("version") or None
        if element.tag == "Class":  # past the header; it is not there
            break
    return None
