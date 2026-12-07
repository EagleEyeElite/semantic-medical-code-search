"""Orphanet source, English -- the Orphanet nomenclature pack into the CSV interchange.

German ORPHAcodes reach the index through BfArM's FHIR package
(``bfarm.terminologien.orphacodes``, Java stage); that package and termzilla's
``http://www.orpha.net`` CodeSystem hold German designations only. The English
names come from Orphanet itself: the nomenclature pack of the same year,
``Orphanet_Nomenclature_Pack_EN_<year>.zip`` from orphacode.org (current year under
``data/packs/``, earlier ones under ``data/previous_versions/``), file
``ORPHAnomenclature_en_<year>.xml``. The 2025 pack holds the 11,239 ORPHAcodes of
BfArM's 2025.0.0 package, code for code.

Rows mirror the German package's exactly: one ``display`` row per concept (its
English ``Name``), and the synonyms and the definition in the templated sentence
only -- the Java enricher's ``<Language>: Das Konzept 'X', auch bekannt als '...',
wird definiert als '...'.``, in English. Synonyms are not rows, as they are not in
German, so the benchmark's synonym split stays held out of the lexical fields in
both languages.

Every concept is kept, retired ones too (``Totalstatus`` "Inactive: ..."): the
German package marks all 11,239 active and the index holds all of them, so the
two languages describe one concept set.

Licence: Orphanet nomenclature, (c) Orphanet/INSERM, CC BY 4.0 -- the attribution
travels in the snapshot's NOTICE.txt.
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from . import templates
from .loinc_source import CSV_COLUMNS, write_csv

#: The rows' columns: the common ones and the concept's synonyms.
CSV_COLUMNS_SYNONYMS = [*CSV_COLUMNS, "conceptSynonyms"]

ORPHA_SYSTEM = "http://www.orpha.net"
# As the German package names its code system (CommonEmbeddingTextEnricher reads the
# CodeSystem's name and title), so the English sentence names the same system.
_SYSTEM_NAME = "ORPHAcodes"
_SYSTEM_TITLE = "ORPHAcodes for identification / coding of rare diseases"
_TAG = re.compile(r"<[^>]+>")
_YEAR = re.compile(r"(\d{4})")

__all__ = ["CSV_COLUMNS", "ORPHA_SYSTEM", "read_nomenclature", "entries_to_rows",
           "generate_orphanet_en_csv"]


def _text(element: ET.Element | None) -> str:
    """An element's text, markup (``<i>genu valgum</i>``) and entities resolved."""
    if element is None or element.text is None:
        return ""
    return " ".join(_TAG.sub("", html.unescape(element.text)).split())


def read_nomenclature(source: Path) -> tuple[list[dict], str]:
    """Parse ``ORPHAnomenclature_<lang>_<year>.xml`` (or the pack zip holding it)
    into ``(entries, year)``; an entry is ``{code, name, synonyms, definition,
    status}``. The year is the release's, from the copyright line ("Orphanet (c)
    2025") -- the version BfArM's package carries."""
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as pack:
            names = [n for n in pack.namelist()
                     if re.search(r"ORPHAnomenclature_[a-z]{2}_\d{4}\.xml$", n)]
            if len(names) != 1:
                raise SystemExit(f"{source} holds {names or 'no'} ORPHAnomenclature XML")
            with pack.open(names[0]) as fh:
                root = ET.parse(fh).getroot()
    else:
        root = ET.parse(source).getroot()
    year = _YEAR.search(root.get("copyright", ""))
    if not year:
        raise SystemExit(f"{source}: no release year in {root.get('copyright')!r}")

    entries: list[dict] = []
    for disorder in root.iter("Disorder"):
        code = (disorder.findtext("OrphaCode") or "").strip()
        name = _text(disorder.find("Name"))
        if not code or not name:
            continue
        definition = ""
        for section in disorder.iterfind(
                "SummaryInformationList/SummaryInformation/TextSectionList/TextSection"):
            if (section.findtext("TextSectionType/Name") or "").strip() == "Definition":
                definition = _text(section.find("Contents"))
                break
        synonyms = list(dict.fromkeys(
            s for s in (_text(e) for e in disorder.iterfind("SynonymList/Synonym"))
            if s and s.lower() != name.lower()))
        entries.append({
            "code": code, "name": name, "synonyms": synonyms, "definition": definition,
            "status": _text(disorder.find("Totalstatus")),
        })
    return entries, year.group(1)


def sentence_en(name: str, synonyms: list[str], definition: str) -> str:
    """The German package's sentence (CommonEmbeddingTextEnricher, per-language
    branch) in English: preamble, ``English: The concept 'X'``, then
    ``, also known as 'a', 'b'`` and ``, is defined as '...'.`` when present."""
    text = templates.concept_sentence_en(
        system_name=_SYSTEM_NAME, system_title=_SYSTEM_TITLE, kind="English", text=name)
    if synonyms:
        text += ", also known as '" + "', '".join(synonyms) + "'"
    if definition:
        text += ", is defined as '" + definition + "'."
    return text


def entries_to_rows(entries: list[dict], version: str) -> list[dict]:
    """Parsed disorders -> CSV rows (pure; this is what the tests pin): one
    English ``display`` row per concept, under the German package's system and
    version so both languages' documents are one code system."""
    return [{
        "packageName": "orphacodes-en",
        "packageVersion": version,
        "resourceType": "CodeSystem",
        "resourceUrl": ORPHA_SYSTEM,
        "resourceVersion": version,
        "conceptCode": entry["code"],
        "conceptDisplay": entry["name"],
        "conceptDisplayLanguage": "en",
        "conceptDisplayType": "display",
        "embeddingInput": sentence_en(entry["name"], entry["synonyms"], entry["definition"]),
        # The synonyms as an ingredient (templates.synonyms_by_concept), the same
        # column the Java exporter writes for the German package.
        "conceptSynonyms": json.dumps(entry["synonyms"], ensure_ascii=False),
    } for entry in entries]


def generate_orphanet_en_csv(pack: Path, out_dir: Path) -> tuple[Path, str, int]:
    """Read + write; returns (csv_path, year, row_count). Written to
    ``orphacodes-en.csv``."""
    entries, year = read_nomenclature(pack)
    rows = entries_to_rows(entries, year)
    out = write_csv(rows, out_dir / "orphacodes-en.csv", CSV_COLUMNS_SYNONYMS)
    print(f"[orphanet] wrote {len(rows)} English rows (release {year}) -> {out}")
    return out, year, len(rows)
