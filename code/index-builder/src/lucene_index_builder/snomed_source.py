"""SNOMED CT source — the German edition, pulled from termzilla into the CSV interchange.

The rest of the pipeline never learns where a CSV came from: this module writes
``snomed-ct.csv`` into the same directory as the Java-generated package CSVs, with
the same columns, and embedding + indexing treat it like any other terminology.
termzilla is a BUILD-TIME data source here (batch ``ValueSet/$expand`` over the
``is-a`` hierarchy filter — the only scoping its SNOMED support offers); it is
deliberately NOT in any user request path.

Scope, German (``snomed-ct.csv``): concepts that carry a **German** term (the server
omits ``display`` exactly when none exists — 118,790 of 379,991 on edition 20260515).

Scope, English (``snomed-ct-en.csv``, since 2026-10-25): **every** concept of the
same edition, 379,991 with 638,243 distinct English synonyms -- the German edition
is the International Edition plus the German extension, so the English terms hang
on the same concept ids. All of them rather than the German-labelled third,
deliberately: an English search over a corpus three times the German one is what
says whether unrelated concepts make results worse. It is a CSV of its own so that
the German CSV, its vectors (embedded per CSV) and its documents' position in the
index are byte-for-byte what they were; the indexer writes it after every German
one, into the ``@en`` lexical fields (core-lib ConceptField.inLanguage) and the
vector fields every language shares.

Rows: one per German designation — the display plus every German synonym
(``conceptDisplayType`` = ``display`` / ``synonym``), the model the search-service
concept-grouping was built for. Synonym rows carry the synonym in
``conceptDisplay`` so the lexical fields and the bare-variant vector both index the
synonym text; the templated ``embeddingInput`` mirrors CommonEmbeddingTextEnricher's
sentence so SNOMED vectors live in the same text distribution as the other
terminologies.

The index holds the ``display`` rows only (since 2026-11-04, main.TITLES_ONLY):
one document per concept and language, as every other terminology. The CSV and
the snapshot keep the synonym rows -- they are the SNOMED datasets' synonym
queries -- and the builder leaves them out when it installs the snapshot.

The release is **pinned** (``SNOMED_DE_VERSION``, overridable with
``--snomed-version``) and sent as ``compose.include[].version``, so a build does not
drift onto a newer edition the server happens to load. The version comes back on
every entry and is parsed from the URI (e.g.
``http://snomed.info/sct/11000274103/version/20260515`` -> ``20260515``) into
``resourceVersion`` and, via the orchestrator, into index-metadata.json — so the
edition is both requested and confirmed, not assumed.

Licence note: content is used under the German national SNOMED affiliate licence
(internal use on German territory); the produced index artifact therefore contains
licensed SNOMED content.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import requests

from . import templates

SNOMED_SYSTEM = "http://snomed.info/sct"
SNOMED_ROOT = "138875005"  # SNOMED CT Concept -> is-a expands the whole edition
SNOMED_DE_MODULE = "11000274103"  # German edition module
# Default release. Pinned rather than "whatever the server serves today":
# termzilla holds six German editions (20231115 .. 20260515) and without a
# version the expansion silently rides the newest, so an index could change
# content with no code change. Verified that the pin is honoured -- the same
# is-a expansion returns 379,991 concepts on 20260515, 373,025 on 20250515,
# 363,999 on 20231115.
SNOMED_DE_VERSION = "20260515"
_SYNONYM_USE = "900000000000013009"
#: displayLanguage for the English pull: the display is then the en-US preferred
#: term. en-GB and untagged "en" synonyms come along as designations either way.
ENGLISH_DISPLAY_LANGUAGE = "en-US"
_VERSION_RE = re.compile(r"/version/(\d+)")

CSV_COLUMNS = [
    "packageName", "packageVersion", "resourceType", "resourceUrl", "resourceVersion",
    "conceptCode", "conceptDisplay", "conceptDisplayLanguage", "conceptDisplayType",
    "embeddingInput",
]

# The code system this source speaks for, as the template names it. The sentence
# itself lives in templates.py -- see the TODO there about collapsing the Java and
# Python renderers into one, downstream of the CSV.
_SYSTEM_NAME = "SNOMED CT"
_SYSTEM_TITLE = "klinische Terminologie"
_SYSTEM_TITLE_EN = "clinical terminology"


def version_uri(
    version: str = SNOMED_DE_VERSION, module: str = SNOMED_DE_MODULE
) -> str:
    """``20260515`` -> the SNOMED version URI the FHIR API expects. Accepts a
    full URI unchanged so a caller can pin a different module outright."""
    return version if version.startswith("http") else (
        f"{SNOMED_SYSTEM}/{module}/version/{version}")


def fetch_concepts(
    base_url: str,
    *,
    root: str = SNOMED_ROOT,
    language: str = "de-DE",
    page_size: int = 1000,
    timeout: float = 600.0,
    version: str = SNOMED_DE_VERSION,
    require_display: bool = True,
) -> tuple[list[dict], str]:
    """Pull the subtree via paginated ``$expand``.

    Returns ``(entries, edition_version)`` where each entry is the raw
    ``expansion.contains[]`` element of a concept that HAS a display in
    ``language`` -- or of every concept, with ``require_display=False``.
    Raises on any server error — a build must fail loudly rather than publish
    an index that silently lost its largest terminology.
    """
    session = requests.Session()
    entries: list[dict] = []
    edition_version = ""
    offset, total = 0, None
    while True:
        body = {
            "resourceType": "Parameters",
            "parameter": [
                {"name": "valueSet", "resource": {"resourceType": "ValueSet", "compose": {
                    "include": [{"system": SNOMED_SYSTEM,
                                 "version": version_uri(version),
                                 "filter": [
                        {"property": "concept", "op": "is-a", "value": str(root)}]}]}}},
                {"name": "count", "valueInteger": page_size},
                {"name": "offset", "valueInteger": offset},
                {"name": "includeDesignations", "valueBoolean": True},
                {"name": "displayLanguage", "valueCode": language},
            ],
        }
        resp = session.post(f"{base_url.rstrip('/')}/ValueSet/$expand", json=body,
                            headers={"Content-Type": "application/fhir+json"},
                            timeout=timeout)
        resp.raise_for_status()
        resource = resp.json()
        if resource.get("resourceType") == "OperationOutcome":
            raise RuntimeError(f"termzilla $expand failed: {resource}")
        expansion = resource["expansion"]
        contains = expansion.get("contains", [])
        if total is None:
            total = expansion.get("total", 0)
            print(f"[snomed] edition total: {total} concepts")
        for entry in contains:
            if not edition_version and entry.get("version"):
                edition_version = entry["version"]
            if entry.get("display") or not require_display:  # a term in `language`
                entries.append(entry)
        if not contains:
            break
        offset += len(contains)
        if offset % 50000 == 0:
            print(f"[snomed] {offset}/{total} pulled, {len(entries)} labelled {language}")
        if offset >= total:
            break
    return entries, edition_version


def entries_to_rows(
    entries: list[dict], edition_version: str, *, language: str = "de"
) -> list[dict]:
    """Raw expansion entries -> CSV rows (pure; this is what the tests pin).

    One ``display`` row per concept plus one ``synonym`` row per distinct
    synonym designation in ``language`` that differs from the display
    (case-insensitive). Fully specified names are never rows, in either
    language: "Bacterial sepsis (disorder)" is a label nobody types.
    ``language="en"`` takes en-US, en-GB and untagged "en" alike, so
    "theater"/"theatre" are two rows of one concept.
    """
    match = _VERSION_RE.search(edition_version or "")
    version = match.group(1) if match else (edition_version or "unknown")
    english = language == "en"
    render = templates.concept_sentence_en if english else templates.concept_sentence_de

    rows: list[dict] = []
    for entry in entries:
        code = str(entry.get("code", ""))
        display = (entry.get("display") or "").strip()
        if not code or not display:
            continue
        texts = [("display", display)]
        seen = {display.lower()}
        for designation in entry.get("designation", []):
            if designation.get("use", {}).get("code") != _SYNONYM_USE:
                continue
            if not (designation.get("language") or "").lower().startswith(language):
                continue
            value = (designation.get("value") or "").strip()
            if value and value.lower() not in seen:
                seen.add(value.lower())
                texts.append(("synonym", value))
        for kind, text in texts:
            rows.append({
                "packageName": "snomed-ct-en" if english else "snomed-ct-de",
                "packageVersion": version,
                "resourceType": "CodeSystem",
                "resourceUrl": SNOMED_SYSTEM,
                "resourceVersion": version,
                "conceptCode": code,
                "conceptDisplay": text,
                "conceptDisplayLanguage": language,
                "conceptDisplayType": kind,
                "embeddingInput": render(
                    system_name=_SYSTEM_NAME,
                    system_title=_SYSTEM_TITLE_EN if english else _SYSTEM_TITLE,
                    kind=templates.kind_for(kind),
                    text=text,
                ),
            })
    return rows


def write_csv(rows: list[dict], out_file: Path) -> Path:
    """Write rows in the Java exporter's dialect: pipe-separated, all fields quoted."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, delimiter="|",
                                quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    return out_file


def generate_snomed_csv(
    base_url: str, out_dir: Path, *, version: str = SNOMED_DE_VERSION
) -> tuple[Path, str, int]:
    """Fetch + write; returns (csv_path, edition_version, row_count)."""
    entries, edition_version = fetch_concepts(base_url, version=version)
    rows = entries_to_rows(entries, edition_version)
    out = write_csv(rows, out_dir / "snomed-ct.csv")
    print(f"[snomed] wrote {len(rows)} rows ({len(entries)} concepts, "
          f"edition {edition_version}) -> {out}")
    return out, edition_version, len(rows)


def generate_snomed_en_csv(
    base_url: str, out_dir: Path, *, version: str = SNOMED_DE_VERSION
) -> tuple[Path, str, int]:
    """The English rows of the same edition, every concept; returns as
    generate_snomed_csv does. Written to ``snomed-ct-en.csv``."""
    entries, edition_version = fetch_concepts(
        base_url, version=version, language=ENGLISH_DISPLAY_LANGUAGE,
        require_display=False)
    rows = entries_to_rows(entries, edition_version, language="en")
    out = write_csv(rows, out_dir / "snomed-ct-en.csv")
    print(f"[snomed] wrote {len(rows)} English rows ({len(entries)} concepts, "
          f"edition {edition_version}) -> {out}")
    return out, edition_version, len(rows)
