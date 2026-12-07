"""LOINC source — the German linguistic variant, pulled from termzilla into the CSV
interchange.

Structurally identical to :mod:`snomed_source`: this module writes ``loinc.csv`` into
the same directory as the Java-generated package CSVs, with the same columns, and
embedding + indexing treat it like any other terminology. termzilla is a BUILD-TIME data
source (one paginated ``ValueSet/$expand`` of the implicit all-codes value set
``http://loinc.org/vs``); it is deliberately NOT in any user request path.

Why not the FHIR-package path: ``bfarm.terminologien.loinc`` ships the de-DE *linguistic
variant* as a CodeSystem **supplement** against ``http://loinc.org``, and the base
CodeSystem is not in the package (LOINC is ``content: not-present`` everywhere).
``FhirTermsResourceLoader`` drops both — it skips ``http://loinc.org`` by URL and skips
``not-present`` content — so there is nothing for ``CommonSupplementProcessor`` to merge
into. termzilla has already done that join (base LOINC release + de-DE linguistic
variant), which is why we read the assembled result instead of re-implementing the join.

Scope: concepts that carry a **German** term. ``$expand`` with ``displayLanguage=de-DE``
omits ``display`` exactly when none exists — 18,712 of 109,325 on LOINC 2.82. Same rule
as SNOMED: a German search system gains nothing from English-only labels.

Rows: one per German designation. The German ``LONG_COMMON_NAME`` is the ``display``
row. The German ``FullySpecifiedName`` is LOINC's six-axis colon string
(``Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:``) — real German
component and method terms, but not a natural-language label, so it is opt-in via
``include_fsn`` rather than indexed by default. Indexing it doubles LOINC's row count;
whether it helps is a retrieval-benchmark question, not a guess.

Scope, English (``loinc-en.csv``, since 2026-10-25): **every** active concept of
the same release under its en-US ``LONG_COMMON_NAME`` -- 109,325 codes, all with an
English display -- for the reason SNOMED CT's English is all of it (snomed_source):
an English search over the whole release is what says whether the concepts German
lacks make results worse. Display rows only, no FSN, as in German; a CSV of its own,
indexed after the German ones into the ``@en`` lexical fields.

Inactive concepts are dropped by default (702 of the 18,712 German-labelled ones on
2.82). Unlike ORPHA-via-termzilla, the LOINC ``inactive`` flag *is* populated here, and
a coding assistant proposing a deprecated LOINC code is a defect, not a recall win.

Licence note: LOINC is published by Regenstrief Institute under the LOINC License (free
of charge, redistribution permitted with the required notice); the de-DE linguistic
variant is distributed by BfArM. The produced index artifact therefore contains LOINC
content and must carry the LOINC attribution notice."""

from __future__ import annotations

import csv
from pathlib import Path

import requests

from . import templates

LOINC_SYSTEM = "http://loinc.org"
LOINC_ALL_CODES_VS = "http://loinc.org/vs"
_FSN = "FullySpecifiedName"

CSV_COLUMNS = [
    "packageName", "packageVersion", "resourceType", "resourceUrl", "resourceVersion",
    "conceptCode", "conceptDisplay", "conceptDisplayLanguage", "conceptDisplayType",
    "embeddingInput",
]

# The code system this source speaks for, as the template names it. The sentence
# itself lives in templates.py -- see the TODO there about collapsing the Java and
# Python renderers into one, downstream of the CSV.
_SYSTEM_NAME = "LOINC"
_SYSTEM_TITLE = "Laboruntersuchungen und klinische Beobachtungen"
_SYSTEM_TITLE_EN = "laboratory tests and clinical observations"
#: displayLanguage for the English pull: the display is then the en-US LONG_COMMON_NAME.
ENGLISH_DISPLAY_LANGUAGE = "en-US"


def fetch_concepts(
    base_url: str,
    *,
    version: str = "2.82",
    language: str = "de-DE",
    page_size: int = 1000,
    timeout: float = 600.0,
    require_display: bool = True,
) -> tuple[list[dict], str]:
    """Pull the ``language``-labelled slice of one LOINC release via paginated ``$expand``.

    Returns ``(entries, loinc_version)`` where each entry is the raw
    ``expansion.contains[]`` element of a concept that HAS a display in
    ``language`` -- or of every concept, with ``require_display=False``.
    Raises on any server error — a build must fail loudly rather than publish an
    index that silently lost a terminology.
    """
    session = requests.Session()
    entries: list[dict] = []
    resolved_version = ""
    offset, total = 0, None
    while True:
        body = {
            "resourceType": "Parameters",
            "parameter": [
                {"name": "url", "valueUri": LOINC_ALL_CODES_VS},
                {"name": "valueSetVersion", "valueString": version},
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
            print(f"[loinc] release {version} total: {total} concepts")
        for entry in contains:
            if not resolved_version and entry.get("version"):
                resolved_version = entry["version"]
            if entry.get("display") or not require_display:  # a term in `language`
                entries.append(entry)
        if not contains:
            break
        offset += len(contains)
        if offset % 50000 == 0:
            print(f"[loinc] {offset}/{total} pulled, {len(entries)} labelled {language}")
        if offset >= total:
            break
    return entries, resolved_version or version


def entries_to_rows(
    entries: list[dict],
    version: str,
    *,
    include_fsn: bool = False,
    skip_inactive: bool = True,
    language: str = "de",
) -> list[dict]:
    """Raw expansion entries -> CSV rows (pure; this is what the tests pin).

    One ``display`` row per concept (the LONG_COMMON_NAME in ``language``). With
    ``include_fsn`` also one ``synonym`` row per FullySpecifiedName in ``language``
    that differs from the display (case-insensitive).
    """
    english = language == "en"
    render = templates.concept_sentence_en if english else templates.concept_sentence_de
    rows: list[dict] = []
    for entry in entries:
        if skip_inactive and entry.get("inactive"):
            continue
        code = str(entry.get("code", ""))
        display = (entry.get("display") or "").strip()
        if not code or not display:
            continue
        texts = [("display", display)]
        seen = {display.lower()}
        if include_fsn:
            for designation in entry.get("designation", []):
                if designation.get("use", {}).get("code") != _FSN:
                    continue
                if not (designation.get("language") or "").lower().startswith(language):
                    continue
                value = (designation.get("value") or "").strip()
                if value and value.lower() not in seen:
                    seen.add(value.lower())
                    texts.append(("synonym", value))
        for kind, text in texts:
            rows.append({
                "packageName": "loinc-en" if english else "loinc-de",
                "packageVersion": version,
                "resourceType": "CodeSystem",
                "resourceUrl": LOINC_SYSTEM,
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


def write_csv(rows: list[dict], out_file: Path, columns: list[str] | None = None) -> Path:
    """Write rows in the Java exporter's dialect: pipe-separated, all fields quoted."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns or CSV_COLUMNS, delimiter="|",
                                quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    return out_file


def generate_loinc_csv(
    base_url: str,
    out_dir: Path,
    *,
    version: str = "2.82",
    include_fsn: bool = False,
) -> tuple[Path, str, int]:
    """Fetch + write; returns (csv_path, loinc_version, row_count)."""
    entries, resolved = fetch_concepts(base_url, version=version)
    rows = entries_to_rows(entries, resolved, include_fsn=include_fsn)
    out = write_csv(rows, out_dir / "loinc.csv")
    print(f"[loinc] wrote {len(rows)} rows ({len(entries)} German-labelled concepts, "
          f"release {resolved}) -> {out}")
    return out, resolved, len(rows)


def generate_loinc_en_csv(
    base_url: str,
    out_dir: Path,
    *,
    version: str = "2.82",
) -> tuple[Path, str, int]:
    """The English rows of the same release, every active concept; returns as
    generate_loinc_csv does. Written to ``loinc-en.csv``."""
    entries, resolved = fetch_concepts(
        base_url, version=version, language=ENGLISH_DISPLAY_LANGUAGE, require_display=False)
    rows = entries_to_rows(entries, resolved, language="en")
    out = write_csv(rows, out_dir / "loinc-en.csv")
    print(f"[loinc] wrote {len(rows)} English rows ({len(entries)} concepts, "
          f"release {resolved}) -> {out}")
    return out, resolved, len(rows)
