"""Orphanet source — ORPHAcodes (rare diseases) via the in-process tfc bridge.

A thin wrapper over `tfc_bridge.load_orphanet`, mirroring `sources.claml`: it reads
the German Orphanet nomenclature pack through the same Java converter the ZTS /
gematik pipeline uses and returns the shared `Concept` model.

Unlike the ClaML terminologies, **every** concept kind stays in the corpus. ClaML
blocks are excluded because nothing is ever coded to them, but Orphanet's grouping
nodes are: 400 of the 19,352 Alpha-ID-SE index phrases point at a `Kategorie`
concept, so excluding them would throw away real queries. `kind` is still recorded
per document (`Krankheit`, `Kategorie`, `Klinischer Subtyp`, ... — 11 values) so a
narrower corpus can be sliced after the fact.

The ORPHA `index` split comes from the same BfArM Alpha-ID-SE file as ICD-10-GM's,
read with `alphaid.parse_alphaid(..., target="orpha")` — the "SE" in Alpha-ID-SE is
*Seltene Erkrankungen*, and field 7 of every row is its Orpha-Kennnummer.

**English** (2026-10-25): the English pack of the same year
(`ORPHAnomenclature_en_2025.xml`, orphacode.org) through the same loader --
`orpha-en`, English synonyms against English names, no `lookup` split (Alpha-ID-SE
is German). **Across languages** (`cross_lingual`): one language's name and
synonyms against the other's names, joined on the ORPHAcode; `orpha-de2en` also
asks the Alpha-ID-SE phrases, German coding text against the English names.
"""

from __future__ import annotations

from pathlib import Path

from ..concept import Concept, cross_lingual
from ..tfc_bridge import DEFAULT_JAR, load_orphanet


def load(
    nomenclature_xml: Path | str,
    *,
    jar: Path | str = DEFAULT_JAR,
    keep_inactive: bool = False,
) -> dict[str, Concept]:
    """Load `ORPHAnomenclature_de.xml` as `{orpha_code: Concept}` via the tfc bridge."""
    return load_orphanet(nomenclature_xml, jar=jar, keep_inactive=keep_inactive)


def cross_lingual_concepts(
    queries_xml: Path | str,
    corpus_xml: Path | str,
    *,
    jar: Path | str = DEFAULT_JAR,
    keep_inactive: bool = False,
) -> dict[str, Concept]:
    """The ``corpus_xml`` language's concepts, asked with ``queries_xml``'s terms."""
    return cross_lingual(
        load(queries_xml, jar=jar, keep_inactive=keep_inactive),
        load(corpus_xml, jar=jar, keep_inactive=keep_inactive),
    )
