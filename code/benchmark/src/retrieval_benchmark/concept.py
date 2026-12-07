"""The shared domain model.

Every terminology source (ClaML via tfc, SNOMED/LOINC via termzilla, ...) yields
the same `Concept`, so the BEIR builder never needs to know where the data came
from. A concept's `preferred` term becomes its corpus document; its `synonyms`
become `synonym`-split queries. `lookup`-split queries (alphabetic-index /
Alpha-ID phrases) are supplied separately as (code, phrase) pairs — they are
query material, not corpus concepts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+", re.UNICODE)


def norm(text: str) -> str:
    """Collapse whitespace; keep original casing/diacritics (German matters)."""
    return _WS.sub(" ", text).strip()


def tokens(text: str) -> set[str]:
    """Lowercased word-token set, used for lexical-overlap stratification."""
    return {t.lower() for t in _TOKEN.findall(text)}


def overlap(query: str, target: str) -> float:
    """Ngo et al. lexical overlap = |Q ∩ T| / |Q|, on lowercased word tokens."""
    q = tokens(query)
    if not q:
        return 0.0
    return round(len(q & tokens(target)) / len(q), 4)


def dedup(values: list[str]) -> list[str]:
    """Order-preserving de-duplication of already-normalized strings."""
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


@dataclass
class Concept:
    """One terminology concept.

    code       the terminology code (corpus document id, qrels target)
    preferred  official preferred term -> corpus document title
    synonyms   intrinsic query material (ClaML inclusions, SNOMED/LOINC
               designations) -> `inclusion` queries; held OUT of the corpus text
    kind       assignability class, used to filter the corpus
               (e.g. category/block/chapter for ClaML, disorder/loinc/snomed)
    parent     code of the immediate parent concept, when the source exposes a
               hierarchy -> lets the builder write ancestor context into a corpus
               document whose own label is a context-free fragment. None for flat
               code systems.
    """

    code: str
    preferred: str = ""
    synonyms: list[str] = field(default_factory=list)
    kind: str | None = None
    parent: str | None = None


def cross_lingual(
    queries_from: dict[str, Concept], corpus_from: dict[str, Concept]
) -> dict[str, Concept]:
    """The concepts of ``corpus_from``, each carrying ``queries_from``'s terms as queries.

    The corpus is every concept of ``corpus_from`` under its own display; a
    concept both languages hold (one code across them: SNOMED CT's concept id,
    LOINC's code, the ORPHAcode) takes the other language's display and synonyms
    as its query material. Concepts only ``corpus_from`` has stay in the corpus
    as distractors, with no queries of their own.
    """
    out: dict[str, Concept] = {}
    for code, target in corpus_from.items():
        source = queries_from.get(code)
        terms = [source.preferred, *source.synonyms] if source else []
        out[code] = Concept(
            code=code,
            preferred=target.preferred,
            synonyms=[t for t in dict.fromkeys(terms) if t],
            kind=target.kind,
        )
    return out
