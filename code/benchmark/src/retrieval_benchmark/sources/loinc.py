"""LOINC source — the German linguistic variant via the live termzilla ``$expand``.

Two entry points, both one call, exactly like :mod:`snomed`:

    from retrieval_benchmark.sources import loinc

    stats = loinc.build("datasets/loinc-de")   # pull + write the BEIR dataset
    concepts = loinc.load()                    # just the {code: Concept} map

**Scope: the German slice of one release.** LOINC ships as a single value set
holding every concept, and the German linguistic variant is a set of designations
laid over it rather than a value set of its own. So the German corpus is cut by
``displayLanguage=de-DE`` plus ``require_language``: on release 2.82, 18,712 of
109,325 codes carry a German ``LONG_COMMON_NAME``, and 18,010 of those are active.
That is the same rule ``lucene-index-builder``'s ``loinc_source.py`` applies, and
the same 18,010 documents the deployed index holds under ``http://loinc.org|2.82``
— which is the point: a benchmark whose corpus is not the indexed corpus grades
the deployed system for documents it was never given.

**Pin the release.** ``VERSION`` defaults to the release the deployed index was
built from. It is a real pin, not a nicety: the server carries LOINC 2.76-2.82 and
would otherwise answer from whichever it currently prefers, silently moving the
corpus out from under a qrels file.

**One split, one query per concept.** LOINC has no German alphabetic index, so
there is no ``index`` split. The only intrinsic German query material is the
*FullySpecifiedName* — LOINC's six-axis colon string
(``Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:``) — which every
German-labelled concept has exactly one of, and which always differs from the
``LONG_COMMON_NAME`` that becomes the document. So the ``synonym`` split is
1 query per document and ``test.tsv`` aliases it.

Read what that split measures before reading its numbers: it is
*notation -> concept*, recovering a concept from its formal axis string, not a
clinician's free-text query. It is genuinely held out — the deployed index does
not index the German FSN (``loinc_source.entries_to_rows`` emits it only under
``include_fsn``) — but it is a narrower task than the ICD/OPS ``lookup`` splits,
whose phrases come from an official text->code lookup index. Compare LOINC's
numbers against SNOMED's synonym-driven ``synonym`` split, not against
``icd10gm-de/lookup``.

**No ancestor context.** ``$expand`` returns a flat list with no parent links, so
``Concept.parent`` is None and the ``--context`` lever does not apply. LOINC long
common names are self-contained anyway.

**English** (``language="en-US"``, ``datasets/loinc-en``, 2026-10-25): every active
concept of the release under its en-US ``LONG_COMMON_NAME`` -- what the index holds
of English (``loinc_source`` ``loinc-en.csv``) -- asked with its English
FullySpecifiedName only, as German asks with the only thing it has; LOINC's English
*ShortName* ("Acyclovir Susc Islt") stays out. **Across languages**
(:func:`build_cross_lingual`): one language's long common name and FSN against the
other language's long common names, joined on the LOINC code.

Licence: LOINC is published by Regenstrief Institute under the LOINC License; the
de-DE linguistic variant is distributed by BfArM. Nothing is cached or committed
here — the dataset is rebuilt from the server, same as SNOMED.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..concept import Concept, cross_lingual
from .termzilla import (
    DEFAULT_BASE_URL,
    LOINC_ALL_CODES_VS,
    LOINC_SYSTEM,
    TermzillaClient,
)

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checkers
    from ..beir.builder import BuildStats

__all__ = ["LOINC_SYSTEM", "LOINC_ALL_CODES_VS", "VERSION", "load", "build",
           "build_cross_lingual"]

#: The designation uses an English concept is asked with: its FSN, LOINC's one
#: synonym in German too (where nothing else exists).
ENGLISH_QUERY_USES = frozenset({"FullySpecifiedName"})

# The LOINC release the deployed index was built from (see the stage index metadata:
# `http://loinc.org|2.82`, 18,010 documents). Keep the two in step, or the benchmark
# grades one release against another's qrels.
VERSION = "2.82"


def load(
    *,
    version: str | None = VERSION,
    valueset_url: str = LOINC_ALL_CODES_VS,
    language: str = "de-DE",
    base_url: str = DEFAULT_BASE_URL,
    keep_untranslated: bool = False,
    keep_inactive: bool = False,
    count: int = 0,
) -> dict[str, Concept]:
    """Expand a LOINC release into ``{code: Concept}`` (German slice by default).

    ``keep_untranslated`` keeps concepts with no German ``LONG_COMMON_NAME``. Off by
    default, and it matters more here than for SNOMED: LOINC has no plain-synonym
    designation for the fallback to reach, so an untranslated concept enters under
    its English *ShortName* — "R wave dur L-AVR", not a label anything can match.

    ``keep_inactive`` keeps deprecated codes (702 of the 18,712 German-labelled ones
    on 2.82). Off by default: the deployed index drops them, and a benchmark that
    rewards returning a deprecated code measures the wrong thing.
    """
    client = TermzillaClient(base_url)
    english = language.lower().split("-")[0] == "en"
    return client.expand_loinc(
        valueset_url,
        version=version,
        language=language,
        count=count,
        require_language=not keep_untranslated,
        skip_inactive=not keep_inactive,
        uses=ENGLISH_QUERY_USES if english else None,
    )


def split_notation(concepts: dict) -> dict:
    """The synonym queries with LOINC's axis separator ":" read as a word break.

    The only German synonym LOINC has is the FullySpecifiedName, written in its
    six-axis colon notation ("Hämoglobin:MCnc:Pt:Bld:Qn"). Nobody searches like
    that, and every tokenizer here (ICU, standard) keeps "a:b" together as ONE
    token -- so the whole name became one term that matches nothing. This is a
    decision about what the LOINC queries ARE, made in the dataset rather than in
    the search system: "Hämoglobin MCnc Pt Bld Qn" is a query a person could type,
    and the deployed system is measured on it unchanged. The corpus titles (the
    LONG_COMMON_NAMEs) are left exactly as published.
    """
    from dataclasses import replace

    from ..concept import dedup, norm

    return {
        code: replace(c, synonyms=dedup([norm(s.replace(":", " ")) for s in c.synonyms]))
        for code, c in concepts.items()
    }


def build(
    out: Path | str,
    *,
    version: str | None = VERSION,
    valueset_url: str = LOINC_ALL_CODES_VS,
    language: str = "de-DE",
    base_url: str = DEFAULT_BASE_URL,
    keep_untranslated: bool = False,
    keep_inactive: bool = False,
    keep_trivial: bool = False,
    count: int = 0,
) -> BuildStats:
    """Build the LOINC BEIR dataset in one call. Returns the ``BuildStats``.

    Roughly 2-4 minutes end to end, almost all of it the 110 ``$expand`` pages —
    the whole release is paged through even though only the German sixth of it is
    kept, because the server cannot filter by designation language. Imported lazily
    so this module stays cheap for callers that only want ``load()``.
    """
    from ..beir import build_dataset

    concepts = split_notation(load(
        version=version, valueset_url=valueset_url, language=language,
        base_url=base_url, keep_untranslated=keep_untranslated,
        keep_inactive=keep_inactive, count=count,
    ))
    return build_dataset(
        concepts, out,
        corpus_kinds=None,        # every concept kept; `kind` is the constant "loinc"
        ancestor_fallback=False,  # LOINC codes are opaque -- there is no ancestor to trim to
        keep_trivial=keep_trivial,
    )


def build_cross_lingual(
    out: Path | str,
    *,
    queries: str,
    corpus: str,
    version: str | None = VERSION,
    base_url: str = DEFAULT_BASE_URL,
    keep_trivial: bool = False,
) -> BuildStats:
    """A dataset asking ``queries``-language LOINC terms against the ``corpus``
    language's long common names, ``loinc-de2en`` German against English: the
    query side's long common name and (word-broken) FSN, the corpus every active
    concept with a name in ``corpus``. Two expansions of one release."""
    from ..beir import build_dataset

    concepts = cross_lingual(
        split_notation(load(version=version, language=queries, base_url=base_url)),
        load(version=version, language=corpus, base_url=base_url),
    )
    return build_dataset(
        concepts, out,
        corpus_kinds=None,
        ancestor_fallback=False,
        keep_trivial=keep_trivial,
    )
