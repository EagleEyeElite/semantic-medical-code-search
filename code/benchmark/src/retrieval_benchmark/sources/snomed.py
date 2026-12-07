"""SNOMED CT source — the German edition via the live termzilla ``$expand``.

Two entry points, both one call:

    from retrieval_benchmark.sources import snomed

    stats = snomed.build("datasets/snomed-de")   # pull + write the BEIR dataset
    concepts = snomed.load()                     # just the {code: Concept} map

`build()` is the whole benchmark build: it expands the terminology, drops the
untranslated concepts, and writes `corpus.jsonl` / `queries.jsonl` /
`qrels/*.tsv` / `stats.json`. Re-run it whenever the server gets a new SNOMED
release; nothing is cached and nothing is licensed into the repo.

**Scope.** The default is the whole tree — `is-a` on the SNOMED root
`138875005`, i.e. all 379,991 concepts of the German edition — keeping the
118,790 that actually carry a German term. Pass `root=` a hierarchy code for a
narrower corpus (`64572001` disease, `404684003` clinical finding, ...), though
the whole tree is usually what you want: the extra concepts cost only build
time and act as distractors.

**One split.** SNOMED has no German alphabetic index and the server exposes no
ICD↔SNOMED map (`$translate` is disabled, refset filters are unsupported), so
the only query material is the edition's own German synonyms → `inclusion`.
`test.tsv` aliases it, since it is the only split there is.

**English** (``language="en-US"``, ``datasets/snomed-en``, 2026-10-25): every
one of the 379,991 concepts has an en-US display, so the corpus is the whole
edition, and the queries are its English *synonyms* -- no fully specified
names: the English designations other than the title (the index holds the
titles only since 2026-11-04).

**Across languages** (`build_cross_lingual`): the queries are one language's
terms (display and synonyms) for a concept, the corpus the other language's
displays -- ``snomed-de2en`` asks German against the English designations,
``snomed-en2de`` English against the German ones. SNOMED shares one concept id
across its language editions, so the qrels need no mapping: that shared id
IS the cross-reference. A query identical to its target's display ("Asthma"
in both) is dropped as trivial, the same rule as within one language.

**No ancestor context.** `$expand` returns a flat list with no parent links, so
`Concept.parent` is None and the `--context` lever does not apply. SNOMED
labels are self-contained, so it is not needed either.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..concept import Concept, cross_lingual
from .termzilla import DEFAULT_BASE_URL, SNOMED_ROOT, TermzillaClient

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checkers
    from ..beir.builder import BuildStats


def load(
    root: str = SNOMED_ROOT,
    *,
    language: str = "de-DE",
    base_url: str = DEFAULT_BASE_URL,
    keep_untranslated: bool = False,
    count: int = 0,
) -> dict[str, Concept]:
    """Expand a SNOMED hierarchy into `{code: Concept}` (whole tree by default).

    `keep_untranslated` keeps concepts that have no term in `language`. Off by
    default, and it matters: 261,201 of the German edition's 379,991 concepts
    have no German term, and keeping them puts English labels in a German
    corpus. Turn it on only to build a deliberately mixed-language corpus.
    """
    client = TermzillaClient(base_url)
    return client.expand_snomed_isa(
        root,
        language=language,
        count=count,
        require_language=not keep_untranslated,
        # What the index holds of English; German keeps the rule its published
        # datasets were built with.
        synonyms_only=_is_english(language),
    )


def _is_english(language: str) -> bool:
    return language.lower().split("-")[0] == "en"


def build(
    out: Path | str,
    *,
    root: str = SNOMED_ROOT,
    language: str = "de-DE",
    base_url: str = DEFAULT_BASE_URL,
    keep_untranslated: bool = False,
    keep_trivial: bool = False,
    count: int = 0,
) -> BuildStats:
    """Build the SNOMED BEIR dataset in one call. Returns the `BuildStats`.

    Roughly 3-6 minutes end to end for the whole tree, almost all of it the
    ~380 `$expand` pages; the write itself is seconds. Imported lazily so this
    module stays cheap for callers that only want `load()`.
    """
    from ..beir import build_dataset

    concepts = load(
        root, language=language, base_url=base_url,
        keep_untranslated=keep_untranslated, count=count,
    )
    return build_dataset(
        concepts, out,
        corpus_kinds=None,        # keep every semantic tag; `kind` slices it later
        ancestor_fallback=False,  # SNOMED ids are opaque -- there is no ancestor to trim to
        keep_trivial=keep_trivial,
    )


def build_cross_lingual(
    out: Path | str,
    *,
    queries: str,
    corpus: str,
    root: str = SNOMED_ROOT,
    base_url: str = DEFAULT_BASE_URL,
    keep_trivial: bool = False,
    count: int = 0,
) -> BuildStats:
    """A dataset asking ``queries``-language terms against the ``corpus`` language.

    ``build_cross_lingual("datasets/snomed-de2en", queries="de-DE", corpus="en-US")``
    is German queries against English designations. Two expansions of the same
    edition, one per language: twice the minutes of `build`.
    """
    from ..beir import build_dataset

    concepts = cross_lingual(
        load(root, language=queries, base_url=base_url, count=count),
        load(root, language=corpus, base_url=base_url, count=count),
    )
    return build_dataset(
        concepts, out,
        corpus_kinds=None,
        ancestor_fallback=False,
        keep_trivial=keep_trivial,
    )
