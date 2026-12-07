"""Named embedding-input templates — the Python half.

Every vector field in an index is built from one of these, and the index
records which by name (``template`` in the per-field metadata). The name is
recorded, never checked: attribution is the point, not enforcement. Given a
benchmark result, ``builder.commit`` plus this name resolves to the exact code
that produced the strings, which is what makes an old number readable a year
later.

There is deliberately no version field. A template that changes meaningfully
gets a new name; the commit carries the rest. Backwards compatibility between
two things called ``concept_sentence_de`` is not a property this pipeline tries
to have.

Two templates exist today:

``bare``
    No sentence at all — the designation as written. The index embeds
    ``conceptDisplay`` directly. Named so an index can state that the bare
    embedding was chosen rather than a template, which is otherwise
    indistinguishable from a template that happens to be the identity.

``concept_sentence_de``
    The German sentence that names the concept's own code system. Note the
    asymmetry this creates against a bare query vector: every concept in a
    code system shares the preamble, so it contributes a large constant
    component to every vector of that system. Whether that helps (terminology
    separation) or hurts (dilutes the discriminative part) is what indexing
    both variants makes measurable.

Both are rendered at the embedding step, for every terminology, by core-lib's
renderer (semsearch_embedding.render; see below). The FHIR packages'
CommonEmbeddingTextEnricher.java still writes embeddingInput, with per-language
sections, a synonym clause and a definition clause; only its preamble (the code
system's name and title) is read, so that sentence is no longer what any vector
embeds.
"""

from __future__ import annotations

# TODO: deduplicate identical vectors across terminologies at index time.
#
# The corpus embeds one document per designation, and the same German label occurs
# in several terminologies -- "Schlafapnoe" is a concept in ICD-10-GM, one in
# ICD-10-WHO and one in SNOMED CT. Under the ``bare`` template those three embed
# the identical string, so the index holds three bit-identical vectors. Measured
# on the deployed index, a query for "Schlafapnoe" returns all three at exactly
# 1.00000, and "Zentrales Schlafapnoe-Syndrom" returns its ICD-10-GM and SNOMED
# twins at 0.94639 apiece.
#
# That breaks approximate search under a system filter. HNSW collects whichever
# twins its beam reaches; the filter then removes exactly those, and the accepted
# twin -- scored higher -- was never collected. search-service works around it by
# scanning exhaustively whenever a filter is present (see SearchService.
# effectiveMode), which is correct but pays a full scan for a problem the index
# created.
#
# The fix belongs here: emit one vector per distinct (text, template) pair and let
# several concepts point at it, so the graph holds no interchangeable duplicates.
# It also shrinks the index and speeds the build, since the embedder stops
# recomputing vectors it has already produced. What it needs first is a decision
# about the document model: the index is currently one Lucene document per
# designation, and dedup means either a shared vector field or a concept-to-vector
# indirection.

#: Template used for the ``templated`` embedding-input variant.
CONCEPT_SENTENCE_DE = "concept_sentence_de"

#: The same sentence in English, for English designations (snomed-ct-en.csv).
#: Their vectors share the German ones' field (core-lib, since 2026-11-04); the field's
#: metadata names each language's template under ``languages``.
CONCEPT_SENTENCE_EN = "concept_sentence_en"

#: Template used for the ``bare`` variant: the designation, unmodified.
BARE = "bare"

#: Which named template produces each embedding-input variant. The variant is
#: the CSV column the text comes from; the template is what was done to it.
VARIANT_TEMPLATES = {
    "templated": CONCEPT_SENTENCE_DE,
    "bare": BARE,
}

#: The templated variant's template per designation language.
LANGUAGE_TEMPLATES = {"de": CONCEPT_SENTENCE_DE, "en": CONCEPT_SENTENCE_EN}


def template_for(variant: str, language: str = "de") -> str:
    """The named template behind ``variant`` for designations in ``language``."""
    if variant == "templated":
        return LANGUAGE_TEMPLATES[language]
    return VARIANT_TEMPLATES[variant]


_PREAMBLE = (
    "Das Konzept ist Teil des Codesystems '{system_name}', einem System für "
    "'{system_title}'. "
)
_SECTION = "{kind}: Das Konzept '{text}'"


def concept_sentence_de(
    *, system_name: str, system_title: str, kind: str, text: str
) -> str:
    """Render ``concept_sentence_de`` for one designation.

    ``kind`` is the word before the colon. The Java enricher derives it from the
    designation's language (``de`` -> ``Deutsch``) and falls back to ``Default``
    when a concept carries no designations; the snapshot sources pass
    ``Default`` for a concept's display and ``Synonym`` for its synonyms, since
    they emit one row per designation and have no language grouping to do.
    """
    return (
        _PREAMBLE.format(system_name=system_name, system_title=system_title)
        + _SECTION.format(kind=kind, text=text)
    )


_PREAMBLE_EN = (
    "The concept is part of the code system '{system_name}', a system for "
    "'{system_title}'. "
)
_SECTION_EN = "{kind}: The concept '{text}'"


def concept_sentence_en(
    *, system_name: str, system_title: str, kind: str, text: str
) -> str:
    """Render ``concept_sentence_en``: concept_sentence_de, word for word in
    English, with the same ``kind`` words (``Default`` / ``Synonym``) -- the
    two templates differ in language and nothing else."""
    return (
        _PREAMBLE_EN.format(system_name=system_name, system_title=system_title)
        + _SECTION_EN.format(kind=kind, text=text)
    )


#: ``kind`` values the snapshot sources use, keyed by conceptDisplayType.
DESIGNATION_KINDS = {"display": "Default", "synonym": "Synonym"}


def kind_for(designation_type: str) -> str:
    """``Default`` for a concept's display, ``Synonym`` for everything else."""
    return DESIGNATION_KINDS.get(designation_type, "Synonym")


# -- The renderer ------------------------------------------------------------
#
# The renderer is core-lib's (semsearch_embedding.render): the same code renders
# the queries in rerank-service, and the core-lib commit an index and an embed
# service must agree on pins both. What is left here is the builder's half --
# reading one CSV row's ingredients:
#
#   text           conceptDisplay, as written
#   language       conceptDisplayLanguage's primary subtag (a templated field
#                  picks its wording by it)
#   kind           Default / Synonym, from conceptDisplayType (kind_for)
#   system_name,   from the preamble of embeddingInput, which every producer --
#   system_title     the Java enricher and the Python sources -- writes in one
#                    of exactly two shapes (German, English); parsed, never
#                    guessed, and a row whose preamble does not parse is an error
#   system         the code system's short label (SYSTEM_LABELS), else its name
#   system_title_de / _en
#                  the title in that wording (SYSTEM_TITLES), else the row's own
#   tag, tag_de    the concept's type, from a tags table (SSB_DOC_TAGS): SNOMED's
#                  semantic tag; empty where a terminology has none
#   synonyms       the concept's other designations: the other rows of the same
#                  (resourceUrl, conceptCode) in the CSV (SNOMED writes one row per
#                  designation; since 2026-11-04 the index keeps SNOMED's
#                  display rows only, main.TITLES_ONLY, so a *_syn template sees
#                  no SNOMED synonyms), and the conceptSynonyms column where a producer
#                  writes one (the Java exporter: ORPHAcodes' German synonyms,
#                  which until then existed only as embeddingInput's prose)
#
# So a new document template is a line in core-lib's DOCUMENT_TEMPLATES, a
# core-lib commit and a rebuild, with no producer touched. ``bare`` keeps its own
# path, conceptDisplay as written. ``templated`` is core-lib's ``templated``: the
# sentence in the designation's own language, under its old field-template names
# (concept_sentence_de / _en) so the retriever ids stay. It used to be the
# producers' embeddingInput byte for byte, which is the same sentence for every
# terminology but ORPHAcodes: the Java enricher adds a synonym clause and a
# definition clause there, and the ORPHA synonym split queries with exactly those
# synonyms (arctic's orpha-de/synonym 0.855 was 0.386 without them). The synonyms
# are an ingredient now, used by the *_syn templates only -- the leak made
# measurable rather than hidden.

import csv
import json
import os
import re
from pathlib import Path

from semsearch_embedding.render import DOCUMENT_TEMPLATES, Ingredients, Side, Template

#: Short labels, as a user names the code system. The same labels as core-lib's
#: render.SYSTEMS, so a document and a query template that both say ``{system}``
#: say the same word.
SYSTEM_LABELS = {
    "SNOMED CT": "SNOMED CT",
    "LOINC": "LOINC",
    "ORPHAcodes": "ORPHAcodes",
    "ICD10GM": "ICD-10-GM",
    "ICD10": "ICD-10",
    "OPS": "OPS",
    "ICDO": "ICD-O-3",
    "ICF": "ICF",
}

#: The code systems' titles in each wording, keyed by the name the preamble
#: writes. German is what the producers write today; English is
#: concept_sentence_en's, or the original where the package's title is already
#: English. Missing here: the row's own title is used in either wording.
SYSTEM_TITLES = {
    "SNOMED CT": {"de": "klinische Terminologie", "en": "clinical terminology"},
    "LOINC": {"de": "Laboruntersuchungen und klinische Beobachtungen",
              "en": "laboratory tests and clinical observations"},
    "ICD10GM": {"de": "Internationale statistische Klassifikation der Krankheiten "
                      "und verwandter Gesundheitsprobleme",
                "en": "International Statistical Classification of Diseases and "
                      "Related Health Problems"},
    "OPS": {"de": "Operationen- und Prozedurenschlüssel",
            "en": "Operation and Procedure Classification"},
}

_PREAMBLES = {
    "de": re.compile(r"Das Konzept ist Teil des Codesystems '(?P<name>.*?)', "
                     r"einem System für '(?P<title>.*?)'\. "),
    "en": re.compile(r"The concept is part of the code system '(?P<name>.*?)', "
                     r"a system for '(?P<title>.*?)'\. "),
}


def parse_preamble(embedding_input: str) -> tuple[str, str]:
    """``(system_name, system_title)`` from a producer's embeddingInput.

    Both producers write one of the two preambles; anything else means a
    producer changed its sentence, and a renderer that went on with a guessed
    name would embed the guess into every vector of that system.
    """
    for pattern in _PREAMBLES.values():
        match = pattern.match(embedding_input or "")
        if match:
            return match.group("name"), match.group("title")
    raise ValueError(f"no concept_sentence preamble in embeddingInput: {embedding_input[:120]!r}")


#: SNOMED's semantic tags in German, for the German-wording tag templates. The
#: tags cover 99.9% of the edition's concepts; a tag not listed stays English.
SNOMED_TAGS_DE = {
    "disorder": "Krankheit",
    "procedure": "Prozedur",
    "body structure": "Körperstruktur",
    "finding": "Befund",
    "organism": "Organismus",
    "substance": "Substanz",
    "physical object": "physisches Objekt",
    "qualifier value": "Qualifikator",
    "observable entity": "beobachtbare Größe",
    "medicinal product": "Arzneimittel",
    "clinical drug": "klinisches Arzneimittel",
    "medicinal product form": "Arzneimittelform",
    "morphologic abnormality": "morphologische Veränderung",
    "situation": "Situation",
    "occupation": "Beruf",
    "event": "Ereignis",
    "regime/therapy": "Therapie",
    "specimen": "Probe",
    "product": "Produkt",
    "assessment scale": "Bewertungsskala",
    "environment": "Umgebung",
    "attribute": "Attribut",
    "cell": "Zelle",
    "cell structure": "Zellstruktur",
    "geographic location": "geografischer Ort",
    "record artifact": "Dokument",
    "dose form": "Darreichungsform",
    "person": "Person",
    "disposition": "Disposition",
}

#: The legacy variants: ``bare`` is a CSV column embedded as is, ``templated``
#: the concept sentence in each row's language.
LEGACY_VARIANTS = {"templated": None, "bare": "conceptDisplay"}

#: The rendered variants beyond the legacy two: core-lib's document templates.
DOC_TEMPLATES: dict[str, Template] = {
    name: template for name, template in DOCUMENT_TEMPLATES.items()
    if name not in LEGACY_VARIANTS
}


def is_variant(name: str) -> bool:
    return name in LEGACY_VARIANTS or name in DOC_TEMPLATES


def variant_input_column(name: str) -> str | None:
    """The CSV column a variant embeds as is, or None for a rendered one."""
    return LEGACY_VARIANTS.get(name)


def primary_language(tag) -> str:
    """``en-US`` -> ``en``, blank -> ``de``: what core-lib's indexer does with
    conceptDisplayLanguage (DocumentFieldMapper.languageOf)."""
    if not isinstance(tag, str) or not tag.strip():
        return "de"
    return re.split(r"[-_]", tag.strip().lower(), maxsplit=1)[0]


def variant_template_text(name: str, language: str = "de") -> str:
    """The template text behind a rendered variant's field in ``language``."""
    return DOCUMENT_TEMPLATES[name].text_for(language)


def variant_template(name: str, language: str = "de") -> str:
    """The template name recorded for a variant's field in ``language``."""
    if name in LEGACY_VARIANTS:
        return template_for(name, language)
    if name == "templated_t256":
        return template_for("templated", language) + "_t256"
    return name


def load_tags(path: str | os.PathLike | None = None) -> dict[tuple[str, str], str]:
    """``{(system url, code): tag}`` from a TSV (system, code, tag), or empty.

    The file is SSB_DOC_TAGS unless named; no file is no tags, and every
    ``[ ({tag})]`` segment then drops out.
    """
    path = path or os.environ.get("SSB_DOC_TAGS")
    if not path:
        return {}
    tags: dict[tuple[str, str], str] = {}
    with open(Path(path), newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) >= 3 and not row[0].startswith("#"):
                tags[(row[0], row[1])] = row[2]
    return tags


def _concept(row: dict) -> tuple[str, str]:
    return str(row.get("resourceUrl", "")), str(row.get("conceptCode", ""))


def _listed_synonyms(row: dict) -> list[str]:
    """The conceptSynonyms column (a JSON array), where the producer writes one."""
    value = row.get("conceptSynonyms")
    if not isinstance(value, str) or not value.strip():
        return []
    synonyms = json.loads(value)
    if not isinstance(synonyms, list) or not all(isinstance(s, str) for s in synonyms):
        raise ValueError(f"conceptSynonyms is not a JSON array of strings: {value[:120]!r}")
    return synonyms


def synonyms_by_concept(rows: "list[dict]") -> dict[tuple[str, str], list[str]]:
    """Every concept's designations in ``rows`` (one CSV, one language): its rows'
    displays, then the conceptSynonyms they list, distinct, in file order."""
    designations: dict[tuple[str, str], dict[str, None]] = {}
    for row in rows:
        names = designations.setdefault(_concept(row), {})
        names[row["conceptDisplay"]] = None
        for synonym in _listed_synonyms(row):
            names[synonym] = None
    return {concept: list(names) for concept, names in designations.items()}


def ingredients(
    row: dict, tags: dict[tuple[str, str], str],
    designations: dict[tuple[str, str], list[str]] | None = None,
) -> Ingredients:
    """One CSV row's ingredients; ``designations`` (synonyms_by_concept) gives
    its synonyms -- the concept's designations other than the row's own."""
    name, title = parse_preamble(row["embeddingInput"])
    titles = SYSTEM_TITLES.get(name, {})
    tag = tags.get(_concept(row), "")
    text = row["conceptDisplay"]
    synonyms = tuple(
        s for s in (designations or {}).get(_concept(row), []) if s != text)
    return Ingredients(
        text,
        Side.DOCUMENT,
        language=primary_language(row.get("conceptDisplayLanguage")),
        system=SYSTEM_LABELS.get(name, name),
        system_name=name,
        system_title_de=titles.get("de", title),
        system_title_en=titles.get("en", title),
        kind=kind_for(row.get("conceptDisplayType", "display")),
        tag=tag,
        tag_de=SNOMED_TAGS_DE.get(tag, tag),
        synonyms=synonyms,
    )


def render_rows(
    rows: "list[dict]", template_name: str,
    tags: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """Every row's text under the document template ``template_name``."""
    template = DOCUMENT_TEMPLATES[template_name]
    designations = synonyms_by_concept(rows) if template.uses("synonyms") else None
    return [template.fill(ingredients(row, tags or {}, designations)) for row in rows]


def variant_max_seq_length(name: str) -> int | None:
    """The token limit a variant asks for, or None for the model's own."""
    template = DOC_TEMPLATES.get(name)
    return template.max_seq_length if template else None


def profiles(vector_fields: dict[str, dict]) -> dict[str, dict[str, dict[str, str]]]:
    """Which of core-lib's profiles this index can serve, per model.

    ``{profile: {model: {"query": template, "document": variant}}}``, a model
    listed under a profile only when the index has the field of that profile's
    document template for it. search-service offers a profile by this record;
    the query template is rendered by rerank-service from the same core-lib.
    """
    from semsearch_embedding.render import PROFILES

    have: dict[str, set[str]] = {}
    for column, info in vector_fields.items():
        # embedding.<model>.<variant>, every language in one field (an index from before
        # 2026-11-04 had one per language, ...@de and ...@en: the same variants).
        column = column.partition("@")[0]
        if not column.startswith("embedding."):
            continue
        variant = info["variant"]
        model = column[len("embedding."):-len("." + variant)]
        have.setdefault(model, set()).add(variant)
    out: dict[str, dict[str, dict[str, str]]] = {}
    for profile in PROFILES.values():
        for model, variants in sorted(have.items()):
            query, document = profile.templates(model)
            if document.name in variants:
                out.setdefault(profile.name, {})[model] = {
                    "query": query.name, "document": document.name}
    return out
