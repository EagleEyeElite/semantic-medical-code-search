"""What text a model sees: one renderer for documents and queries.

Everything that embeds calls this right before it embeds -- lucene-index-builder
for the documents, rerank-service for every query -- so the two sides of a
vector search are rendered by the same code, and the core-lib commit an index
and an embed service already have to agree on (a 409 otherwise) pins that.

Three levels, each a plain value:

1. ``Template`` -- text with ``{slots}`` and ``[optional segments]``. ``fill``
   is the whole renderer; ``{text}`` alone is "bare".
2. ``Ingredients`` -- what the caller knows about one text: the text, which
   side it is on, its language, its code system, synonyms, ...
3. ``Profile`` -- per model, which template a query gets and which a document
   gets. ``Profile.render(model, ingredients)`` picks and fills.

    >>> ing = Ingredients("Schlafapnoe", Side.DOCUMENT, system="ICD-10-GM")
    >>> BEST.render("Snowflake-snowflake-arctic-embed-l-v2.0", ing)
    'Schlafapnoe | ICD-10-GM'

Templates are data, so there is no per-model branch anywhere: a model's own
query format ("query: ", e5's instruction) is a row of a profile.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    QUERY = "query"
    DOCUMENT = "document"


@dataclass(frozen=True)
class Ingredients:
    """Everything a template may use about one text. Empty means unknown."""

    text: str
    side: Side
    language: str = "de"
    #: The code system: short label ("ICD-10-GM"), the name the producers'
    #: sentence writes ("ICD10GM"), its title in each wording.
    system: str = ""
    system_name: str = ""
    system_title_de: str = ""
    system_title_en: str = ""
    #: A document's designation kind, "Default" or "Synonym".
    kind: str = ""
    #: The concept's type (SNOMED's semantic tag), English and German.
    tag: str = ""
    tag_de: str = ""
    #: The concept's other designations. A document template that uses them
    #: makes a synonym benchmark meaningless: its queries are those synonyms.
    synonyms: tuple[str, ...] = ()

    def slots(self) -> dict[str, str]:
        return {
            "text": self.text,
            "system": self.system,
            "system_name": self.system_name,
            "system_title_de": self.system_title_de,
            "system_title_en": self.system_title_en,
            "kind": self.kind,
            "tag": self.tag,
            "tag_de": self.tag_de,
            "synonyms": ", ".join(self.synonyms),
        }


_SLOT = re.compile(r"\{([a-z_]+)\}")
_OPTIONAL = re.compile(r"\[([^\[\]]*)\]")


@dataclass(frozen=True)
class Template:
    """A named text with slots; one text per language where wording differs.

    A bracketed segment is dropped when any slot inside it is empty, so
    ``{text}[ ({tag})] | {system}`` reads "Schlafapnoe | ICD-10-GM" for a code
    system without tags. Values are inserted once and never scanned again, so
    a designation with braces or brackets in it stays as written.
    """

    name: str
    text: str | Mapping[str, str]
    #: A token limit to embed this template's texts with, for a model whose own
    #: is lower (BioLORD's 64).
    max_seq_length: int | None = None
    description: str = ""

    def text_for(self, language: str) -> str:
        if isinstance(self.text, str):
            return self.text
        return self.text.get(language) or self.text["de"]

    def uses(self, slot: str) -> bool:
        texts = [self.text] if isinstance(self.text, str) else list(self.text.values())
        return any(slot in _SLOT.findall(t) for t in texts)

    def fill(self, ingredients: Ingredients) -> str:
        text, values = self.text_for(ingredients.language), ingredients.slots()
        out, pos = [], 0
        for match in _OPTIONAL.finditer(text):
            out.append(_fill(text[pos : match.start()], values))
            if all(values[s] for s in _SLOT.findall(match.group(1))):
                out.append(_fill(match.group(1), values))
            pos = match.end()
        out.append(_fill(text[pos:], values))
        return "".join(out)


def _fill(text: str, values: dict[str, str]) -> str:
    return _SLOT.sub(lambda m: values[m.group(1)], text)


@dataclass(frozen=True)
class Profile:
    """Per model, the query template and the document template.

    ``models`` maps a model's registry name to ``(query, document)``; ``"*"`` is
    every other model. A profile's document template is an index field, so a
    profile is only usable on an index built with it.
    """

    name: str
    models: Mapping[str, tuple[Template, Template]] = field(default_factory=dict)
    description: str = ""

    def templates(self, model: str) -> tuple[Template, Template]:
        return self.models.get(model) or self.models["*"]

    def template(self, model: str, side: Side) -> Template:
        query, document = self.templates(model)
        return query if side is Side.QUERY else document

    def render(self, model: str, ingredients: Ingredients) -> str:
        return self.template(model, ingredients.side).fill(ingredients)


# -- The templates ---------------------------------------------------------------

_SENTENCE_DE = (
    "Das Konzept ist Teil des Codesystems '{system_name}', einem System für "
    "'{system_title_de}'. {kind}: Das Konzept '{text}'"
)
_SENTENCE_EN = (
    "The concept is part of the code system '{system_name}', a system for "
    "'{system_title_en}'. {kind}: The concept '{text}'"
)
_SYNONYMS_DE = "[, auch bekannt als: {synonyms}]"
_SYNONYMS_EN = "[, also known as: {synonyms}]"

E5_INSTRUCTION = (
    "Instruct: Given a German or English medical term, retrieve terminology "
    "concepts with the same meaning\nQuery: "
)

#: Document templates, by the name an index field records (its variant).
DOCUMENT_TEMPLATES: dict[str, Template] = {
    t.name: t
    for t in [
        Template("bare", "{text}", description="The designation as written."),
        Template(
            "templated",
            {"de": _SENTENCE_DE, "en": _SENTENCE_EN},
            description="The concept sentence in the designation's own language "
            "(0.2.8's "
            "templated field, without the producers' synonym clauses).",
        ),
        Template(
            "templated_syn",
            {"de": _SENTENCE_DE + _SYNONYMS_DE, "en": _SENTENCE_EN + _SYNONYMS_EN},
            description="templated with the concept's synonyms. "
            "Leaks into a synonym split.",
        ),
        Template(
            "templated_t256",
            {"de": _SENTENCE_DE, "en": _SENTENCE_EN},
            max_seq_length=256,
            description="templated with the token limit raised to 256.",
        ),
        Template(
            "sentence_de",
            _SENTENCE_DE,
            description="The German sentence for every row, whatever its language.",
        ),
        Template(
            "sentence_en",
            _SENTENCE_EN,
            description="The English sentence for every row, whatever its language.",
        ),
        Template(
            "sentence_de_t256",
            _SENTENCE_DE,
            max_seq_length=256,
            description="sentence_de with the token limit raised to 256.",
        ),
        Template(
            "label",
            "{text} | {system}",
            description="Label-like: the designation and its code system.",
        ),
        Template(
            "label_syn",
            "{text}[ ({synonyms})] | {system}",
            description="label with the concept's synonyms. "
            "Leaks into a synonym split.",
        ),
        Template(
            "label_tag",
            "{text}[ ({tag})] | {system}",
            description="label with the concept's type, English tags (SNOMED's own).",
        ),
        Template(
            "label_tag_de",
            "{text}[ ({tag_de})] | {system}",
            description="label_tag with the tags in German.",
        ),
        Template(
            "tag", "{text}[ ({tag})]", description="The designation and its type."
        ),
    ]
}

#: Query templates, by the name a pipeline id carries (``retriever~name``).
QUERY_TEMPLATES: dict[str, Template] = {
    t.name: t
    for t in [
        Template("bare", "{text}", description="The query as typed."),
        Template(
            "e5_instruct",
            E5_INSTRUCTION + "{text}",
            description="e5-instruct's instruction, English: "
            "+0.062 over bare (2026-10-26).",
        ),
        Template(
            "e5_instruct_de",
            "Instruct: Finde zu einem deutschen oder englischen medizinischen "
            "Begriff die Terminologie-Konzepte mit derselben Bedeutung\nQuery: {text}",
            description="The instruction in German: -0.021 against English.",
        ),
        Template(
            "e5_instruct_sys",
            "Instruct: Given a German or English medical term, retrieve "
            "the {system} concept with the same meaning\nQuery: {text}",
            description="The instruction naming the code system: -0.03 to -0.04.",
        ),
        Template(
            "e5_sts",
            "Instruct: Retrieve semantically similar text.\nQuery: {text}",
            description="e5's own instruction for symmetric similarity.",
        ),
        Template(
            "arctic_query",
            "query: {text}",
            description="arctic's query prefix: +0.021.",
        ),
        Template(
            "arctic_token",
            "token: {text}",
            description="Control: a nonsense prefix as long as 'query: '.",
        ),
        Template(
            "label", "{text} | {system}", description="The query and its code system."
        ),
        Template(
            "sentence_de",
            _SENTENCE_DE.replace("{kind}", "Default"),
            description="The documents' sentence around the query, German.",
        ),
        Template(
            "sentence_en",
            _SENTENCE_EN.replace("{kind}", "Default"),
            description="The documents' sentence around the query, English.",
        ),
        Template(
            "concept_de", "Das Konzept '{text}'", description="Short padding, German."
        ),
        Template(
            "concept_en", "The concept '{text}'", description="Short padding, English."
        ),
        Template(
            "term_de",
            "Medizinischer Begriff: {text}",
            description="Short padding, German.",
        ),
        Template(
            "term_en", "Medical term: {text}", description="Short padding, English."
        ),
    ]
}

_Q, _D = QUERY_TEMPLATES, DOCUMENT_TEMPLATES
BIOLORD = "FremyCompany-BioLORD-2023-M"
ARCTIC = "Snowflake-snowflake-arctic-embed-l-v2.0"
E5 = "intfloat-multilingual-e5-large-instruct"

BARE = Profile(
    "bare",
    {"*": (_Q["bare"], _D["bare"])},
    description="Every model on the designation as written: the baseline.",
)
TEMPLATED = Profile(
    "templated",
    {"*": (_Q["bare"], _D["templated"])},
    description="0.2.8's default: bare queries on the concept sentence.",
)
NATIVE = Profile(
    "native",
    {
        E5: (_Q["e5_instruct"], _D["templated"]),
        ARCTIC: (_Q["arctic_query"], _D["templated"]),
        "*": (_Q["bare"], _D["templated"]),
    },
    description="Each model's own query format on the concept sentence.",
)
BEST = Profile(
    "best",
    {
        E5: (_Q["e5_instruct"], _D["label"]),
        ARCTIC: (_Q["arctic_query"], _D["label"]),
        BIOLORD: (_Q["bare"], _D["bare"]),
        "*": (_Q["bare"], _D["bare"]),
    },
    description="Each model's best pair measured (2026-10-26): its own query "
    "format on labels, BioLORD bare on bare.",
)

PROFILES: dict[str, Profile] = {p.name: p for p in (BARE, TEMPLATED, NATIVE, BEST)}


# -- Code systems -----------------------------------------------------------------

#: What a query's ingredients say about the code system it is searched in, by
#: system URL. ``name`` and ``title_de`` are the producers' sentence's, so a
#: query rendered as sentence_de reads the documents' sentence word for word.
_ICF_TITLE = "International Classification of Functioning, Disability and Health"
SYSTEMS: dict[str, dict[str, str]] = {
    "http://snomed.info/sct": {
        "label": "SNOMED CT",
        "name": "SNOMED CT",
        "title_de": "klinische Terminologie",
        "title_en": "clinical terminology",
    },
    "http://loinc.org": {
        "label": "LOINC",
        "name": "LOINC",
        "title_de": "Laboruntersuchungen und klinische Beobachtungen",
        "title_en": "laboratory tests and clinical observations",
    },
    "http://www.orpha.net": {
        "label": "ORPHAcodes",
        "name": "ORPHAcodes",
        "title_de": "ORPHAcodes for identification / coding of rare diseases",
        "title_en": "ORPHAcodes for identification / coding of rare diseases",
    },
    "http://fhir.de/CodeSystem/bfarm/icd-10-gm": {
        "label": "ICD-10-GM",
        "name": "ICD10GM",
        "title_de": "Internationale statistische Klassifikation der Krankheiten und "
        "verwandter Gesundheitsprobleme",
        "title_en": "International Statistical Classification of Diseases and Related "
        "Health Problems",
    },
    "http://hl7.org/fhir/sid/icd-10": {
        "label": "ICD-10",
        "name": "ICD10",
        "title_de": "International Statistical Classification of Diseases and Related "
        "Health Problems, 10th Revision",
        "title_en": "International Statistical Classification of Diseases and Related "
        "Health Problems, 10th Revision",
    },
    "http://fhir.de/CodeSystem/bfarm/ops": {
        "label": "OPS",
        "name": "OPS",
        "title_de": "Operationen- und Prozedurenschlüssel",
        "title_en": "Operation and Procedure Classification",
    },
    "http://terminology.hl7.org/CodeSystem/icd-o-3": {
        "label": "ICD-O-3",
        "name": "ICDO",
        "title_de": "International Classification of Diseases for Oncology (ICD-O) - "
        "3rd Edition, 2nd Revision 2019",
        "title_en": "International Classification of Diseases for Oncology (ICD-O) - "
        "3rd Edition, 2nd Revision 2019",
    },
    "http://hl7.org/fhir/sid/icf": {
        "label": "ICF",
        "name": "ICF",
        "title_de": _ICF_TITLE,
        "title_en": _ICF_TITLE,
    },
}


def query(text: str, system: str | None = None, language: str = "de") -> Ingredients:
    """A query's ingredients; ``system`` is the URL it is searched in, if one."""
    s = SYSTEMS.get(system or "", {})
    return Ingredients(
        text,
        Side.QUERY,
        language=language,
        system=s.get("label", ""),
        system_name=s.get("name", ""),
        system_title_de=s.get("title_de", ""),
        system_title_en=s.get("title_en", ""),
    )


def render_query(
    template: str, texts: list[str], system: str | None = None
) -> list[str]:
    """Every query under the named query template (rerank-service's /embed/batch).

    A template that names the code system needs the request's one system: a
    query searched across several has none to name, and rendering an empty
    slot would embed a different text than the template promises.
    """
    t = QUERY_TEMPLATES[template]
    if (
        any(
            t.uses(s)
            for s in ("system", "system_name", "system_title_de", "system_title_en")
        )
        and (system or "") not in SYSTEMS
    ):
        raise ValueError(
            f"query template {template!r} names the code system: "
            "the request must filter to exactly one known system"
        )
    return [t.fill(query(text, system)) for text in texts]
