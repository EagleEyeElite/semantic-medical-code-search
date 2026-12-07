"""The renderer: one function between a text and the model that embeds it."""

import doctest

import pytest

from semsearch_embedding import render
from semsearch_embedding.render import (
    ARCTIC,
    BEST,
    BIOLORD,
    DOCUMENT_TEMPLATES,
    E5,
    QUERY_TEMPLATES,
    Ingredients,
    Side,
    Template,
    render_query,
)

ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"


def doc(text="Schlafapnoe", **kw):
    kw.setdefault("system", "ICD-10-GM")
    return Ingredients(text, Side.DOCUMENT, **kw)


def test_the_module_example_holds():
    assert doctest.testmod(render).failed == 0


def test_bare_is_the_text_as_written():
    assert DOCUMENT_TEMPLATES["bare"].fill(doc("A {b} [c]")) == "A {b} [c]"


def test_an_optional_segment_needs_every_slot_inside_it():
    t = Template("t", "{text}[ ({tag})] | {system}")
    assert t.fill(doc()) == "Schlafapnoe | ICD-10-GM"
    assert t.fill(doc(tag="disorder")) == "Schlafapnoe (disorder) | ICD-10-GM"


def test_templated_is_the_producers_sentence_in_the_rows_language():
    """0.2.8's embeddingInput, byte for byte, for a German and an English row."""
    kw = {
        "system_name": "SNOMED CT",
        "system_title_de": "klinische Terminologie",
        "system_title_en": "clinical terminology",
        "kind": "Default",
    }
    t = DOCUMENT_TEMPLATES["templated"]
    assert t.fill(doc("Myokardinfarkt", **kw)) == (
        "Das Konzept ist Teil des Codesystems 'SNOMED CT', einem System für "
        "'klinische Terminologie'. Default: Das Konzept 'Myokardinfarkt'"
    )
    assert t.fill(doc("Myocardial infarction", language="en", **kw)) == (
        "The concept is part of the code system 'SNOMED CT', a system for "
        "'clinical terminology'. Default: The concept 'Myocardial infarction'"
    )


def test_synonyms_are_opt_in():
    with_syn = doc("LCHAD-Mangel", synonyms=("LCHADD", "LCHAD deficiency"))
    assert DOCUMENT_TEMPLATES["label"].fill(with_syn) == "LCHAD-Mangel | ICD-10-GM"
    assert DOCUMENT_TEMPLATES["label_syn"].fill(with_syn) == (
        "LCHAD-Mangel (LCHADD, LCHAD deficiency) | ICD-10-GM"
    )
    assert (
        DOCUMENT_TEMPLATES["label_syn"].fill(doc("LCHAD-Mangel"))
        == "LCHAD-Mangel | ICD-10-GM"
    )
    assert DOCUMENT_TEMPLATES["templated_syn"].uses("synonyms")
    assert not DOCUMENT_TEMPLATES["templated"].uses("synonyms")


def test_a_profile_picks_per_model_and_side():
    q = render.query("Schlafapnoe", ICD)
    assert BEST.render(ARCTIC, q) == "query: Schlafapnoe"
    assert BEST.render(E5, q).endswith("\nQuery: Schlafapnoe")
    assert BEST.render(BIOLORD, q) == "Schlafapnoe"
    assert BEST.render(ARCTIC, doc()) == "Schlafapnoe | ICD-10-GM"
    assert BEST.render(BIOLORD, doc()) == "Schlafapnoe"
    assert BEST.render("some-other-model", doc()) == "Schlafapnoe"


def test_every_profile_names_known_templates_for_every_model():
    for profile in render.PROFILES.values():
        assert "*" in profile.models
        for query, document in profile.models.values():
            assert QUERY_TEMPLATES[query.name] is query
            assert DOCUMENT_TEMPLATES[document.name] is document


def test_a_query_template_that_names_the_system_needs_one():
    assert render_query("label", ["Schlafapnoe"], ICD) == ["Schlafapnoe | ICD-10-GM"]
    assert render_query("bare", ["Schlafapnoe"]) == ["Schlafapnoe"]
    with pytest.raises(ValueError, match="exactly one"):
        render_query("label", ["Schlafapnoe"])
    with pytest.raises(KeyError):
        render_query("no-such-template", ["x"])
