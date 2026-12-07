"""The document-template renderer: one renderer, its ingredients read from the CSV."""

import pytest

from lucene_index_builder import templates

PREAMBLE_DE = ("Das Konzept ist Teil des Codesystems 'ICD10GM', einem System für "
               "'Internationale statistische Klassifikation der Krankheiten und verwandter "
               "Gesundheitsprobleme'. ")


def row(display, kind="display", embedding_input=None, code="G47.3"):
    return {
        "resourceUrl": "http://fhir.de/CodeSystem/bfarm/icd-10-gm",
        "conceptCode": code,
        "conceptDisplay": display,
        "conceptDisplayType": kind,
        "embeddingInput": embedding_input or PREAMBLE_DE + f"Default: Das Konzept '{display}'",
    }


def test_sentence_de_is_the_producers_sentence():
    """For a row the producer wrote the plain sentence for, the renderer writes the
    same bytes -- checked over every row of a build by the experiment's script."""
    r = row("Schlafapnoe")
    assert templates.render_rows([r], "sentence_de") == [r["embeddingInput"]]


def test_the_label_names_the_system_as_a_user_does():
    assert templates.render_rows([row("Schlafapnoe")], "label") == ["Schlafapnoe | ICD-10-GM"]


def test_an_optional_segment_drops_out_without_its_value():
    assert templates.render_rows([row("Schlafapnoe")], "label_tag") == ["Schlafapnoe | ICD-10-GM"]
    tags = {("http://fhir.de/CodeSystem/bfarm/icd-10-gm", "G47.3"): "disorder"}
    assert templates.render_rows([row("Schlafapnoe")], "label_tag", tags) == [
        "Schlafapnoe (disorder) | ICD-10-GM"]
    assert templates.render_rows([row("Schlafapnoe")], "label_tag_de", tags) == [
        "Schlafapnoe (Krankheit) | ICD-10-GM"]


def test_a_value_is_inserted_once_and_never_read_as_a_template():
    odd = "Wert {designation} [mmol/l] ({tag})"
    assert templates.render_rows([row(odd)], "label_tag") == [odd + " | ICD-10-GM"]


def test_the_english_wording_uses_the_english_title_and_kind_words():
    assert templates.render_rows([row("Schlafapnoe", kind="synonym")], "sentence_en") == [
        "The concept is part of the code system 'ICD10GM', a system for 'International "
        "Statistical Classification of Diseases and Related Health Problems'. "
        "Synonym: The concept 'Schlafapnoe'"]


def test_an_english_preamble_parses_too():
    assert templates.parse_preamble(
        "The concept is part of the code system 'LOINC', a system for 'laboratory tests and "
        "clinical observations'. Default: The concept 'x'") == (
        "LOINC", "laboratory tests and clinical observations")


def test_a_row_without_a_known_preamble_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match="preamble"):
        templates.render_rows([row("x", embedding_input="Something else")], "label")


def test_variants_name_their_templates():
    assert templates.variant_template("templated", "en") == "concept_sentence_en"
    assert templates.variant_template("templated_t256") == "concept_sentence_de_t256"
    assert templates.variant_template("label_tag") == "label_tag"
    assert templates.variant_input_column("label") is None
    assert templates.variant_max_seq_length("sentence_de_t256") == 256
    assert templates.variant_max_seq_length("bare") is None


def test_the_renderer_is_core_libs():
    """One renderer: the builder's document templates are core-lib's objects."""
    from semsearch_embedding import render

    assert templates.DOC_TEMPLATES["label"] is render.DOCUMENT_TEMPLATES["label"]
    assert templates.variant_template_text("templated", "en") == (
        render.DOCUMENT_TEMPLATES["templated"].text_for("en"))


def test_templated_picks_its_wording_by_the_rows_language():
    en = {**row("Sleep apnea"), "conceptDisplayLanguage": "en-US"}
    de, english = templates.render_rows([row("Schlafapnoe"), en], "templated")
    assert de.startswith("Das Konzept") and english.startswith("The concept")


def test_synonyms_are_the_concepts_other_rows_and_its_listed_synonyms():
    rows = [
        row("Schlafapnoe"),
        row("Schlafapnoe-Syndrom", kind="synonym"),
        {**row("LCHAD-Mangel", code="5"),
         "conceptSynonyms": '["LCHADD", "LCHAD-Mangel", "Langketten-Mangel"]'},
        row("Ohne Synonyme", code="X"),
    ]
    assert templates.render_rows(rows, "label_syn") == [
        "Schlafapnoe (Schlafapnoe-Syndrom) | ICD-10-GM",
        "Schlafapnoe-Syndrom (Schlafapnoe) | ICD-10-GM",
        "LCHAD-Mangel (LCHADD, Langketten-Mangel) | ICD-10-GM",
        "Ohne Synonyme | ICD-10-GM",
    ]
    # Opt-in: the plain templates do not see them.
    assert templates.render_rows(rows[:1] + rows[1:2], "label") == [
        "Schlafapnoe | ICD-10-GM", "Schlafapnoe-Syndrom | ICD-10-GM"]


def test_a_malformed_synonym_column_is_an_error():
    with pytest.raises(ValueError, match="JSON array"):
        templates.render_rows(
            [{**row("x"), "conceptSynonyms": '{"a": 1}'}], "label_syn")


def test_an_index_offers_the_profiles_whose_document_fields_it_has():
    from semsearch_embedding.render import ARCTIC, BIOLORD

    fields = {
        f"embedding.{ARCTIC}.templated": {"variant": "templated"},
        f"embedding.{ARCTIC}.label": {"variant": "label"},
        # an index before 2026-11-04: one field per language
        f"embedding.{BIOLORD}.bare@en": {"variant": "bare"},
    }
    offered = templates.profiles(fields)
    assert offered["best"] == {
        ARCTIC: {"query": "arctic_query", "document": "label"},
        BIOLORD: {"query": "bare", "document": "bare"},
    }
    assert offered["templated"] == {ARCTIC: {"query": "bare", "document": "templated"}}
    assert offered["bare"] == {BIOLORD: {"query": "bare", "document": "bare"}}
