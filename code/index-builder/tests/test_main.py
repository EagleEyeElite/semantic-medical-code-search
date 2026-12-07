"""Offline tests for the multi-model / multi-variant embedding plan.

``process_all_embeddings`` decides which (model x variant) lands in which CSV
column and what index-metadata will say about each vector field — that logic is
what these tests pin down, with a stub embedder standing in for core-lib's
EmbedderWrapper (no GPU, no registry, no model files).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import lucene_index_builder.main as main_module
from lucene_index_builder import templates
from lucene_index_builder.main import WorkflowOrchestrator


def encode_vector(values) -> str:
    """base64(gzip(.npy)) — the wire format _record_dimension decodes."""
    import base64
    import gzip
    import io

    import numpy as np

    buf = io.BytesIO()
    np.save(buf, np.asarray(values, dtype="float32"))
    return base64.b64encode(gzip.compress(buf.getvalue())).decode("ascii")


class StubEmbedder:
    """Mimics EmbedderWrapper: context manager, list[str] -> list[encoded vector].

    The vectors have to be real: the build decodes the first and last of every
    column to stamp its dimension and dtype, and refuses anything that is not
    float32. The text still reaches the assertions -- ``embedded_texts`` records
    what each model was asked to embed, which is how a test tells the templated
    input apart from the bare one.
    """

    def __init__(self, model_path, model_id, gpu_count=0, batch_size=32,
                 sort_by_length=True, precision="fp32", max_seq_length=None):
        self.max_seq_length = max_seq_length
        self.model_path = model_path
        self.model_id = model_id
        self.batch_size = batch_size
        self.sort_by_length = sort_by_length
        self.precision = precision
        self.embedded_texts: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def embed(self, texts):
        self.embedded_texts.extend(texts)
        # Width varies by model so a test can tell the columns apart by dimension.
        width = 4 if "sapbert" in str(self.model_path) else 3
        return [encode_vector([float(len(t))] * width) for t in texts]

    def embed_many(self, groups):
        """The builder asks for every CSV in one call now; the stub answers per
        group in the same order, which is what the real one guarantees."""
        return {name: self.embed(texts) for name, texts in groups.items()}


def identity(name, package_id):
    """A registry identity, the shape resolve() hands to process_all_embeddings."""
    return {
        "name": name,
        "version": "1.0.0",
        "project": "semantic-search/model-registry-manifest",
        "package_id": package_id,
    }


def model(name, package_id):
    return {"name": name, "path": f"/m/{name}", "identity": identity(name, package_id)}


def sentence(display, kind="Default"):
    """A producer's embeddingInput for a test code system: the preamble the
    renderer reads the system from, then the designation."""
    return ("Das Konzept ist Teil des Codesystems 'TEST', einem System für 'Tests'. "
            f"{kind}: Das Konzept '{display}'")


@pytest.fixture
def orchestrator(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "EmbedderWrapper", StubEmbedder)
    orch = WorkflowOrchestrator(monorepo_root=tmp_path, gpu_count=0, cpu_count=1)
    orch.python_embedded_csv_dir = tmp_path / "embedded"

    csv = tmp_path / "pkg.csv"
    pd.DataFrame(
        {
            "conceptCode": ["E11", "J45"],
            "conceptDisplay": ["Diabetes mellitus Typ 2", "Asthma bronchiale"],
            "embeddingInput": [
                sentence("Diabetes mellitus Typ 2"),
                sentence("Asthma bronchiale"),
            ],
        }
    ).to_csv(csv, sep="|", index=False)
    return orch, csv


def test_single_model_single_variant_names_the_field_for_what_it_holds(orchestrator):
    """No privileged model: even a one-model index namespaces its vector column,
    and the metadata states the model, the variant and the template by name."""
    orch, csv = orchestrator

    (out,) = orch.process_all_embeddings(
        [csv], [model("sapbert", 9953)], variants=("templated",)
    )

    df = pd.read_csv(out, sep="|", dtype=str)
    assert "embedding" not in df.columns, "there is no legacy un-namespaced column"
    assert [c for c in df.columns if c.startswith("embedding.")] == [
        "embedding.sapbert.templated"
    ]
    assert orch.vector_field_info == {
        "embedding.sapbert.templated": {
            "model": identity("sapbert", 9953),
            "variant": "templated",
            "input_column": "rendered:templated",
            "template": "concept_sentence_de",
            "template_text": templates.DOC_TEMPLATES["sentence_de"].text,
            "languages": {"de": {
                "template": "concept_sentence_de",
                "template_text": templates.DOC_TEMPLATES["sentence_de"].text,
            }},
            "dimensions": 4,
            "dtype": "float32",
        }
    }


def test_multi_model_multi_variant_columns_and_metadata(orchestrator):
    orch, csv = orchestrator
    models = [model("sapbert", 9953), model("biolord", 9954)]

    (out,) = orch.process_all_embeddings([csv], models, variants=("templated", "bare"))

    df = pd.read_csv(out, sep="|", dtype=str)
    assert {c for c in df.columns if c.startswith("embedding.")} == {
        "embedding.sapbert.templated",
        "embedding.sapbert.bare",
        "embedding.biolord.templated",
        "embedding.biolord.bare",
    }
    # Each field states the template it was built from -- "bare" is a name like any
    # other, so an index can say the designation went in unmodified rather than
    # leaving that indistinguishable from an identity template.
    # The CSV column is the Lucene field, every language in one (core-lib, since 2026-11-04).
    assert set(orch.vector_field_info) == {c for c in df.columns if c.startswith("embedding.")}
    assert orch.vector_field_info["embedding.biolord.bare"] == {
        "model": identity("biolord", 9954),
        "variant": "bare",
        "input_column": "conceptDisplay",
        "template": "bare",
        "languages": {"de": {"template": "bare"}},
        "dimensions": 3,
        "dtype": "float32",
    }
    assert (
        orch.vector_field_info["embedding.biolord.templated"]["template"]
        == "concept_sentence_de"
    )


def test_english_rows_share_the_field_and_state_their_template(orchestrator, tmp_path):
    """An English CSV embeds into the same columns, and the indexer writes its
    vectors into the same embedding.<model>.<variant> as the German ones (since
    2026-11-04: one HNSW graph, a language a filter on lang). The metadata describes the
    field once; "languages" holds each language's template."""
    orch, csv = orchestrator
    en = tmp_path / "snomed-ct-en.csv"
    pd.DataFrame(
        {
            "conceptCode": ["44054006"],
            "conceptDisplay": ["Type 2 diabetes mellitus"],
            "conceptDisplayLanguage": ["en"],
            "embeddingInput": ["The concept is part of the code system 'SNOMED CT', a "
                               "system for 'clinical terminology'. Default: The concept "
                               "'Type 2 diabetes mellitus'"],
        }
    ).to_csv(en, sep="|", index=False)

    orch.process_all_embeddings([csv, en], [model("biolord", 9954)],
                                variants=("templated", "bare"))

    assert set(orch.vector_field_info) == {
        "embedding.biolord.templated", "embedding.biolord.bare"}
    templated = orch.vector_field_info["embedding.biolord.templated"]
    assert templated["template"] == "concept_sentence_de"
    assert templated["dimensions"] == 3
    assert "language" not in templated
    assert templated["languages"] == {
        "de": {"template": "concept_sentence_de",
               "template_text": templates.DOC_TEMPLATES["sentence_de"].text},
        "en": {"template": "concept_sentence_en",
               "template_text": templates.DOC_TEMPLATES["sentence_en"].text},
    }
    assert orch.vector_field_info["embedding.biolord.bare"]["languages"] == {
        "de": {"template": "bare"}, "en": {"template": "bare"}}


def test_the_variants_embed_different_text(orchestrator):
    """The templated variant embeds the concept sentence, the bare one
    conceptDisplay -- which is the whole reason both exist."""
    orch, csv = orchestrator
    seen: list[StubEmbedder] = []
    original = main_module.EmbedderWrapper

    def recording(*args, **kwargs):
        stub = original(*args, **kwargs)
        seen.append(stub)
        return stub

    main_module.EmbedderWrapper = recording
    try:
        orch.process_all_embeddings([csv], [model("sapbert", 9953)],
                                    variants=("templated", "bare"))
    finally:
        main_module.EmbedderWrapper = original

    (stub,) = seen
    assert stub.embedded_texts == [
        sentence("Diabetes mellitus Typ 2"),
        sentence("Asthma bronchiale"),
        "Diabetes mellitus Typ 2",
        "Asthma bronchiale",
    ]


def test_templated_variant_is_mandatory(orchestrator):
    orch, csv = orchestrator
    models = [model("sapbert", 9953)]
    with pytest.raises(SystemExit, match="templated"):
        orch.process_all_embeddings([csv], models, variants=("bare",))


def test_a_dev_build_may_leave_the_templated_variant_out(orchestrator, monkeypatch):
    """A template experiment indexes new variants beside an index that already has
    the templated ones; only a --dev-metadata build may, a published one may not."""
    orch, csv = orchestrator
    monkeypatch.setattr(main_module, "_DEV_METADATA", True)
    orch.process_all_embeddings([csv], [model("sapbert", 9953)], variants=("bare",))
    assert list(orch.vector_field_info) == ["embedding.sapbert.bare"]


PREAMBLE = "Das Konzept ist Teil des Codesystems 'SNOMED CT', einem System für 'klinische Terminologie'. "


@pytest.fixture
def snomed_csv(tmp_path):
    csv = tmp_path / "snomed-ct.csv"
    pd.DataFrame({
        "resourceUrl": ["http://snomed.info/sct"] * 2,
        "conceptCode": ["10000006", "22298006"],
        "conceptDisplay": ["Ausstrahlender Thoraxschmerz", "Myokardinfarkt"],
        "conceptDisplayType": ["display", "synonym"],
        "embeddingInput": [PREAMBLE + "Default: Das Konzept 'Ausstrahlender Thoraxschmerz'",
                           PREAMBLE + "Synonym: Das Konzept 'Myokardinfarkt'"],
    }).to_csv(csv, sep="|", index=False)
    return csv


def test_a_rendered_variant_embeds_the_template_and_says_which(orchestrator, snomed_csv,
                                                              tmp_path, monkeypatch):
    """A document template is rendered at the embedding step from the CSV's own
    columns, and its field records the template by name and by text."""
    orch, _ = orchestrator
    tags = tmp_path / "tags.tsv"
    tags.write_text("http://snomed.info/sct\t10000006\tfinding\n")
    monkeypatch.setenv("SSB_DOC_TAGS", str(tags))
    seen: list[StubEmbedder] = []
    original = main_module.EmbedderWrapper
    monkeypatch.setattr(main_module, "EmbedderWrapper",
                        lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])

    orch.process_all_embeddings([snomed_csv], [model("sapbert", 9953)],
                                variants=("templated", "label_tag"))

    (stub,) = seen
    assert stub.embedded_texts[2:] == [
        "Ausstrahlender Thoraxschmerz (finding) | SNOMED CT",
        "Myokardinfarkt | SNOMED CT",
    ]
    info = orch.vector_field_info["embedding.sapbert.label_tag"]
    assert info["template"] == "label_tag"
    assert info["input_column"] == "rendered:label_tag"
    assert info["template_text"] == "{text}[ ({tag})] | {system}"
    assert "tags_sha256" in info


def test_a_token_limit_template_gets_its_own_embedder_and_only_where_it_raises_the_limit(
        orchestrator, snomed_csv, tmp_path, monkeypatch):
    """BioLORD truncates at 64 tokens; a _t256 template embeds with 256 for a model
    below that and is skipped for one already above it, whose vectors would be the
    plain template's."""
    orch, _ = orchestrator
    short, long_ = tmp_path / "short", tmp_path / "long"
    for path, limit in ((short, 64), (long_, 512)):
        path.mkdir()
        (path / "sentence_bert_config.json").write_text(f'{{"max_seq_length": {limit}}}')
    seen: list[StubEmbedder] = []
    original = main_module.EmbedderWrapper
    monkeypatch.setattr(main_module, "EmbedderWrapper",
                        lambda *a, **k: seen.append(original(*a, **k)) or seen[-1])
    models = [dict(model("biolord", 1), path=str(short)), dict(model("e5", 2), path=str(long_))]

    orch.process_all_embeddings([snomed_csv], models,
                                variants=("templated", "templated_t256"))

    assert sorted((s.model_path, s.max_seq_length or 0) for s in seen) == [
        (str(long_), 0), (str(short), 0), (str(short), 256)]
    assert "embedding.e5.templated_t256" not in orch.vector_field_info
    info = orch.vector_field_info["embedding.biolord.templated_t256"]
    assert info["max_seq_length"] == 256
    assert info["template"] == "concept_sentence_de_t256"
    assert info["input_column"] == "rendered:templated_t256"


def test_templated_drops_the_producers_synonym_and_definition_clauses(orchestrator, tmp_path):
    """ORPHAcodes' embeddingInput lists the concept's synonyms and definition,
    and the ORPHA synonym split queries with exactly those synonyms. templated
    is the same sentence for every terminology: preamble, kind, designation."""
    orch, _ = orchestrator
    preamble = ("Das Konzept ist Teil des Codesystems 'ORPHAcodes', einem System für "
                "'ORPHAcodes for identification / coding of rare diseases'. ")
    orpha = tmp_path / "orphacodes.csv"
    pd.DataFrame({
        "conceptCode": ["5"],
        "conceptDisplay": ["LCHAD-Mangel"],
        "conceptDisplayLanguage": ["de"],
        "conceptDisplayType": ["display"],
        "embeddingInput": [preamble + "Deutsch: Das Konzept 'LCHAD-Mangel', auch bekannt "
                           "als 'LCHADD', wird definiert als 'Eine Störung'."],
    }).to_csv(orpha, sep="|", index=False)
    seen: list[StubEmbedder] = []
    original = main_module.EmbedderWrapper
    main_module.EmbedderWrapper = lambda *a, **k: seen.append(original(*a, **k)) or seen[-1]
    try:
        orch.process_all_embeddings([orpha], [model("sapbert", 9953)], variants=("templated",))
    finally:
        main_module.EmbedderWrapper = original

    assert seen[0].embedded_texts == [preamble + "Default: Das Konzept 'LCHAD-Mangel'"]


def test_unknown_variant_is_rejected(orchestrator):
    orch, csv = orchestrator
    models = [model("sapbert", 9953)]
    with pytest.raises(SystemExit, match="unknown"):
        orch.process_all_embeddings([csv], models, variants=("templated", "typo"))


# ---------------------------------------------------------------- snomed source

def test_counts_documents_per_language(tmp_path):
    """SNOMED CT is one code system in two languages: one entry, its documents
    counted per designation language, en-US and en-GB both as "en"."""
    from lucene_index_builder.main import _count_systems

    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    header = "resourceUrl|resourceVersion|conceptCode|conceptDisplay|conceptDisplayLanguage"
    (csv_dir / "snomed-ct.csv").write_text("\n".join([
        header, "http://snomed.info/sct|20260515|1|Sepsis|de"]), encoding="utf-8")
    (csv_dir / "snomed-ct-en.csv").write_text("\n".join([
        header,
        "http://snomed.info/sct|20260515|1|Sepsis|en",
        "http://snomed.info/sct|20260515|2|Theatre|en-GB",
        "http://snomed.info/sct|20260515|2|Theater|en-US",
    ]), encoding="utf-8")

    documents, systems = _count_systems(csv_dir)

    assert documents == 4
    assert systems == [{
        "system": "http://snomed.info/sct",
        "version": "20260515",
        "canonical": "http://snomed.info/sct|20260515",
        "documents": 4,
        "languages": {"de": 1, "en": 3},
    }]


def test_snomed_english_rows_every_concept_no_fsn():
    """English rows: the en-US display plus every distinct English synonym
    (en-US, en-GB, untagged en), never a fully specified name or a German term;
    packaged as snomed-ct-en with the English template."""
    from lucene_index_builder.snomed_source import entries_to_rows

    entries = [{
        "code": "217424005",
        "display": "Accident due to collapse of burning theater",
        "designation": [
            {"language": "en-US", "use": {"code": "900000000000013009"},
             "value": "Accident due to collapse of burning theater"},
            {"language": "en-GB", "use": {"code": "900000000000013009"},
             "value": "Accident due to collapse of burning theatre"},
            {"language": "en", "use": {"code": "900000000000013009"},
             "value": "Burning theatre collapse"},
            {"language": "en-US", "use": {"code": "900000000000003001"},
             "value": "Accident due to collapse of burning theater (event)"},
            {"language": "de-DE", "use": {"code": "900000000000013009"},
             "value": "Unfall durch Einsturz eines brennenden Theaters"},
        ],
    }]
    rows = entries_to_rows(entries, "http://snomed.info/sct/11000274103/version/20260515",
                           language="en")

    assert [(r["conceptDisplayType"], r["conceptDisplay"]) for r in rows] == [
        ("display", "Accident due to collapse of burning theater"),
        ("synonym", "Accident due to collapse of burning theatre"),
        ("synonym", "Burning theatre collapse"),
    ]
    assert {r["packageName"] for r in rows} == {"snomed-ct-en"}
    assert {r["conceptDisplayLanguage"] for r in rows} == {"en"}
    assert rows[0]["embeddingInput"] == (
        "The concept is part of the code system 'SNOMED CT', a system for "
        "'clinical terminology'. Default: The concept "
        "'Accident due to collapse of burning theater'")


def test_snomed_entries_to_rows_display_and_german_synonyms(tmp_path):
    """One display row + one row per distinct German synonym; English designations
    and case-duplicates of the display stay out; version parsed from the URI."""
    from lucene_index_builder.snomed_source import entries_to_rows, write_csv

    entries = [
        {
            "code": "10001005",
            "display": "Bakterielle Sepsis",
            "version": "http://snomed.info/sct/11000274103/version/20260515",
            "designation": [
                {"language": "en-US", "use": {"code": "900000000000013009"},
                 "value": "Bacterial sepsis"},
                {"language": "de-DE", "use": {"code": "900000000000013009"},
                 "value": "bakterielle SEPSIS"},  # == display, case-insensitive -> dropped
                {"language": "de-DE", "use": {"code": "900000000000013009"},
                 "value": "Bakterielle Septikämie"},
                {"language": "de-DE", "use": {"code": "900000000000003001"},
                 "value": "FSN darf nicht rein (falscher use-Code)"},
            ],
        },
        {"code": "999", "display": "", "designation": []},  # no German display -> no rows
    ]
    rows = entries_to_rows(entries, "http://snomed.info/sct/11000274103/version/20260515")

    assert [(r["conceptDisplayType"], r["conceptDisplay"]) for r in rows] == [
        ("display", "Bakterielle Sepsis"),
        ("synonym", "Bakterielle Septikämie"),
    ]
    assert all(r["resourceUrl"] == "http://snomed.info/sct" for r in rows)
    assert all(r["resourceVersion"] == "20260515" for r in rows)
    assert "Das Konzept 'Bakterielle Septikämie'" in rows[1]["embeddingInput"]
    assert "Synonym:" in rows[1]["embeddingInput"]
    assert "Default:" in rows[0]["embeddingInput"]

    # the written CSV must be readable by the embedding stage's pandas contract
    import pandas as pd
    out = write_csv(rows, tmp_path / "snomed-ct.csv")
    df = pd.read_csv(out, sep="|", dtype=str)
    assert list(df["conceptCode"]) == ["10001005", "10001005"]
    assert list(df["embeddingInput"].str.contains("SNOMED CT")) == [True, True]


# ----------------------------------------------------------------- loinc source

def test_loinc_entries_to_rows_display_only_by_default(tmp_path):
    """German LONG_COMMON_NAME becomes the display row; the German FSN is opt-in;
    English designations and inactive concepts stay out."""
    from lucene_index_builder.loinc_source import entries_to_rows, write_csv

    entries = [
        {
            "code": "32240-4",
            "display": "Fructose [Nachweis] in Urin",
            "version": "2.82",
            "inactive": False,
            "designation": [
                {"language": "en-US", "use": {"code": "LONG_COMMON_NAME"},
                 "value": "Fructose [Presence] in Urine"},
                {"language": "en-US", "use": {"code": "FullySpecifiedName"},
                 "value": "Fructose:PrThr:Pt:Urine:Ord:"},
                {"language": "de-DE", "use": {"code": "LONG_COMMON_NAME"},
                 "value": "Fructose [Nachweis] in Urin"},  # == display -> no extra row
                {"language": "de-DE", "use": {"code": "FullySpecifiedName"},
                 "value":
                     "Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:"},
            ],
        },
        {"code": "10-9", "display": "", "designation": []},          # no German label
        {"code": "1-8", "display": "Aciclovir", "inactive": True},   # deprecated
    ]

    rows = entries_to_rows(entries, "2.82")
    assert [(r["conceptDisplayType"], r["conceptDisplay"]) for r in rows] == [
        ("display", "Fructose [Nachweis] in Urin"),
    ]
    assert all(r["resourceUrl"] == "http://loinc.org" for r in rows)
    assert all(r["resourceVersion"] == "2.82" for r in rows)
    assert "Default:" in rows[0]["embeddingInput"]

    with_fsn = entries_to_rows(entries, "2.82", include_fsn=True)
    assert [(r["conceptDisplayType"], r["conceptDisplay"]) for r in with_fsn] == [
        ("display", "Fructose [Nachweis] in Urin"),
        ("synonym",
         "Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:"),
    ]
    assert "Synonym:" in with_fsn[1]["embeddingInput"]

    kept_inactive = entries_to_rows(entries, "2.82", skip_inactive=False)
    assert [r["conceptCode"] for r in kept_inactive] == ["32240-4", "1-8"]

    # the written CSV must be readable by the embedding stage's pandas contract
    import pandas as pd
    out = write_csv(with_fsn, tmp_path / "loinc.csv")
    df = pd.read_csv(out, sep="|", dtype=str)
    assert list(df["conceptCode"]) == ["32240-4", "32240-4"]
    assert list(df["embeddingInput"].str.contains("LOINC")) == [True, True]


def test_loinc_english_rows_are_loinc_en_with_the_english_template():
    """The English pull's display is the en-US LONG_COMMON_NAME; its rows are
    packaged as loinc-en, tagged "en" and rendered with the English sentence,
    and an English FSN is opt-in like the German one."""
    from lucene_index_builder.loinc_source import entries_to_rows

    entries = [{
        "code": "32240-4", "display": "Fructose [Presence] in Urine", "version": "2.82",
        "inactive": False,
        "designation": [
            {"language": "en-US", "use": {"code": "FullySpecifiedName"},
             "value": "Fructose:PrThr:Pt:Urine:Ord:"},
            {"language": "de-DE", "use": {"code": "FullySpecifiedName"},
             "value": "Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:"},
        ],
    }]
    rows = entries_to_rows(entries, "2.82", language="en")
    assert [(r["conceptDisplayType"], r["conceptDisplay"]) for r in rows] == [
        ("display", "Fructose [Presence] in Urine")]
    assert rows[0]["packageName"] == "loinc-en"
    assert rows[0]["conceptDisplayLanguage"] == "en"
    assert rows[0]["embeddingInput"].startswith(
        "The concept is part of the code system 'LOINC', a system for "
        "'laboratory tests and clinical observations'. Default: The concept ")
    with_fsn = entries_to_rows(entries, "2.82", language="en", include_fsn=True)
    assert [r["conceptDisplay"] for r in with_fsn] == [
        "Fructose [Presence] in Urine", "Fructose:PrThr:Pt:Urine:Ord:"]


def test_cli_passes_the_snapshot_and_variants_through(monkeypatch):
    """SNOMED and LOINC come from a published snapshot, so the CLI carries a
    --terminology-snapshot rather than terminology-server URLs, and --variants
    chooses which embedding inputs get their own vector field."""
    import sys
    import types

    captured: dict = {}

    class RecordingOrchestrator:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def run(self, **kwargs):
            captured["run"] = kwargs

    fake_registry = types.SimpleNamespace(
        GitLabConfig=types.SimpleNamespace(from_env=lambda: None),
        load_model_from_gitlab_with_ref=lambda **kw: (
            "/models/stub",
            types.SimpleNamespace(
                name=kw.get("model_name", "stub"),
                version=kw.get("version", "1.0.0"),
                project="semantic-search/model-registry-manifest",
                package_id=9953,
                sha256="ab" * 32,
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "gitlab_registry", fake_registry)
    monkeypatch.setitem(sys.modules, "dotenv",
                        types.SimpleNamespace(load_dotenv=lambda *a, **k: None))
    monkeypatch.setattr(main_module, "WorkflowOrchestrator", RecordingOrchestrator)

    monkeypatch.setattr(
        sys, "argv",
        ["lucene-index-builder", "--terminology-snapshot", "/snap"],
    )
    main_module.main()
    assert captured["run"]["terminology_snapshot"] == Path("/snap")
    # Default keeps the single-variant layout.
    assert captured["run"]["variants"] == ("templated",)
    # No terminology-server URL reaches the build any more -- expanding from one
    # lives in the snapshot publishing step, which mints the snapshot.
    assert not [k for k in captured["run"] if "base_url" in k]

    monkeypatch.setattr(
        sys, "argv",
        ["lucene-index-builder", "--terminology-snapshot", "/snap",
         "--variants", "templated", "bare"],
    )
    main_module.main()
    assert captured["run"]["variants"] == ("templated", "bare")


def test_metadata_records_every_terminology_and_its_version(orchestrator, tmp_path):
    """index-metadata.json names each terminology and its exact release, taken
    from the packageName/packageVersion the CSVs already carry."""
    orch, csv = orchestrator
    second = tmp_path / "loinc.csv"
    pd.DataFrame(
        {
            "packageName": ["loinc-de", "loinc-de"],
            "packageVersion": ["2.82", "2.82"],
            "conceptCode": ["1-8", "100-8"],
            "conceptDisplay": ["Aciclovir", "Cefoperazon"],
            "embeddingInput": [sentence("Aciclovir"), sentence("Cefoperazon")],
        }
    ).to_csv(second, sep="|", index=False)

    models = [model("sapbert", 9953)]
    orch.process_all_embeddings([csv, second], models)

    # termzilla-sourced: no upstream file, but still exactly pinned by the
    # digest of the CSV that was actually embedded
    loinc = orch.terminologies["loinc-de"]
    assert loinc["version"] == "2.82"
    assert loinc["rows"] == 2
    assert len(loinc["csv_sha256"]) == 64
    assert "input_file" not in loinc

    # FHIR-package-sourced: the exact tarball and its digest come along
    orch.input_dir = tmp_path / "input"
    orch.input_dir.mkdir()
    (orch.input_dir / "bfarm.terminologien.icd10gm-2026.0.0.tgz").write_bytes(b"pkg")
    pkg = tmp_path / "icd.csv"
    pd.DataFrame(
        {
            "packageName": ["bfarm.terminologien.icd10gm"],
            "packageVersion": ["2026.0.0"],
            "conceptCode": ["E11"],
            "conceptDisplay": ["Diabetes"],
            "embeddingInput": [sentence("Diabetes")],
        }
    ).to_csv(pkg, sep="|", index=False)
    orch.process_all_embeddings([pkg], models)

    entry = orch.terminologies["bfarm.terminologien.icd10gm"]
    assert entry["version"] == "2026.0.0"
    assert entry["input_file"] == "bfarm.terminologien.icd10gm-2026.0.0.tgz"
    assert entry["input_bytes"] == 3
    # sha256("pkg")
    assert entry["input_sha256"] == (
        "e0ce1a7f3f76d7bfda0ffdae6e0226aa63b3009c4c4a770c321876aecad0a6c1"
    )
    assert len(entry["csv_sha256"]) == 64


def test_snomed_expansion_pins_the_edition():
    """The is-a expansion must carry an explicit version, otherwise a build
    silently rides whatever edition the server happens to serve."""
    from lucene_index_builder.snomed_source import (
        SNOMED_DE_VERSION,
        fetch_concepts,
        version_uri,
    )

    assert version_uri("20260515") == (
        "http://snomed.info/sct/11000274103/version/20260515"
    )
    # a full URI passes through untouched (pin a different module outright)
    other = "http://snomed.info/sct/900000000000207008/version/20240101"
    assert version_uri(other) == other

    sent: dict = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"expansion": {"total": 0, "contains": []}}

    class FakeSession:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.update(json)
            return FakeResponse()

    import lucene_index_builder.snomed_source as mod

    original = mod.requests.Session
    mod.requests.Session = lambda: FakeSession()
    try:
        fetch_concepts("https://tx.example/fhir")
    finally:
        mod.requests.Session = original

    include = sent["parameter"][0]["resource"]["compose"]["include"][0]
    assert include["version"] == version_uri(SNOMED_DE_VERSION)
    assert include["system"] == "http://snomed.info/sct"


def test_concurrent_models_produce_the_same_columns_as_sequential(tmp_path, monkeypatch):
    """--embed-concurrency must be a scheduling change and nothing else.

    Two models embedding at once share the GPUs; they must not share anything else.
    The failure this guards against is not a crash -- it is embed_one() writing into
    the shared DataFrames from two threads, which pandas would not report and whose
    symptom is a column of vectors attached to the wrong rows. Comparing the whole
    written CSV against the sequential run catches that, and catches a dropped or
    duplicated column too.
    """
    monkeypatch.setattr(main_module, "EmbedderWrapper", StubEmbedder)
    csv = tmp_path / "pkg.csv"
    pd.DataFrame(
        {
            "conceptCode": ["E11", "J45", "I20"],
            "conceptDisplay": ["Diabetes mellitus Typ 2", "Asthma bronchiale",
                               "Angina pectoris"],
            "embeddingInput": [sentence("Diabetes mellitus Typ 2"),
                               sentence("Asthma bronchiale"),
                               sentence("Angina pectoris")],
        }
    ).to_csv(csv, sep="|", index=False)
    models = [model("sapbert", 9953), model("biolord", 11989), model("e5small", 12001)]

    written = {}
    for concurrency in (1, 3):
        orch = WorkflowOrchestrator(monorepo_root=tmp_path, gpu_count=0, cpu_count=1,
                                    embed_concurrency=concurrency)
        orch.python_embedded_csv_dir = tmp_path / f"embedded-{concurrency}"
        (out,) = orch.process_all_embeddings([csv], models,
                                             variants=("templated", "bare"))
        written[concurrency] = pd.read_csv(out, sep="|", dtype=str)
        # every (model x variant) field is described, whichever order they finished in
        assert sorted(orch.vector_field_info) == sorted(
            f"embedding.{m['name']}.{v}" for m in models for v in ("templated", "bare")
        )

    # the columns appear in the order the models finished, which concurrency does not fix
    pd.testing.assert_frame_equal(written[1], written[3][written[1].columns])


def test_counts_the_corpus_per_code_system(tmp_path):
    """The artifact states its own corpus: how many documents, and whose.

    The search-service reports the same list by counting it from the open Lucene
    reader, which is correct for a running service and useless to anything that
    is not one. The frontend's image is built on a runner with no route into the
    cluster, so the page describing the corpus had to fetch a fact that cannot
    change without a new index. Counted here, the artifact answers for itself.

    The rules that matter are asserted rather than the numbers: a row with no
    conceptDisplay is not a document (the indexer drops it), and the same
    CodeSystem split across two CSVs is one entry, not two.
    """
    from lucene_index_builder.main import _count_systems

    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    header = "resourceUrl|resourceVersion|conceptCode|conceptDisplay"
    (csv_dir / "a.csv").write_text(
        "\n".join(
            [
                header,
                "http://loinc.org|2.82|1|Glucose",
                "http://loinc.org|2.82|2|Natrium",
                # No display: the indexer drops it, so it is not a document.
                "http://loinc.org|2.82|3|",
            ]
        ),
        encoding="utf-8",
    )
    (csv_dir / "b.csv").write_text(
        "\n".join(
            [
                header,
                # The same system again, from a second CSV: one entry, summed.
                "http://loinc.org|2.82|4|Kalium",
                "http://fhir.de/CodeSystem/bfarm/ops|2026|5-511|Cholezystektomie",
            ]
        ),
        encoding="utf-8",
    )

    documents, systems = _count_systems(csv_dir)

    assert documents == 4
    assert systems == [
        {
            "system": "http://loinc.org",
            "version": "2.82",
            "canonical": "http://loinc.org|2.82",
            "documents": 3,
            "languages": {"de": 3},
        },
        {
            "system": "http://fhir.de/CodeSystem/bfarm/ops",
            "version": "2026",
            "canonical": "http://fhir.de/CodeSystem/bfarm/ops|2026",
            "documents": 1,
            "languages": {"de": 1},
        },
    ]


def test_a_display_spelled_like_a_missing_value_is_a_designation(tmp_path):
    """SNOMED CT's English edition has concepts called "None" and "N/A".

    pandas reads both as missing by default, and dropping missing displays
    dropped them: the index held 638,239 of the 638,241 English designations,
    with nothing to say so. Only an empty display is missing -- and only for the
    display: the other columns keep pandas' defaults, which the indexer has
    always read.
    """
    from lucene_index_builder.main import _count_systems, read_designations

    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    (csv_dir / "snomed-ct-en.csv").write_text(
        "\n".join(
            [
                "resourceUrl|resourceVersion|conceptCode|conceptDisplay|embeddingInput",
                "http://snomed.info/sct|20260515|260413007|None|NA",
                "http://snomed.info/sct|20260515|385432009|N/A|",
                "http://snomed.info/sct|20260515|1|",
            ]
        ),
        encoding="utf-8",
    )

    frame = read_designations(csv_dir / "snomed-ct-en.csv")
    assert list(frame["conceptDisplay"]) == ["None", "N/A"]
    assert frame["embeddingInput"].isna().all()
    assert _count_systems(csv_dir)[0] == 2


def test_counting_the_corpus_never_costs_a_built_index(tmp_path, capsys):
    """A directory it cannot read is a warning, not a lost build.

    Every index published before this change carries no corpus fields at all and
    every consumer already handles their absence, so the failure mode is a page
    that fetches the list as it used to -- which is worth strictly less than an
    index, and must never cost one.
    """
    from lucene_index_builder.main import _count_systems

    empty = tmp_path / "nothing"
    empty.mkdir()
    documents, systems = _count_systems(empty)
    assert (documents, systems) == (0, [])


def test_merge_settings_follow_the_cpus_and_zero_switches_them_off():
    """Merge workers scale with the CPUs the job got, the forced merge is opt-in; 0
    restores Lucene's own behaviour setting by setting."""
    from lucene_index_builder.main import FORCE_MERGE_SEGMENTS, _resolve_merge_settings

    assert FORCE_MERGE_SEGMENTS == 0
    assert _resolve_merge_settings(64, None, None, None) == (32, 64, 0)
    assert _resolve_merge_settings(1, None, None, None) == (1, 1, FORCE_MERGE_SEGMENTS)
    assert _resolve_merge_settings(64, 0, 0, 0) == (0, 0, 0)
    assert _resolve_merge_settings(32, 8, None, 4) == (8, 32, 4)


# -------------------------------------------------------------- orphanet source

ORPHA_XML = """<?xml version="1.0" encoding="UTF-8"?>
<JDBOR copyright="Orphanet (c) 2025">
  <DisorderList count="2">
    <Disorder id="1"><OrphaCode>166024</OrphaCode>
      <Name lang="en">Multiple epiphyseal dysplasia-macrocephaly syndrome</Name>
      <Totalstatus lang="en">Active</Totalstatus>
      <SynonymList count="2"><Synonym lang="en">MED, Al-Gazali type</Synonym>
        <Synonym lang="en">multiple epiphyseal dysplasia-macrocephaly syndrome</Synonym></SynonymList>
      <SummaryInformationList count="1"><SummaryInformation lang="en"><TextSectionList count="1">
        <TextSection lang="en"><TextSectionType><Name lang="en">Definition</Name></TextSectionType>
          <Contents>A dysplasia with &lt;i&gt;genu valgum&lt;/i&gt;.</Contents></TextSection>
      </TextSectionList></SummaryInformation></SummaryInformationList>
    </Disorder>
    <Disorder id="2"><OrphaCode>10</OrphaCode><Name lang="en">48,XXYY syndrome</Name>
      <Totalstatus lang="en">Inactive: obsolete</Totalstatus></Disorder>
  </DisorderList>
</JDBOR>"""


def test_orphanet_english_rows_mirror_the_german_package(tmp_path):
    """One display row per concept; synonyms (a case variant of the name
    dropped) and the definition, markup stripped, only in the sentence; retired
    concepts kept; the release year from the copyright line; read from the
    pack's zip as well as from the XML."""
    import zipfile
    from lucene_index_builder.orphanet_source import (
        entries_to_rows, generate_orphanet_en_csv, read_nomenclature)
    from lucene_index_builder.main import read_designations

    xml = tmp_path / "ORPHAnomenclature_en_2025.xml"
    xml.write_text(ORPHA_XML, encoding="utf-8")
    entries, year = read_nomenclature(xml)
    assert year == "2025" and [e["code"] for e in entries] == ["166024", "10"]
    rows = entries_to_rows(entries, year)
    assert [(r["conceptDisplay"], r["conceptDisplayType"], r["conceptDisplayLanguage"])
            for r in rows] == [
        ("Multiple epiphyseal dysplasia-macrocephaly syndrome", "display", "en"),
        ("48,XXYY syndrome", "display", "en")]
    assert {(r["resourceUrl"], r["resourceVersion"], r["packageName"]) for r in rows} == {
        ("http://www.orpha.net", "2025", "orphacodes-en")}
    assert rows[0]["embeddingInput"] == (
        "The concept is part of the code system 'ORPHAcodes', a system for "
        "'ORPHAcodes for identification / coding of rare diseases'. English: The concept "
        "'Multiple epiphyseal dysplasia-macrocephaly syndrome', also known as "
        "'MED, Al-Gazali type', is defined as 'A dysplasia with genu valgum.'.")
    assert rows[1]["embeddingInput"].endswith("English: The concept '48,XXYY syndrome'")

    pack = tmp_path / "Orphanet_Nomenclature_Pack_EN_2025.zip"
    with zipfile.ZipFile(pack, "w") as z:
        z.write(xml, "Orphanet_Nomenclature_Pack_EN/ORPHAnomenclature_en_2025.xml")
    out, year, n = generate_orphanet_en_csv(pack, tmp_path / "csv")
    assert (out.name, year, n) == ("orphacodes-en.csv", "2025", 2)
    assert len(read_designations(out)) == 2


# ------------------------------------------------------------ SNOMED titles only

def _snapshot_csv(path, rows):
    """A snapshot CSV in the snapshot's own dialect: |, every field quoted, CRLF."""
    import csv

    header = ["packageName", "packageVersion", "resourceType", "resourceUrl",
              "resourceVersion", "conceptCode", "conceptDisplay",
              "conceptDisplayLanguage", "conceptDisplayType", "embeddingInput"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="|", quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        writer.writerow(header)
        for code, display, kind in rows:
            writer.writerow(["snomed-ct-de", "20260515", "CodeSystem", "http://snomed.info/sct",
                             "20260515", code, display, "de", kind, sentence(display)])
    return path


def test_snomed_is_indexed_by_its_titles_and_the_rest_of_the_lines_are_the_snapshots(tmp_path):
    """One document per concept and language: the display. The synonym rows stay
    in the snapshot (they are the datasets' queries) and out of the index; the
    rows kept are the snapshot's lines byte for byte."""
    src = _snapshot_csv(tmp_path / "snomed-ct.csv", [
        ("1", "Herzinfarkt", "display"),
        ("1", "Myokardinfarkt", "synonym"),
        ("2", "Asthma", "display"),
        ("2", "Asthma bronchiale", "synonym"),
        ("2", "Bronchialasthma", "synonym"),
        ("3", "None", "display"),
    ])
    out = tmp_path / "out.csv"
    assert main_module.write_titles_only(src, out) == (3, 3)

    lines = src.read_bytes().split(b"\r\n")
    kept = [line for line in lines if b'"synonym"' not in line]
    assert out.read_bytes() == b"\r\n".join(kept)
    frame = main_module.read_designations(out)
    assert list(frame["conceptDisplay"]) == ["Herzinfarkt", "Asthma", "None"]


@pytest.mark.parametrize("rows, message", [
    ([("1", "A", "display"), ("1", "B", "fsn")], "expected display or synonym"),
    ([("1", "A", "display"), ("1", "B", "display")], "more than one display row"),
])
def test_titles_only_refuses_what_it_cannot_tell_apart(tmp_path, rows, message):
    src = _snapshot_csv(tmp_path / "snomed-ct.csv", rows)
    with pytest.raises(SystemExit, match=message):
        main_module.write_titles_only(src, tmp_path / "out.csv")


def test_the_snapshot_installs_snomed_as_titles_and_the_metadata_says_so(orchestrator, tmp_path):
    """The snapshot's other terminologies are copied as they are; SNOMED keeps its
    titles, and index-metadata.json records the snapshot's rows and the synonyms
    left out beside the rows indexed."""
    import hashlib
    import json

    orch, _ = orchestrator
    snap = tmp_path / "snap"
    snap.mkdir()
    _snapshot_csv(snap / "snomed-ct.csv", [
        ("1", "Herzinfarkt", "display"), ("1", "Myokardinfarkt", "synonym"),
        ("2", "Asthma", "display")])
    (snap / "loinc.csv").write_text('"conceptCode"\r\n"1-8"\r\n', encoding="utf-8")

    def info(name, rows):
        data = (snap / name).read_bytes()
        return {"file": name, "version": "v", "rows": rows,
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    manifest = {"version": "snap-1", "terminologies": {
        "snomed-ct-de": info("snomed-ct.csv", 3), "loinc-de": info("loinc.csv", 1)}}
    (snap / "snapshot.json").write_text(json.dumps(manifest), encoding="utf-8")
    orch.java_generated_csv_dir = tmp_path / "csv"
    orch.terminology_snapshot_info = orch._install_terminology_snapshot(snap)

    assert (orch.java_generated_csv_dir / "loinc.csv").read_bytes() == (snap / "loinc.csv").read_bytes()
    installed = orch.java_generated_csv_dir / "snomed-ct.csv"
    assert list(main_module.read_designations(installed)["conceptDisplay"]) == ["Herzinfarkt", "Asthma"]

    orch.process_all_embeddings([installed], [model("sapbert", 9953)])
    entry = orch.terminologies["snomed-ct-de"]
    assert entry["rows"] == 2
    assert entry["designations"] == "titles"
    assert entry["snapshot_rows"] == 3
    assert entry["synonyms_dropped"] == 1
    assert entry["input_sha256"] == manifest["terminologies"]["snomed-ct-de"]["sha256"]
