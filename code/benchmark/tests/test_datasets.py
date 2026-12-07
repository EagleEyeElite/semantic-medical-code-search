"""Datasets as versioned instruments.

A dataset decides what every metric MEANS — rebuild it from a newer terminology
and the same model scores differently, not because retrieval changed but
because the question did. These pin the identity that makes two results
comparable, and the honesty that keeps an unverifiable one from looking
verified.
"""

import json

from retrieval_benchmark.datasets import (
    DATASET_CODE_SYSTEMS,
    content_digest,
    identify,
    pinned_datasets_version,
    published_problems,
    read_metadata,
    terminology_version_of,
    write_metadata,
)


def build(tmp_path, name="icd10gm-de", *, corpus="a\nb\n", qrels="q1\t d1\t1\n"):
    d = tmp_path / name
    (d / "qrels").mkdir(parents=True)
    (d / "corpus.jsonl").write_text(corpus)
    (d / "queries.jsonl").write_text('{"_id":"q1","text":"x"}\n')
    (d / "stats.json").write_text(json.dumps({"corpus": 16905}))
    (d / "qrels" / "lookup.tsv").write_text(qrels)
    return d


def test_identity_names_the_system_it_grades_against(tmp_path):
    ident = identify(build(tmp_path))
    assert ident.name == "icd10gm-de"
    assert ident.code_system == DATASET_CODE_SYSTEMS["icd10gm-de"]
    assert ident.corpus_documents == 16905
    assert len(ident.content_sha256) == 64


def test_the_same_content_digests_the_same(tmp_path):
    a = content_digest(build(tmp_path / "a"))
    b = content_digest(build(tmp_path / "b"))
    assert a == b


def test_changed_corpus_changes_the_digest(tmp_path):
    a = content_digest(build(tmp_path / "a"))
    b = content_digest(build(tmp_path / "b", corpus="a\nb\nc\n"))
    assert a != b


def test_changed_qrels_changes_the_digest(tmp_path):
    """The qrels are the answer key — a change there changes every metric, and
    is exactly the kind of change that must not slip past unnoticed."""
    a = content_digest(build(tmp_path / "a"))
    b = content_digest(build(tmp_path / "b", qrels="q1\t d1\t2\n"))
    assert a != b


def test_metadata_travels_with_the_data(tmp_path):
    """Written into the folder, so a dataset unpacked somewhere else still says
    what it is."""
    d = build(tmp_path)
    meta = write_metadata(d, version="2026.08.31-abc12345", terminology_version="2026")

    assert meta["version"] == "2026.08.31-abc12345"
    assert meta["terminology_version"] == "2026"
    on_disk = read_metadata(d)
    assert on_disk == meta
    assert terminology_version_of(d) == "2026"


def test_a_locally_built_dataset_states_nothing_rather_than_guessing(tmp_path):
    """"We could not check" and "it matched" are different facts, and only one
    of them justifies publishing a number."""
    d = build(tmp_path)
    assert read_metadata(d) is None
    assert terminology_version_of(d) is None


def test_republishing_does_not_silently_relabel_a_terminology(tmp_path):
    """A dataset already stamped with 2026 must not become 2025 because someone
    passed the wrong argument to a second publish."""
    d = build(tmp_path)
    write_metadata(d, version="v1", terminology_version="2026")
    again = write_metadata(d, version="v2")  # no terminology_version given
    assert again["terminology_version"] == "2026"
    assert again["version"] == "v2"


def test_an_unknown_dataset_has_no_code_system(tmp_path):
    """Not an error — but it cannot be matched against an index, and the
    compatibility check reports that rather than passing it."""
    ident = identify(build(tmp_path, name="something-new"))
    assert ident.code_system is None


def test_metadata_is_json_safe(tmp_path):
    d = build(tmp_path)
    json.dumps(write_metadata(d, version="v1", terminology_version="2026"))


# ---------------------------------------------------------------- terminology version


def test_reads_the_version_the_claml_file_states():
    """The source file says what it is; nobody should have to retype it.

    Every dataset in this repository was published with `terminology_version:
    null`, which made every benchmark run against them unpublishable — the
    compatibility check cannot prove a null describes the deployed index. The
    cause was that stating it was a separate, optional, hand-typed step.
    """
    from retrieval_benchmark.sources.claml import terminology_version

    assert terminology_version("fixtures/sample_icd10gm_claml.xml") == "2025"


def test_a_file_without_a_title_is_unstated_not_guessed(tmp_path):
    claml = tmp_path / "no-title.xml"
    claml.write_text(
        '<?xml version="1.0"?><ClaML version="2.0.0">'
        '<Class kind="category" code="A00"/></ClaML>',
        encoding="utf-8",
    )
    from retrieval_benchmark.sources.claml import terminology_version

    # None, not "" and not a guess: "we could not read it" and "it matched" are
    # different facts and only one of them justifies publishing a number.
    assert terminology_version(claml) is None


def test_the_built_version_reaches_the_published_identity(tmp_path):
    """What the builder recorded is what publishing states, with no flag."""
    from retrieval_benchmark.datasets import record_terminology_version, write_metadata

    dataset = tmp_path / "icd10gm-de"
    dataset.mkdir()
    (dataset / "corpus.jsonl").write_text('{"_id":"A00","text":"x"}\n', encoding="utf-8")
    (dataset / "stats.json").write_text('{"corpus": 1}', encoding="utf-8")

    record_terminology_version(dataset, "2026")
    meta = write_metadata(dataset, version="2026.09.02-test")

    assert meta["terminology_version"] == "2026"
    # and it stayed beside the counts, where it is a fact about the build
    assert json.loads((dataset / "stats.json").read_text())["corpus"] == 1


def test_an_explicit_version_still_wins(tmp_path):
    """Precedence: an argument beats what the builder read.

    Rebuilding is not always possible, so the flag has to remain able to correct
    a stamp — but it is no longer the only way to get one.
    """
    from retrieval_benchmark.datasets import record_terminology_version, write_metadata

    dataset = tmp_path / "ops-de"
    dataset.mkdir()
    (dataset / "corpus.jsonl").write_text('{"_id":"5-01","text":"x"}\n', encoding="utf-8")
    record_terminology_version(dataset, "2025")

    meta = write_metadata(dataset, version="v", terminology_version="2026")
    assert meta["terminology_version"] == "2026"


# -------------------------------------------------- proving a terminology version


def test_the_version_a_builder_recorded_satisfies_the_compatibility_check(tmp_path):
    """The gate must see what the builder wrote, not only what publishing wrote.

    `terminology_version_of` used to read `dataset-metadata.json` alone, so a
    dataset that stated its version perfectly well — because the builder had
    read it out of the source terminology — still failed the compatibility check
    until someone published it. Two resolution orders for one fact is one too
    many.
    """
    from retrieval_benchmark.datasets import (
        record_terminology_version,
        terminology_version_of,
    )

    dataset = tmp_path / "icd10gm-de"
    dataset.mkdir()
    (dataset / "stats.json").write_text('{"corpus": 3}', encoding="utf-8")
    assert terminology_version_of(dataset) is None

    record_terminology_version(dataset, "2026")
    assert terminology_version_of(dataset) == "2026"


def test_a_published_identity_still_outranks_the_build_record(tmp_path):
    from retrieval_benchmark.datasets import (
        record_terminology_version,
        terminology_version_of,
        write_metadata,
    )

    dataset = tmp_path / "ops-de"
    dataset.mkdir()
    (dataset / "corpus.jsonl").write_text('{"_id":"5-01","text":"x"}\n', encoding="utf-8")
    record_terminology_version(dataset, "2025")
    write_metadata(dataset, version="v", terminology_version="2026")

    # The published identity is the authority once it exists: re-publishing must
    # not be able to silently relabel a dataset from what the builder guessed.
    assert terminology_version_of(dataset) == "2026"


def test_whitespace_is_the_only_difference_the_proof_forgives():
    """The ClaML export and the FHIR rendering differ on non-breaking spaces.

    178 of ICD-10-GM 2026's 16,905 titles differ that way and no other way
    ("Lipodem, Stadium I" against "Lipodem, Stadium I"). That is one release
    encoded twice, not two releases — but it is the ONLY licence the proof
    takes, because every other difference is a difference in content.
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "verify_terminology", Path("scripts/verify-terminology.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.normalise("Lipödem, Stadium I") == module.normalise("Lipödem, Stadium I")
    assert module.normalise("  a   b  ") == "a b"
    # and it does not forgive an actual edit
    assert module.normalise("Cholera") != module.normalise("Cholera, o.n.A.")


def publish(d, version):
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"version": version, "name": d.name, "content_sha256": content_digest(d)}))
    return d


def test_the_pinned_published_dataset_passes(tmp_path):
    assert published_problems(publish(build(tmp_path), "2026.10.25-x"), "2026.10.25-x") == []


def test_a_dataset_of_another_version_is_refused(tmp_path):
    """The stale loinc-de of 2026-10-26: published, just not at the pin."""
    d = publish(build(tmp_path, "loinc-de"), "2026.09.21-c011abc7")
    (problem,) = published_problems(d, "2026.10.25-53e9e7d0")
    assert "2026.09.21-c011abc7" in problem and "2026.10.25-53e9e7d0" in problem


def test_files_changed_after_publishing_are_refused(tmp_path):
    d = publish(build(tmp_path), "v1")
    (d / "queries.jsonl").write_text('{"_id":"q1","text":"other"}\n')
    (problem,) = published_problems(d, "v1")
    assert "content_sha256" in problem


def test_a_local_build_is_not_refused(tmp_path):
    assert published_problems(build(tmp_path), "v1") == []


def test_the_pin_is_the_first_line_that_is_not_a_comment(tmp_path):
    (tmp_path / "datasets.version").write_text("# history\n\n2026.10.25-53e9e7d0\n# more\n")
    assert pinned_datasets_version(tmp_path) == "2026.10.25-53e9e7d0"
    assert pinned_datasets_version() == pinned_datasets_version(
        __import__("pathlib").Path(__file__).resolve().parents[1])
