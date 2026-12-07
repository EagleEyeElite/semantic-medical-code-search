"""The record that makes a published number worth keeping.

Its job is to answer "what produced this?" years later, so these check the two
things that matter: that the facts which actually move a metric are present,
and that facts which do NOT apply are absent rather than null. A null reads as
"unknown"; absence reads as "does not apply", and for an in-process run that
never touched core-lib the difference is the whole point.
"""

import json


from retrieval_benchmark.provenance import (
    SCHEMA,
    PhaseTimer,
    _dirty_files,
    dataset_provenance,
    environment_provenance,
    git_provenance,
    machine_provenance,
    run_provenance,
)


def test_git_reports_the_commit_and_whether_the_tree_was_clean():
    """A result from an edited tree is not reproducible from any commit, and a
    record that omitted that would make it look as though it were."""
    g = git_provenance()
    assert g["available"], "not a git checkout"
    assert len(g["commit"]) == 40
    assert g["short"] == g["commit"][:8]
    assert isinstance(g["dirty"], bool)


def test_dirty_file_paths_survive_the_porcelain_format():
    """A real bug, caught by reading the first manifest this produced.

    `git status --porcelain` pads its two-character status field with spaces,
    so an unstaged modification reads " M path". Stripping the command output
    removes that leading space from the FIRST LINE ONLY, after which a fixed
    offset cuts one character off one filename — "scripts/sweep.py" became
    "cripts/sweep.py", in every manifest, silently.
    """
    status = (
        " M scripts/sweep.py\n"
        "?? src/retrieval_benchmark/provenance.py\n"
        "M  staged.py\n"
        "R  old/name.py -> new/name.py\n"
    )
    assert _dirty_files(status) == [
        "new/name.py",       # a rename records the name that now exists
        "scripts/sweep.py",  # the leading-space case that was broken
        "src/retrieval_benchmark/provenance.py",
        "staged.py",
    ]


def test_a_clean_tree_reports_no_files():
    assert _dirty_files("") is None
    assert _dirty_files(None) is None


def test_environment_hashes_the_lockfile_and_names_the_decisive_packages():
    """uv.lock's hash covers the whole dependency set; the four named packages
    are the ones worth reading without unpacking it."""
    e = environment_provenance()
    assert e["python"]
    # Either a real hash or an honest None — never a placeholder.
    assert e["uv_lock_sha256"] is None or len(e["uv_lock_sha256"]) == 64
    for pkg in ("torch", "sentence-transformers", "beir", "numpy"):
        assert pkg in e["packages"]


def test_machine_records_the_device_count():
    """Multi-device encoding is worth ~4e-4 on MRR@10 — small, real, and
    invisible without this."""
    m = machine_provenance()
    assert m["host"]
    assert isinstance(m["gpu_count"], int)
    assert len(m["gpus"]) == m["gpu_count"]
    for gpu in m["gpus"]:
        assert gpu["name"]
        assert gpu["total_memory_gib"] > 0


def test_dataset_reads_the_builder_s_own_stats(tmp_path):
    d = tmp_path / "icd10gm-de"
    d.mkdir()
    (d / "stats.json").write_text(json.dumps({
        "corpus": 16905,
        "primary_split": "lookup",
        "queries": {"lookup": 86888, "synonym": 8993},
    }))
    rec = dataset_provenance(d)
    assert rec["name"] == "icd10gm-de"
    assert rec["corpus_documents"] == 16905
    assert rec["queries"]["synonym"] == 8993
    # No published artifact behind it, and that is itself worth recording: a
    # locally built dataset is not comparable with a published one.
    assert rec["artifact"] is None
    assert rec["built_locally"] is True


def test_a_published_dataset_carries_its_artifact_metadata(tmp_path):
    d = tmp_path / "icd10gm-de"
    d.mkdir()
    (d / "stats.json").write_text(json.dumps({"corpus": 16905}))
    (d / "dataset-metadata.json").write_text(json.dumps({
        "version": "2026.08.31-abc12345",
        "code_system": "http://fhir.de/CodeSystem/bfarm/icd-10-gm",
        "terminology_version": "2026",
    }))
    rec = dataset_provenance(d)
    assert rec["artifact"]["terminology_version"] == "2026"
    assert "built_locally" not in rec


def test_a_dataset_with_no_stats_still_records_its_name(tmp_path):
    d = tmp_path / "empty-de"
    d.mkdir()
    rec = dataset_provenance(d)
    assert rec["name"] == "empty-de"
    assert "corpus_documents" not in rec


def test_an_in_process_run_claims_no_service_facts():
    """The lie this avoids: an in-process dense run loads a sentence-transformer
    and scores a local corpus. It never touches core-lib, the search-service or
    the reranker, so those keys must be ABSENT — not null, which would read as
    "unknown" rather than "does not apply"."""
    rec = run_provenance(execution="in-process")
    assert rec["execution"] == "in-process"
    assert rec["schema"] == SCHEMA
    for absent in ("index", "search_service", "core_lib", "rerank"):
        assert absent not in rec


def test_a_service_backed_run_carries_what_the_service_reported():
    rec = run_provenance(
        execution="search-service",
        extra={
            "search_service": {"base_url": "https://…", "pipeline": "biolord_bare"},
            "index": {"builder": {"commit": "6362f22f"}, "core_lib": {"commit": "855e9fce"}},
        },
    )
    assert rec["execution"] == "search-service"
    assert rec["index"]["core_lib"]["commit"] == "855e9fce"
    assert rec["search_service"]["pipeline"] == "biolord_bare"


def test_the_whole_record_is_json_safe():
    """It is written to a file and read back by a frontend; anything that does
    not serialise is a bug that only shows up at publish time."""
    json.dumps(run_provenance())


def test_phase_timer_reports_named_checkpoints():
    """The index builder learned that where the time goes is not where anyone
    expects. The benchmark gets the same visibility for the same reason."""
    t = PhaseTimer()
    t.start("load corpus")
    t.end("load corpus")
    t.start("encode")
    t.end("encode")

    rec = t.record()
    assert [p["phase"] for p in rec["phases"]] == ["load corpus", "encode"]
    assert all(p["seconds"] >= 0 for p in rec["phases"])
    assert rec["wall_seconds"] >= 0


def test_phase_timer_ignores_an_end_without_a_start():
    """Instrumentation must not be able to crash a run that produced good
    numbers."""
    t = PhaseTimer()
    t.end("never started")
    assert t.record()["phases"] == []
