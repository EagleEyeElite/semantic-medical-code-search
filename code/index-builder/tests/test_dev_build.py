"""The local loop's builds: part of the corpus, an editable core-lib, no tarball."""

from __future__ import annotations

from pathlib import Path

import pytest

import lucene_index_builder.main as main_module
from lucene_index_builder.main import WorkflowOrchestrator, _terminology_key

CSVS = ["bfarm.terminologien.icd10gm-2026.0.0.csv", "bfarm.terminologien.ops-2026.0.0.csv",
        "bfarm.terminologien.orphacodes-2025.0.0.csv", "loinc.csv", "snomed-ct.csv",
        "snomed-ct-en.csv"]


def test_terminology_keys() -> None:
    assert [_terminology_key(Path(n)) for n in CSVS] == [
        "icd10gm", "ops", "orphacodes", "loinc", "snomed-ct", "snomed-ct-en"]


@pytest.fixture
def orchestrator(tmp_path: Path) -> WorkflowOrchestrator:
    o = WorkflowOrchestrator(monorepo_root=tmp_path, gpu_count=1, cpu_count=1)
    o.java_generated_csv_dir = tmp_path / "java"
    o.java_generated_csv_dir.mkdir()
    for name in CSVS:
        (o.java_generated_csv_dir / name).write_text("x\n")
    o.snomed_edition, o.loinc_version = "20250101", "2.80"
    return o


def test_every_terminology_by_default(orchestrator: WorkflowOrchestrator) -> None:
    assert [f.name for f in orchestrator.find_all_java_generated_csvs()] == sorted(CSVS)
    assert orchestrator.snomed_edition == "20250101"


def test_skip_snomed(orchestrator: WorkflowOrchestrator) -> None:
    orchestrator.skip_terminologies = ("snomed-ct", "snomed-ct-en")
    names = [f.name for f in orchestrator.find_all_java_generated_csvs()]
    assert not {"snomed-ct.csv", "snomed-ct-en.csv"} & set(names) and len(names) == 4
    # The metadata must not claim a SNOMED edition the index does not contain.
    assert orchestrator.snomed_edition is None and orchestrator.loinc_version == "2.80"


def test_skip_german_snomed_keeps_the_edition_of_the_english(
        orchestrator: WorkflowOrchestrator) -> None:
    # Both languages' CSVs come out of one edition; the index still holds it.
    orchestrator.skip_terminologies = ("snomed-ct",)
    names = [f.name for f in orchestrator.find_all_java_generated_csvs()]
    assert "snomed-ct-en.csv" in names and "snomed-ct.csv" not in names
    assert orchestrator.snomed_edition == "20250101"


def test_only(orchestrator: WorkflowOrchestrator) -> None:
    orchestrator.only_terminologies = ("ops", "icd10gm")
    assert [f.name for f in orchestrator.find_all_java_generated_csvs()] == CSVS[:2]
    assert orchestrator.snomed_edition is None and orchestrator.loinc_version is None


def test_an_unknown_name_stops_the_build(orchestrator: WorkflowOrchestrator) -> None:
    orchestrator.skip_terminologies = ("snomed",)
    with pytest.raises(SystemExit, match="snomed-ct"):
        orchestrator.find_all_java_generated_csvs()


def test_an_editable_core_lib_is_a_dev_build_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import semsearch_embedding

    info = {"version": "0.2.6", "commit": "abc+dirty.0123456789ab", "editable": True}
    monkeypatch.setattr(semsearch_embedding, "core_lib_info", lambda: dict(info))
    monkeypatch.setattr(main_module, "_DEV_METADATA", False)
    with pytest.raises(SystemExit, match="editable"):
        main_module._require_core_lib_info()
    monkeypatch.setattr(main_module, "_DEV_METADATA", True)
    assert main_module._require_core_lib_info() == {**info, "dev_build": True}
