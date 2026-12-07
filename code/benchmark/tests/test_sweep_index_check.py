"""The sweep's index-compatibility gate.

A dataset is built from one snapshot of a terminology; the deployed index is
built from another. Run one against the other and nothing errors — the queries
are answered, the metrics come out, and they are lower than they should be
because codes the dataset grades are not in the index. The number looks like a
retrieval result. It is a version mismatch.

So the sweep checks before it spends an hour of GPU, and records what it found
next to the numbers. These tests pin the three outcomes that matter: it stops,
it can be overridden but never silently, and the manifest carries enough for
someone downstream to reach the same conclusion without rerunning anything.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from retrieval_benchmark.eval.compatibility import IncompatibleIndex

SWEEP = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"


def _sweep_module():
    spec = importlib.util.spec_from_file_location("sweep_under_test", SWEEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Args:
    def __init__(self, **kw):
        self.index_url = kw.get("index_url", "http://search-service:8080")
        self.allow_version_mismatch = kw.get("allow_version_mismatch", False)


def _dataset(tmp_path: Path, name: str, version: str | None) -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "corpus.jsonl").write_text("")
    if version is not None:
        (d / "dataset-metadata.json").write_text(json.dumps({"terminology_version": version}))
    return d


ICD10GM = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"


def _index(version: str) -> dict:
    return {
        "build_timestamp": "2026-08-26T15:46:13Z",
        "builder": {"commit": "6362f22f62384612b351a818cf6d692a9754f908"},
        "core_lib": {"commit": "855e9fceeeae8288c40b7f0d8b31b57c904fb02e"},
        "systems": [{"system": ICD10GM, "version": version, "documents": 17177}],
        "documents": 300176,
    }


def test_a_matching_index_passes_and_is_recorded(tmp_path, monkeypatch):
    sweep = _sweep_module()
    monkeypatch.setattr(sweep, "_fetch_index", lambda url: _index("2026"))
    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]

    index_info, records = sweep._check_index(Args(), dirs)

    assert records["icd10gm-de"]["compatible"] is True
    assert records["icd10gm-de"]["overridden"] is False
    # The versions on both sides, so the record can be re-read later without
    # the index still being up to ask.
    assert records["icd10gm-de"]["dataset_version"] == "2026"
    assert records["icd10gm-de"]["index_versions"] == ["2026"]
    assert index_info["builder"]["commit"].startswith("6362f22f")


def test_a_different_terminology_version_stops_the_sweep(tmp_path, monkeypatch):
    # Before the GPU time, not after: found here it costs a minute.
    sweep = _sweep_module()
    monkeypatch.setattr(sweep, "_fetch_index", lambda url: _index("2025"))
    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]

    with pytest.raises(IncompatibleIndex) as excinfo:
        sweep._check_index(Args(), dirs)
    assert "2026" in str(excinfo.value)
    assert "2025" in str(excinfo.value)


def test_an_override_proceeds_but_is_written_down(tmp_path, monkeypatch):
    # The override exists for a deliberate cross-version comparison. What it
    # must never do is produce a run indistinguishable from a matched one.
    sweep = _sweep_module()
    monkeypatch.setattr(sweep, "_fetch_index", lambda url: _index("2025"))
    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]

    _, records = sweep._check_index(Args(allow_version_mismatch=True), dirs)

    assert records["icd10gm-de"]["compatible"] is False
    assert records["icd10gm-de"]["overridden"] is True


def test_an_unreachable_service_is_a_problem_not_a_pass(tmp_path, monkeypatch):
    # The dangerous default. "We could not check" and "it matched" are
    # different facts, and only one of them justifies publishing a number.
    sweep = _sweep_module()
    monkeypatch.setattr(sweep, "_fetch_index", lambda url: None)
    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]

    with pytest.raises(IncompatibleIndex):
        sweep._check_index(Args(), dirs)


def test_a_dataset_that_does_not_state_its_version_cannot_prove_a_match(
    tmp_path, monkeypatch
):
    sweep = _sweep_module()
    monkeypatch.setattr(sweep, "_fetch_index", lambda url: _index("2026"))
    dirs = [_dataset(tmp_path, "icd10gm-de", None)]

    with pytest.raises(IncompatibleIndex) as excinfo:
        sweep._check_index(Args(), dirs)
    assert "does not record" in str(excinfo.value)


def test_without_an_index_url_the_sweep_runs_and_claims_nothing(tmp_path, monkeypatch):
    # An in-process run against local corpora is a legitimate thing to do; it
    # simply cannot claim to describe a deployment, and the empty record is how
    # a reader downstream can tell.
    sweep = _sweep_module()
    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]

    index_info, records = sweep._check_index(Args(index_url=None), dirs)

    assert index_info is None
    assert records == {}


def test_the_manifest_carries_the_index_identity(tmp_path, monkeypatch):
    # What the frontend compares against a live deployment. Recorded in the
    # run, so the comparison does not depend on the index still being up.
    sweep = _sweep_module()

    class ManifestArgs(Args):
        def __init__(self):
            super().__init__()
            self.models = []
            self.no_bm25 = True
            self.batch_size = 256
            self.device = "cpu"
            self.no_cache = True
            self.cache_dir = ".cache"
            self.sample_queries = None
            self.encode_block_size = None
            self.out = tmp_path / "results.jsonl"
            self.manifest = tmp_path / "manifest.json"

    dirs = [_dataset(tmp_path, "icd10gm-de", "2026")]
    sweep._write_manifest(
        ManifestArgs(),
        dirs,
        [],
        sweep.PhaseTimer(),
        _index("2026"),
        {"icd10gm-de": {"compatible": True, "overridden": False}},
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["index"]["builder"]["commit"].startswith("6362f22f")
    assert manifest["index"]["core_lib"]["commit"].startswith("855e9fce")
    assert manifest["index"]["systems"] == [{"system": ICD10GM, "version": "2026"}]
    assert manifest["compatibility"]["icd10gm-de"]["compatible"] is True
