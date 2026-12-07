"""What a model takes on a card, known before it loads (src/rerank/footprints.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rerank import footprints  # noqa: E402

GiB = 1024**3


def test_declared_is_the_operators_gib_per_model(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL_MEMORY", "FremyCompany-BioLORD-2023-M=1.3, other=2.5,broken=x")
    assert footprints.declared("FremyCompany-BioLORD-2023-M") == int(1.3 * GiB)
    assert footprints.declared("other") == int(2.5 * GiB)
    assert footprints.declared("broken") is None
    assert footprints.declared("absent") is None
    monkeypatch.delenv("EMBED_MODEL_MEMORY")
    assert footprints.declared("other") is None


def test_a_measured_footprint_is_remembered_for_the_next_job(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_FOOTPRINT_DIR", str(tmp_path))
    monkeypatch.setattr(footprints, "_core_lib_commit", lambda: "abc123")
    assert footprints.remembered("m", "1.0.0") is None
    footprints.remember("m", "1.0.0", 2 * GiB, 3.1)
    assert footprints.remembered("m", "1.0.0") == 2 * GiB
    rec = json.loads((tmp_path / "m@1.0.0.json").read_text())
    assert rec["core_lib"] == "abc123" and rec["load_seconds"] == 3.1
    # A different core-lib may hold the model differently: not reused.
    monkeypatch.setattr(footprints, "_core_lib_commit", lambda: "def456")
    assert footprints.remembered("m", "1.0.0") is None


def test_a_footprint_that_cannot_be_written_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_FOOTPRINT_DIR", str(tmp_path / "file-not-dir"))
    (tmp_path / "file-not-dir").write_text("x")
    footprints.remember("m", "1.0.0", GiB)  # logs, does not raise
