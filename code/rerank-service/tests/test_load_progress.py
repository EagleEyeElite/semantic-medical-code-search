"""Load progress is counted, never estimated: bytes received from the
registry, and bytes of a safetensors file a process has actually read --
measured here on this process reading a real file through a mapping."""

import json
import mmap
import os
import struct

import pytest

from rerank import load_progress
from rerank.load_progress import (
    DOWNLOADING,
    PLACING,
    READING,
    STARTING,
    WAITING,
    Downloaded,
    NotSafetensors,
    WeightsRead,
)

pytestmark = pytest.mark.real_weights


@pytest.fixture(autouse=True)
def every_call_reads(monkeypatch):
    """The tests read the mapping between calls in the same instant; the
    reuse of a fresh figure is tested on its own below."""
    monkeypatch.setattr(load_progress, "FRESH_SECONDS", 0)


def write_safetensors(path, n_bytes):
    header = json.dumps({
        "w": {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]},
        "__metadata__": {"format": "pt"},
    }).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)
        fh.write(os.urandom(n_bytes))


def test_the_total_is_the_tensors_bytes_from_the_header(tmp_path):
    write_safetensors(tmp_path / "model.safetensors", 3 * 4096)
    (tmp_path / "config.json").write_text("{}")
    assert WeightsRead(tmp_path, lambda: []).total_bytes == 3 * 4096


def test_reading_the_mapping_is_what_moves_the_count_then_release_means_placing(tmp_path):
    size = 64 * 4096
    file = tmp_path / "model.safetensors"
    write_safetensors(file, size)
    probe = WeightsRead(tmp_path, lambda: [os.getpid()])
    assert probe.measure() == {"phase": STARTING, "done_bytes": 0, "total_bytes": size}

    with open(file, "rb") as fh:
        mapped = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        sum(mapped[i] for i in range(0, size // 2, 4096))  # touch the first half
        half = probe.measure()
        assert half["phase"] == READING
        assert size // 2 <= half["done_bytes"] <= size
        sum(mapped[i] for i in range(0, len(mapped), 4096))  # and the rest
        assert probe.measure()["done_bytes"] >= half["done_bytes"], "never backwards"
        mapped.close()

    placed = probe.measure()
    assert placed["phase"] == PLACING, "the mapping released after being read"
    assert placed["done_bytes"] == size, "released means every byte was read"


def test_a_model_without_safetensors_is_refused(tmp_path):
    """One format, one measurement: a pickled checkpoint is not loaded
    without a figure, it is not loaded."""
    (tmp_path / "pytorch_model.bin").write_bytes(b"x" * 100)
    with pytest.raises(NotSafetensors, match="re-upload"):
        WeightsRead(tmp_path, lambda: [os.getpid()])


def test_an_unreadable_header_counts_nothing_rather_than_failing_the_load(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\x01")
    assert WeightsRead(tmp_path, lambda: [os.getpid()]).total_bytes == 0


def test_a_gone_process_reads_nothing():
    assert load_progress._mapped_bytes(2**22 + 12345, {"/x"}) == 0


def test_downloads_side_by_side_are_summed():
    received = Downloaded()
    assert received.measure() is None, "nothing listed yet"
    a, b = received.part(), received.part()
    a(10, 100)
    b(5, 50)
    assert received.measure() == {"phase": DOWNLOADING, "done_bytes": 15, "total_bytes": 150}
    single = Downloaded()
    single(7, 9)
    assert single.measure() == {"phase": DOWNLOADING, "done_bytes": 7, "total_bytes": 9}


def test_a_fresh_figure_is_shared_rather_than_read_again(tmp_path, monkeypatch):
    """/healthz, /events and the push each ask; a loading CUDA process's
    smaps is read once per FRESH_SECONDS for all of them."""
    monkeypatch.setattr(load_progress, "FRESH_SECONDS", 60)
    write_safetensors(tmp_path / "model.safetensors", 4096)
    reads = []
    monkeypatch.setattr(load_progress, "_mapped_bytes", lambda pid, files: reads.append(pid) or 0)
    probe = WeightsRead(tmp_path, lambda: [os.getpid()])
    first = probe.measure()
    assert probe.measure() == first
    assert reads == [os.getpid()]


def test_before_the_first_byte_the_figure_is_there_and_says_why_it_is_at_zero(tmp_path, monkeypatch):
    """Waiting for the load before it, then the loader coming up: the same
    figure at 0 of the same total, so the bar never starts over when the
    read begins (Conrad, 2026-10-20)."""
    monkeypatch.setattr(load_progress, "FRESH_SECONDS", 0)
    write_safetensors(tmp_path / "model.safetensors", 4096)
    pids: list[int] = []
    probe = WeightsRead(tmp_path, lambda: pids)
    probe.waiting = True
    assert probe.measure() == {"phase": WAITING, "done_bytes": 0, "total_bytes": 4096}
    probe.waiting = False
    assert probe.measure() == {"phase": STARTING, "done_bytes": 0, "total_bytes": 4096}
    pids.append(os.getpid())
    monkeypatch.setattr(load_progress, "_mapped_bytes", lambda pid, files: 1024)
    assert probe.measure() == {"phase": READING, "done_bytes": 1024, "total_bytes": 4096}
