"""NVML sampling degrades to "not available", never to an exception."""

from rerank import gpus


def test_without_nvml_the_snapshot_says_so(monkeypatch):
    monkeypatch.setattr(gpus, "pynvml", None)
    monkeypatch.setattr(gpus, "_initialised", None)
    snap = gpus.snapshot()
    assert snap["available"] is False
    assert snap["gpus"] == []
    assert "NVML" in snap["reason"]
    assert gpus.free_bytes_by_cuda_index() == {}


def test_visible_devices_parsing(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert gpus.visible_devices() is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3, 5")
    assert gpus.visible_devices() == ["3", "5"]
    assert gpus._matches("3", 3, "GPU-abc") and not gpus._matches("3", 4, "GPU-abc")
    assert gpus._matches("GPU-abc", 7, "GPU-abcdef-0123")


def test_process_memory_is_none_without_nvml(monkeypatch):
    from rerank import gpus

    monkeypatch.setattr(gpus, "pynvml", None)
    monkeypatch.setattr(gpus, "_initialised", None)
    assert gpus.process_memory_bytes(0) is None
