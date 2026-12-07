"""Every model load is pinned (rerank/pins.py has no unpinned mode) and
every model is safetensors (load_progress.WeightsRead refuses anything
else). The tests load stand-in models no release pins, from directories
with no weights in them, so each load is handed a pin of its own and a
measurement that reports nothing here -- except in tests marked
``real_pins`` / ``real_weights``, which are about those themselves."""

import os

import pytest
from gitlab_registry import Pin

# rerank.main reads its models at import, and a job states every one of them
# (there are no defaults): the configuration the tests' app is a job of.
os.environ.setdefault("RERANK_MODELS", "BAAI-bge-reranker-v2-m3@1.0.0")


def pytest_configure(config):
    config.addinivalue_line("markers", "real_pins: use MODEL_PINS as the service does")
    config.addinivalue_line("markers", "real_weights: measure model directories as the service does")


@pytest.fixture(autouse=True)
def every_model_pinned(request, monkeypatch):
    if request.node.get_closest_marker("real_pins"):
        return
    from rerank import pins

    monkeypatch.setattr(pins, "pin_for", lambda spec: Pin(0, "0" * 64))


class _StandInWeights:
    total_bytes = 1

    def __init__(self, path, pids):
        pass

    def measure(self):
        return None


@pytest.fixture(autouse=True)
def stand_in_weights(request, monkeypatch):
    if request.node.get_closest_marker("real_weights"):
        return
    from rerank import load_progress

    monkeypatch.setattr(load_progress, "WeightsRead", _StandInWeights)
