"""Every model the job loads is pinned: a model no pin names is refused at
its load, and a job configured with one refuses to start at all."""

import pytest
from gitlab_registry import Pin

from rerank import pins

pytestmark = pytest.mark.real_pins

SHA = "c" * 64


@pytest.fixture(autouse=True)
def fresh_pins(monkeypatch):
    for var in ("MODEL_PINS", "EMBED_MODELS", "RERANK_MODELS_ALLOWED"):
        monkeypatch.delenv(var, raising=False)
    pins._pins.cache_clear()
    yield
    pins._pins.cache_clear()


def test_each_model_is_held_to_its_pin_and_the_rest_refused(monkeypatch):
    monkeypatch.setenv("MODEL_PINS", f"model-a@1.0.1#42={SHA}")
    assert pins.pin_for("model-a@1.0.1") == Pin(42, SHA)
    with pytest.raises(RuntimeError, match="not among the models this deployment pins"):
        pins.pin_for("model-a@1.0.0")


def test_without_pins_every_load_is_refused():
    with pytest.raises(RuntimeError, match=r"MODEL_PINS: none"):
        pins.pin_for("model-a@1.0.0")


def configure(monkeypatch, pinned):
    monkeypatch.setenv("EMBED_MODELS", "emb-a@1.0.0, emb-b@1.0.0")
    monkeypatch.setenv("RERANK_MODELS_ALLOWED", "rr@1.0.1")
    monkeypatch.setenv("MODEL_PINS", ",".join(f"{s}#1={SHA}" for s in pinned))


def test_a_job_whose_models_are_all_pinned_starts(monkeypatch):
    configure(monkeypatch, ["emb-a@1.0.0", "emb-b@1.0.0", "rr@1.0.1"])
    pins.require()
    assert pins.configured_specs() == ["emb-a@1.0.0", "emb-b@1.0.0", "rr@1.0.1"]


def test_a_job_with_one_model_unpinned_refuses_to_start(monkeypatch):
    configure(monkeypatch, ["emb-a@1.0.0", "emb-b@1.0.0"])
    with pytest.raises(RuntimeError, match=r"rr@1\.0\.1 not pinned"):
        pins.require()


def test_a_job_without_pins_refuses_to_start(monkeypatch):
    configure(monkeypatch, [])
    monkeypatch.delenv("MODEL_PINS")
    with pytest.raises(RuntimeError, match="MODEL_PINS is not set"):
        pins.require()


def test_a_job_states_every_model_it_loads(monkeypatch):
    configure(monkeypatch, ["emb-a@1.0.0", "emb-b@1.0.0", "rr@1.0.1"])
    monkeypatch.delenv("EMBED_MODELS")
    with pytest.raises(RuntimeError, match="EMBED_MODELS not set"):
        pins.require()


def test_a_model_named_without_a_version_is_refused(monkeypatch):
    configure(monkeypatch, ["emb-a@1.0.0", "rr@1.0.1"])
    monkeypatch.setenv("EMBED_MODELS", "emb-a@1.0.0,emb-b")
    with pytest.raises(RuntimeError, match="emb-b without an @version"):
        pins.require()
