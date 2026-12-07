"""What the embedding cache key must be able to notice.

A cache that serves the wrong vectors produces confident, specific, wrong
numbers with nothing in the output to suggest anything happened — the worst
failure mode this benchmark has, because every downstream comparison inherits
it silently.

The key therefore has to cover everything that decides what a vector comes out
as. These tests pin the things it was blind to, each of which is a real way to
get different vectors under an unchanged key.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from retrieval_benchmark.eval import model as model_mod


class _FakeSBERT:
    """Enough SentenceTransformer to exercise _cache_path."""

    def __init__(self):
        self.device = "cpu"

    def _first_module(self):
        return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_name_or_path="/nonexistent")))


def _encoder(**over):
    """A PrefixedSentenceBERT with the constructor bypassed.

    Building a real one downloads a model; the key is a pure function of the
    fields set here, so the test can set them directly and stay a unit test.
    """
    enc = object.__new__(model_mod.PrefixedSentenceBERT)
    enc._model_key = over.get("model_key", "FremyCompany/BioLORD-2023-M")
    enc.devices = over.get("devices", [])
    enc.encode_block_size = over.get("encode_block_size", 4096)
    enc._environment = over.get("environment", "torch=2.13.0+cu126;gpu=A")
    enc._weights = over.get("weights", "model.safetensors:100:1")
    enc._cache_dir = "/tmp/cache"
    return enc


TEXTS = ["Meningitis", "Gallenblase entfernen"]


def _key(**over) -> str:
    return _encoder(**over)._cache_path(TEXTS, over.get("prefix", "d"))


def test_the_same_everything_is_the_same_key():
    assert _key() == _key()


@pytest.mark.parametrize(
    "field,value,why",
    [
        ("model_key", "intfloat/multilingual-e5-small", "a different model"),
        ("prefix", "q", "E5 asymmetric prefixes: the same text encodes differently"),
        ("devices", ["cuda:0", "cuda:1"], "multi-process encoding is not bit-identical"),
        ("encode_block_size", 2048, "length-sorting within a block changes batchmates"),
        (
            "environment",
            "torch=2.13.0+cu126;gpu=B",
            "a different GPU: measured to move 42 of 176 metrics",
        ),
        (
            "weights",
            "model.safetensors:100:2",
            "the same model ID republished — an ID is a name, not a checksum",
        ),
    ],
)
def test_every_input_that_changes_a_vector_changes_the_key(field, value, why):
    assert _key() != _key(**{field: value}), why


def test_different_texts_change_the_key():
    enc = _encoder()
    assert enc._cache_path(TEXTS, "d") != enc._cache_path(["Meningitis"], "d")
    # Order matters: beir gets vectors back in the order it passed them.
    assert enc._cache_path(TEXTS, "d") != enc._cache_path(list(reversed(TEXTS)), "d")


def test_the_code_salt_is_part_of_the_key():
    # The encoding path is now hashed from model.py's own source rather than
    # bumped by hand, so this asserts the salt still reaches the key — not that
    # anyone remembers to change it.
    before = _key()
    original = model_mod._CACHE_VERSION
    try:
        model_mod._CACHE_VERSION = original + "-moved"
        assert _key() != before
    finally:
        model_mod._CACHE_VERSION = original


def test_the_environment_key_names_the_gpu_and_the_libraries():
    key = model_mod._environment_key([])
    assert "torch=" in key and "st=" in key and "tf=" in key and "gpu=" in key


def test_an_unresolvable_model_path_says_so_rather_than_inventing_one():
    # It used to return "unresolved" and carry on. That was described as safe
    # because the cache is per-run — true, and beside the point: it degraded
    # for EVERY model, always, so the weights were never in any key and nothing
    # said so. Raising is what makes that impossible to repeat.
    import pytest

    with pytest.raises(model_mod.UnresolvedWeights):
        model_mod._weights_fingerprint(_FakeSBERT())
    with pytest.raises(AttributeError):
        # Not a sentence-transformers model at all: it has no _first_module,
        # and pretending otherwise would be the same quiet degradation.
        model_mod._weights_fingerprint(object())


def test_the_key_is_a_path_under_the_cache_dir_named_for_the_model():
    path = _key()
    assert path.startswith("/tmp/cache/FremyCompany_BioLORD-2023-M/")
    assert path.endswith(".npy")
    # 128 bits of the digest: enough that a collision is not the thing to worry
    # about, short enough to stay a readable filename.
    assert len(path.rsplit("/", 1)[1]) == len(hashlib.sha256(b"").hexdigest()[:32]) + 4


# ------------------------------------------------------- the weights fingerprint


def test_the_weights_fingerprint_is_fatal_when_it_cannot_resolve():
    """It must never degrade quietly, because it did — for every model, always.

    It looked for a directory at `config._name_or_path`, which for a hub model
    is the repo id and never a path. `os.path.isdir` failed on every model this
    benchmark has ever run, the function returned "unresolved", and the one
    component of the cache key that describes WHICH WEIGHTS produced a vector
    silently vanished — while the README said it was there.

    A key that quietly loses that component still looks like a key and is not
    one. So: raise.
    """
    import pytest

    from retrieval_benchmark.eval.model import UnresolvedWeights, _weights_fingerprint

    class Module:
        auto_model = None

    class Model:
        def _first_module(self):
            return Module()

    with pytest.raises(UnresolvedWeights):
        _weights_fingerprint(Model())


def test_a_hub_id_that_is_not_cached_raises_rather_than_inventing_a_key():
    import pytest

    from retrieval_benchmark.eval.model import UnresolvedWeights, _weights_fingerprint

    class Config:
        _name_or_path = "definitely-not/a-real-model-42"

    class AutoModel:
        config = Config()

    class Module:
        auto_model = AutoModel()

    class Model:
        def _first_module(self):
            return Module()

    with pytest.raises(UnresolvedWeights):
        _weights_fingerprint(Model())


def test_a_local_checkpoint_is_keyed_on_names_and_sizes_not_mtimes(tmp_path):
    """Two copies of identical bytes must produce the same fingerprint.

    mtimes differ between two copies of the same checkpoint, which for a cache
    shared between machines would mean a miss every time — the fingerprint's
    job is to detect DIFFERENT weights, not different filesystems.
    """
    import shutil

    from retrieval_benchmark.eval.model import _weights_fingerprint

    original = tmp_path / "checkpoint"
    original.mkdir()
    (original / "model.safetensors").write_bytes(b"weights")
    (original / "config.json").write_text("{}")

    copy = tmp_path / "copy"
    shutil.copytree(original, copy)
    import os
    os.utime(copy / "model.safetensors", (0, 0))

    def fingerprint(path):
        class Config:
            _name_or_path = str(path)

        class AutoModel:
            config = Config()

        class Module:
            auto_model = AutoModel()

        class Model:
            def _first_module(self):
                return Module()

        return _weights_fingerprint(Model())

    assert fingerprint(original) == fingerprint(copy)

    # ...and different bytes still move it.
    (copy / "model.safetensors").write_bytes(b"different weights")
    assert fingerprint(original) != fingerprint(copy)


def test_the_encoding_path_digest_replaces_a_hand_bumped_integer():
    """`_CACHE_VERSION` was an integer someone had to remember to bump."""
    from retrieval_benchmark.eval import model

    assert isinstance(model._CACHE_VERSION, str)
    assert model._CACHE_VERSION == model._encoding_path_digest()
    assert model._CACHE_VERSION != "unreadable"
