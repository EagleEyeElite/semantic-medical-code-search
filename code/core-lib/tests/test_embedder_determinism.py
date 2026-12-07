"""Prove that N-shard embedding produces byte-identical output to 1-shard.

Uses a tiny model (all-MiniLM-L6-v2, ~23M params) so this can run in CI
even on a CPU-only box. Skips if the model isn't cached and we have no
network.
"""

from __future__ import annotations

import os
import pytest
import torch

from semsearch_embedding.embedder import (
    EmbedderWrapper,
    _chunk_into_batches,
    _contiguous_slices,
)

_TINY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _sample_texts(n: int = 100) -> list[str]:
    # Varied lengths so batch-level sorting / padding actually matters.
    stems = [
        "acute myocardial infarction",
        "type 2 diabetes mellitus without complications",
        "chronic obstructive pulmonary disease exacerbation",
        "routine health check",
        "lower back pain",
    ]
    return [f"{stems[i % len(stems)]} case {i}" for i in range(n)]


def test_chunking_is_shard_invariant() -> None:
    """A text's batchmates must not depend on shard count."""
    texts = _sample_texts(70)
    batches = _chunk_into_batches(texts, 32)
    assert [len(b) for b in batches] == [32, 32, 6]
    # round-trip: concat(batches) == texts
    flat = [t for b in batches for t in b]
    assert flat == texts


def test_contiguous_slices_cover_exactly() -> None:
    assert _contiguous_slices(10, 3) == [(0, 4), (4, 8), (8, 10)]
    assert _contiguous_slices(0, 4) == [(0, 0)] * 4
    assert _contiguous_slices(1, 4) == [(0, 1), (1, 1), (1, 1), (1, 1)]


@pytest.mark.parametrize("n_workers", [2, 4])
def test_single_vs_multi_worker_bit_identical(n_workers: int) -> None:
    """The expensive equivalence test: same output bytes across shard counts."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < n_workers:
        pytest.skip(f"need >= {n_workers} CUDA devices for this test")

    texts = _sample_texts(100)

    single = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=1).embed(texts)
    multi = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=n_workers).embed(texts)

    assert len(single) == len(multi) == 100
    # Strings are gzipped base64 — equality of strings implies bit-identical
    # float bytes (gzip is deterministic given identical input).
    mismatches = [i for i in range(100) if single[i] != multi[i]]
    assert not mismatches, f"{len(mismatches)} rows differ; first idx: {mismatches[:3]}"


# ---------------------------------------------------------------- worker pool

# The CUDA test above skips on every CI runner, so the guarantee it protects —
# N shards produce the same bytes as 1 — was in practice only ever checked by
# hand. These run the same equivalence on CPU workers via the explicit `devices`
# list, which costs a few seconds with a 23M-param model and actually runs.


def _pooled(devices: list[str]) -> EmbedderWrapper:
    return EmbedderWrapper(
        _TINY_MODEL, model_id=_TINY_MODEL, devices=devices, batch_size=16
    )


def test_cpu_pool_matches_single_device() -> None:
    """Two pooled CPU workers must produce byte-identical output to one device.

    Same batch_size on both sides on purpose: batch size decides a text's
    batchmates, and therefore its padding, so comparing across different batch
    sizes would fail for a reason that has nothing to do with sharding.
    """
    texts = _sample_texts(40)
    single = EmbedderWrapper(
        _TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=16
    ).embed(texts)
    with _pooled(["cpu", "cpu"]) as pooled:
        multi = pooled.embed(texts)
    assert multi == single


def test_encoding_is_reproducible_across_time() -> None:
    """The same vector must encode to the same bytes, whenever it is encoded.

    gzip stamps the current time into its header unless told otherwise, which
    made every byte-comparison of embedder output time-dependent — including the
    shard-equivalence tests, which cannot pass if two runs a second apart differ
    by construction.
    """
    import numpy as np
    import time

    from semsearch_embedding.embedder import _encode_as_gzip_b64

    matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
    first = _encode_as_gzip_b64(matrix)
    time.sleep(1.1)
    assert _encode_as_gzip_b64(matrix) == first


def test_pool_is_reused_across_calls_and_stays_identical() -> None:
    """The point of the pool: workers survive between embed() calls.

    Reuse is what removes the per-call model load, so it has to be asserted —
    and the second call must return exactly what a first call would, i.e. a
    resident model must not drift from a freshly loaded one.
    """
    first_texts = _sample_texts(24)
    second_texts = _sample_texts(40)[24:]

    with _pooled(["cpu", "cpu"]) as pooled:
        first = pooled.embed(first_texts)
        pids = [p.pid for p in pooled._procs]
        second = pooled.embed(second_texts)
        assert [p.pid for p in pooled._procs] == pids, "workers must not be respawned"
        assert all(p.is_alive() for p in pooled._procs)

    with _pooled(["cpu", "cpu"]) as fresh:
        assert fresh.embed(first_texts) == first
    with _pooled(["cpu", "cpu"]) as fresh:
        assert fresh.embed(second_texts) == second


def test_close_stops_the_workers_and_is_idempotent() -> None:
    pooled = _pooled(["cpu", "cpu"])
    pooled.embed(_sample_texts(8))
    procs = list(pooled._procs)
    assert all(p.is_alive() for p in procs)

    pooled.close()
    assert all(not p.is_alive() for p in procs), "workers must exit on close()"
    pooled.close()  # must not raise

    with pytest.raises(RuntimeError, match="closed"):
        pooled.embed(_sample_texts(8))


def test_empty_input_starts_no_workers() -> None:
    """Constructing and embedding nothing must not pay for a pool."""
    pooled = _pooled(["cpu", "cpu"])
    assert pooled.embed([]) == []
    assert pooled._procs == []
    pooled.close()


# ------------------------------------------------------------------- dtype

def test_output_is_float32_whatever_the_model_produced() -> None:
    """A float16 model must not put float16 on the wire.

    intfloat/multilingual-e5-large-instruct declares torch_dtype float16, so
    encode() returns float16. The Java reader takes the .npy as float32 without
    consulting its dtype, so a 1024-element float16 vector (2048 bytes) was read
    as 512 float32 values of reinterpreted bit pairs and indexed as a
    512-dimensional field of noise -- silently. Pinning the wire format to
    float32 here is what stops that at the source.
    """
    import base64
    import gzip
    import io

    import numpy as np

    from semsearch_embedding.embedder import _encode_as_gzip_b64

    half = np.arange(8, dtype=np.float16).reshape(1, 8)
    encoded = _encode_as_gzip_b64(half)
    restored = np.load(io.BytesIO(gzip.decompress(base64.b64decode(encoded[0]))))

    assert restored.dtype == np.float32, "the wire format must be float32"
    assert restored.shape == (8,), "a float32 reader must see the true length"
    assert np.array_equal(restored, half[0].astype(np.float32))


def test_embed_many_matches_embed_per_group() -> None:
    """embed_many must produce exactly what embed() produces group by group.

    This is the whole licence for the batched dispatch: it exists to stop the
    GPUs idling between the builder's per-CSV calls, and it is only allowed to
    do that if it changes nothing about the vectors. Batches are cut per group
    with the same batch size, so a text's batchmates are unchanged; all that
    moves is which worker picks a batch up and when its group gets encoded.
    """
    groups = {
        "big": _sample_texts(40),
        "small": _sample_texts(3),
        "empty": [],
        "one_batch": _sample_texts(16),
    }
    with _pooled(["cpu", "cpu"]) as pooled:
        many = pooled.embed_many(groups)
        one_by_one = {k: pooled.embed(v) for k, v in groups.items()}
    assert set(many) == set(groups)
    for key in groups:
        assert many[key] == one_by_one[key], f"group {key!r} differs"


def test_embed_many_on_a_single_device_matches_too() -> None:
    """The single-device path takes a shortcut (a plain loop); check it anyway."""
    groups = {"a": _sample_texts(20), "b": _sample_texts(5)}
    solo = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=16)
    many = solo.embed_many(groups)
    assert many == {k: solo.embed(v) for k, v in groups.items()}


def test_length_sorting_preserves_input_order() -> None:
    """Sorting is an internal batching decision; the caller still gets input order.

    Checked against a run with sorting off, on texts whose lengths are shuffled
    relative to their positions -- if the inverse permutation were wrong the two
    lists would be a permutation of each other rather than equal, which is the
    failure this catches.
    """
    import numpy as np

    from semsearch_embedding.embedder import _decode_for_test  # noqa: F401  (see below)

    texts = [f"{'x ' * (1 + (i * 7) % 40)}case {i}" for i in range(37)]
    sorted_on = EmbedderWrapper(
        _TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=8, sort_by_length=True
    ).embed(texts)
    sorted_off = EmbedderWrapper(
        _TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=8, sort_by_length=False
    ).embed(texts)
    assert len(sorted_on) == len(sorted_off) == len(texts)

    on = np.stack([_decode_for_test(v) for v in sorted_on])
    off = np.stack([_decode_for_test(v) for v in sorted_off])
    # Row i must still be text i: cosine against the same row is ~1, and against
    # a shifted row it is not.
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)  # noqa: E731
    same = (unit(on) * unit(off)).sum(axis=1)
    assert same.min() > 0.99999, f"row-wise cosine dropped to {same.min()}"
    shifted = (unit(on)[:-1] * unit(off)[1:]).sum(axis=1)
    assert shifted.max() < 0.99999, "rows are interchangeable; this test proves nothing"


def test_batches_for_reorders_by_length_and_inverts() -> None:
    from semsearch_embedding.embedder import _batches_for

    texts = ["ccc", "a", "bb", "dddd"]
    batches, inverse = _batches_for(texts, 2, sort_by_length=True)
    assert batches == [["a", "bb"], ["ccc", "dddd"]]
    assert list(inverse) == [2, 0, 1, 3]
    plain, none = _batches_for(texts, 2, sort_by_length=False)
    assert plain == [["ccc", "a"], ["bb", "dddd"]] and none is None


def test_precision_default_is_fp32_and_unknown_values_are_refused() -> None:
    """fp32 is what every published index was built with, so it has to stay the
    default, and a typo must not silently fall back to it."""
    import pytest as _pytest

    from semsearch_embedding.embedder import PRECISIONS

    e = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0)
    assert e.precision == "fp32"
    assert PRECISIONS[0] == "fp32"
    with _pytest.raises(ValueError):
        EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, precision="float16")


def test_fp32_precision_leaves_the_matmul_flags_alone() -> None:
    """Selecting fp32 must not enable TF32 behind the caller's back: on a card
    that supports it, that alone changes vectors."""
    import torch

    from semsearch_embedding.embedder import _configure_precision, tf32_enabled

    assert _configure_precision("fp32") is None
    assert tf32_enabled() is False
    assert _configure_precision("fp16") is torch.float16
    assert tf32_enabled() is True
    _configure_precision("fp32")          # leave the process as we found it


def test_precision_is_set_without_the_deprecated_tf32_flags(monkeypatch) -> None:
    """PyTorch 2.9+ warns on every write of allow_tf32 -- a UserWarning in every
    index build's log, measured on the CUDA build (2.9.0+cu126); a CPU build
    does not warn, so the writes themselves are what is checked: where the new
    fp32_precision API exists, the old flags are never written."""
    import pytest
    import torch

    from semsearch_embedding.embedder import _configure_precision

    if not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        pytest.skip("this torch predates fp32_precision; the old flags are the API")
    written: list[str] = []
    for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
        cls = type(backend)
        original = cls.__setattr__

        def record(self, name, value, _original=original):
            written.append(name)
            _original(self, name, value)

        monkeypatch.setattr(cls, "__setattr__", record)
    _configure_precision("tf32")
    assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    assert torch.backends.cudnn.conv.fp32_precision == "tf32"
    _configure_precision("fp32")
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    assert "allow_tf32" not in written, written


def test_a_running_pool_answers_even_on_one_device() -> None:
    """A service brings the pool up so the weights are on the card before the
    first query. That query must then go to the worker -- not load the model
    a second time in-process, which is what the single-device shortcut did
    (every model held twice, and the first query still slow)."""
    texts = _sample_texts(24)
    plain = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=16)
    expected = plain.embed(texts)
    assert plain._model is not None, "the shortcut loads in-process"

    with _pooled(["cpu"]) as pooled:
        pooled._ensure_pool()
        got = pooled.embed(texts)
        assert pooled._model is None, "with a worker up, nothing is loaded in-process"
        # Per group, not slices of the 24: a text's batchmates come from the
        # list it was submitted in, so the bytes differ between the two.
        assert pooled.embed_many({"a": texts[:5], "b": texts[5:]}) == {
            "a": plain.embed(texts[:5]),
            "b": plain.embed(texts[5:]),
        }
    assert got == expected


def test_concurrent_calls_on_one_pool_each_get_their_own_vectors() -> None:
    """A service answers requests on a thread pool, and since a running
    worker answers single-device calls too, several embed() calls reach one
    pool at once. The workers report on ONE queue, keyed by batch index, so
    without serialisation two callers read each other's batches -- KeyError
    for one, the other's vectors for the other (int, 2026-09-11)."""
    from concurrent.futures import ThreadPoolExecutor

    # batch_size 16 on both sides, as _pooled: batchmates decide the bytes.
    plain = EmbedderWrapper(_TINY_MODEL, model_id=_TINY_MODEL, gpu_count=0, batch_size=16)
    inputs = [[f"{stem} {i}" for i in range(20)] for stem in ("angina", "fracture", "sepsis", "asthma")]
    expected = [plain.embed(t) for t in inputs]

    with _pooled(["cpu"]) as pooled:
        pooled._ensure_pool()
        with ThreadPoolExecutor(max_workers=4) as ex:
            for _round in range(3):
                got = list(ex.map(pooled.embed, inputs))
                assert got == expected
        # embed_many beside embed(), same pool
        with ThreadPoolExecutor(max_workers=3) as ex:
            f1 = ex.submit(pooled.embed_many, {"a": inputs[0], "b": inputs[1]})
            f2 = ex.submit(pooled.embed, inputs[2])
            f3 = ex.submit(pooled.embed, inputs[3])
            assert f1.result() == {"a": expected[0], "b": expected[1]}
            assert f2.result() == expected[2]
            assert f3.result() == expected[3]
