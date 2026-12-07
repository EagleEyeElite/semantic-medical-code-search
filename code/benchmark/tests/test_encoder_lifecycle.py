"""Releasing the GPU between models, and blocked encoding.

The first of these is what lets this benchmark run on the cluster at all. A
sweep evaluates several models in ONE process; until close() released them,
each one's weights stayed resident and the footprint only grew. On a 48 GB
workstation that is invisible. On the cluster's 11 GB GTX 1080 Ti the third
model has nowhere to go, and the sweep dies with an OOM that looks like the
last model being too big rather than the first two never having left.
"""

import numpy as np
import pytest

from retrieval_benchmark.eval.model import PrefixedSentenceBERT

# Needs a CUDA device; CI runs these in test-gpu, on the SLURM runner.
pytestmark = pytest.mark.gpu

# Small, and already in the cache used by the rest of the suite.
MODEL = "intfloat/multilingual-e5-small"


def _torch():
    import torch

    assert torch.cuda.is_available(), "marker gpu: these tests need a CUDA device"
    return torch


def _docs(n=8):
    return [{"title": "x", "text": "Gallenblase entfernen"}] * n


def test_close_releases_the_gpu_so_the_next_model_starts_from_nothing():
    """The regression that kept this off SLURM: models accumulating across a
    sweep because nothing dropped them between evaluations."""
    torch = _torch()
    baseline = torch.cuda.memory_allocated()

    enc = PrefixedSentenceBERT(MODEL, device="cuda")
    enc.encode_corpus(_docs(), batch_size=8)
    loaded = torch.cuda.memory_allocated()
    assert loaded > baseline, "the model should be resident while it is in use"

    enc.close()
    after = torch.cuda.memory_allocated()
    # Back to roughly where it started — not the model's worth above it.
    assert after - baseline < (loaded - baseline) * 0.1, (
        f"close() left {(after - baseline) / 2**20:.0f} MiB of "
        f"{(loaded - baseline) / 2**20:.0f} MiB resident"
    )


def test_several_models_in_one_process_do_not_accumulate():
    """The actual sweep shape: model after model, in one process."""
    torch = _torch()
    baseline = torch.cuda.memory_allocated()

    for _ in range(3):
        enc = PrefixedSentenceBERT(MODEL, device="cuda")
        enc.encode_corpus(_docs(), batch_size=8)
        enc.close()

    assert torch.cuda.memory_allocated() - baseline < 64 * 2**20, (
        "three models in sequence left more than 64 MiB behind — the footprint "
        "is growing, which is what OOMs an 11 GB card partway through a sweep"
    )


def test_close_is_safe_to_call_twice():
    """It runs in a `finally`, and a failed retrieval must not turn into a
    second, more confusing error."""
    enc = PrefixedSentenceBERT(MODEL, device="cpu")
    enc.close()
    enc.close()


def test_blocked_encoding_produces_the_same_vectors_shape_and_order():
    """Blocking changes the grouping, not the correspondence: row i must still
    be document i. A silent reordering here would move every metric."""
    docs = [{"title": "", "text": t} for t in
            ["Gallenblase", "Cholezystektomie", "Diabetes mellitus",
             "Herzinfarkt", "Meningitis", "Beinbruch", "Nase"]]

    plain = PrefixedSentenceBERT(MODEL, device="cpu")
    unblocked = np.asarray(plain.encode_corpus(docs, batch_size=4))
    plain.close()

    blocked_enc = PrefixedSentenceBERT(MODEL, device="cpu", encode_block_size=2)
    blocked = np.asarray(blocked_enc.encode_corpus(docs, batch_size=4))
    blocked_enc.close()

    assert blocked.shape == unblocked.shape
    # Not bit-identical — sentence-transformers length-sorts within each call,
    # so a different grouping moves the last bits. Close enough that no metric
    # moved in the measurement recorded in docs/open-chunking-and-cache-reuse.md.
    assert np.allclose(blocked, unblocked, atol=1e-4), (
        "blocked encoding drifted further than the last bits — that is a "
        "different vector, not a different batching"
    )
    # And each row still corresponds to its own document: the nearest neighbour
    # of every blocked row is the same-index unblocked row.
    sims = blocked @ unblocked.T
    assert (sims.argmax(axis=1) == np.arange(len(docs))).all(), (
        "blocking reordered the corpus"
    )
