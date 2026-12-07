"""What the service says it is costing.

The GPU work of the whole system happens in this process. Everyone else sees it
from outside and cannot attribute it: the benchmark's sampler reads the CARD,
which is shared, and a cgroup profiler cannot see a phase at all. These are the
counters that answer "how much of that was this service", so the properties that
matter are that they count what they claim to and that they never go backwards.
"""

from __future__ import annotations

import time

from rerank import metrics


def setup_function() -> None:
    metrics._PHASES.clear()


def test_counts_calls_items_and_time():
    with metrics.timed(metrics.EMBED_BATCH, items=512):
        time.sleep(0.01)

    entry = metrics.snapshot()["phases"][metrics.EMBED_BATCH]
    assert entry["calls"] == 1
    assert entry["items"] == 512
    assert entry["total_ms"] >= 8
    # Per item, because a 512-term batch and a 4-term one are both one call and
    # only the per-item figure says whether batching is doing anything.
    assert entry["ms_per_item"] == round(entry["total_ms"] / 512, 4)


def test_a_phase_that_failed_still_cost_what_it_cost():
    # A rerank that OOMs took GPU time. Counting only successes would make the
    # expensive case — the one that matters — look free.
    try:
        with metrics.timed(metrics.RERANK, items=200):
            raise RuntimeError("CUDA out of memory")
    except RuntimeError:
        pass

    assert metrics.snapshot()["phases"][metrics.RERANK]["calls"] == 1


def test_counters_never_go_backwards():
    # A sampler differences consecutive reads. A counter that reset would make
    # one interval per run negative, and it would be the interesting one.
    for _ in range(3):
        metrics.record(metrics.EMBED_BATCH, 0.001, items=1)
    first = metrics.snapshot()["phases"][metrics.EMBED_BATCH]["total_ms"]
    metrics.record(metrics.EMBED_BATCH, 0.001, items=1)
    second = metrics.snapshot()["phases"][metrics.EMBED_BATCH]["total_ms"]
    assert second > first
    assert metrics.snapshot()["phases"][metrics.EMBED_BATCH]["calls"] == 4


def test_reports_the_process_even_without_a_gpu():
    # This test runs on CI machines with no CUDA, and so does a deployment that
    # has not been given a card. Reporting nothing at all would be
    # indistinguishable from the endpoint being broken.
    snap = metrics.snapshot()
    assert snap["process"]["pid"] > 0
    assert snap["process"]["uptime_s"] >= 0
    assert isinstance(snap["gpus"], list)
