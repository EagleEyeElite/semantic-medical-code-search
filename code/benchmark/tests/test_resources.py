"""What the sweep records about the services: their own /metrics.

The machine -- the job's cgroup and every card -- is the cluster's
slurm-monitor since 2026-10-14 (the cluster launcher); what stays here is the
one source only the services can give: whose work a busy card was.
"""

from __future__ import annotations

from retrieval_benchmark import resources


def test_polls_each_service_for_its_own_metrics(monkeypatch):
    """The third source, and the only one that can attribute anything.

    nvidia-smi says the card was busy; it cannot say whose work it was. This
    process's own counters describe a network client. Only the service that did
    the work can say it was embedding, at 4.1 ms per term — so the sampler polls
    each service's own endpoint onto the same time axis.
    """
    import json
    import io

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    payloads = {
        "http://search/api/v1/metrics": {"phases": {"embed": {"total_ms": 12.0}}},
        "http://embed/metrics": {"phases": {"embed_batch": {"ms_per_item": 4.1}}},
    }

    def fake_urlopen(url, timeout=None):
        return _Response(json.dumps(payloads[url]).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    out = resources._service_metrics(
        {"search-service": "http://search/api/v1/metrics", "rerank-service": "http://embed/metrics"}
    )
    assert out["search-service"]["phases"]["embed"]["total_ms"] == 12.0
    assert out["rerank-service"]["phases"]["embed_batch"]["ms_per_item"] == 4.1


def test_a_service_that_cannot_answer_contributes_nothing_not_a_zero(monkeypatch):
    # Every one of these counters is monotonic, and a reader differences
    # consecutive samples. A zero written for a failed poll reads as a reset
    # that never happened — which is worse than a gap, because a gap is visible.
    def boom(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    assert resources._service_metrics({"search-service": "http://search/x"}) == {}
