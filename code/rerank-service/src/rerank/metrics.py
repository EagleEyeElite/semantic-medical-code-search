"""What this service is costing, measured by this service.

WHY THE SERVICE HAS TO ANSWER THIS. The GPU work of the whole system happens
here: query embedding and cross-encoder reranking. Everyone else sees it from
outside and gets it wrong in a specific way — the benchmark's own sampler read
GPUs through torch in the SWEEP's process, which is a network client, and
published 1,957 samples in which every GPU number was zero. Reading the card
instead (nvidia-smi) fixes the "was anything happening" question and cannot
answer "how much of it was this service", because a card is shared by whoever is
on it.

This module answers the second question, from inside the process doing the work:

    torch's own accounting   allocated and reserved bytes, per device, for THIS
                             process — the number that predicts an OOM
    the card, for context    utilisation and total memory from NVML, so the
                             share this process holds is readable
    phase counters           how many embeds and reranks, how many items, and
                             how long they took, cumulatively

The counters are monotonic and never reset. A sampler polls this once a second
and differences consecutive reads; a counter that reset would make one interval
in every run negative, and the run that mattered would be the one nobody could
explain.

Cheap on purpose: no allocation on the hot path beyond a float add under a lock
that is never held across GPU work, and NVML is read only when the endpoint is
called, never per request.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

_LOCK = threading.Lock()
_PHASES: dict[str, dict[str, float]] = {}
_STARTED = time.time()


def record(phase: str, seconds: float, items: int = 1) -> None:
    """Add one completed phase — an embed batch, a rerank — to the counters.

    `items` is what makes the numbers comparable across requests: a 512-term
    embed batch and a 4-term one are both one call, and per-item cost is the
    only figure that says whether batching is working.
    """
    with _LOCK:
        entry = _PHASES.setdefault(phase, {"calls": 0.0, "items": 0.0, "total_ms": 0.0})
        entry["calls"] += 1
        entry["items"] += items
        entry["total_ms"] += seconds * 1000.0


#: Requests in flight per phase, right now. The signal that tells a caller
#: "the GPU is busy answering" apart from "the GPU is broken": a search that
#: waits behind a batch of ten thousand terms is waiting, not failing.
_INFLIGHT: dict[str, int] = {}


def inflight() -> dict[str, int]:
    """{phase: requests in progress}, only the non-zero ones."""
    with _LOCK:
        return {k: v for k, v in _INFLIGHT.items() if v > 0}


class timed:
    """Context manager recording one phase.

    Used as ``with timed("embed", items=len(terms)):`` around the work itself,
    so a failure is still counted — a rerank that OOMs took GPU time and a
    breakdown that omitted it would make the expensive case look free.
    """

    def __init__(self, phase: str, items: int = 1) -> None:
        self.phase = phase
        self.items = items

    def __enter__(self) -> "timed":
        self.started = time.perf_counter()
        with _LOCK:
            _INFLIGHT[self.phase] = _INFLIGHT.get(self.phase, 0) + 1
        return self

    def __exit__(self, *exc: object) -> None:
        with _LOCK:
            _INFLIGHT[self.phase] = max(0, _INFLIGHT.get(self.phase, 0) - 1)
        record(self.phase, time.perf_counter() - self.started, self.items)


def _torch_devices() -> list[dict[str, Any]]:
    """Per-device memory THIS process holds, from torch."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for i in range(torch.cuda.device_count()):
        entry: dict[str, Any] = {"device": i}
        try:
            entry["name"] = torch.cuda.get_device_name(i)
            # allocated is what tensors hold; reserved is what the caching
            # allocator has taken from the driver and will not give back. The
            # second is what another process on the card actually sees missing.
            entry["allocated_bytes"] = torch.cuda.memory_allocated(i)
            entry["reserved_bytes"] = torch.cuda.memory_reserved(i)
            entry["max_reserved_bytes"] = torch.cuda.max_memory_reserved(i)
        except Exception:
            pass
        try:
            free, total = torch.cuda.mem_get_info(i)
            entry["device_used_bytes"] = total - free
            entry["device_total_bytes"] = total
        except Exception:
            pass
        try:
            entry["utilisation_pct"] = torch.cuda.utilization(i)
        except Exception:
            pass
        out.append(entry)
    return out


def _process() -> dict[str, Any]:
    """CPU and resident memory of this process, without a new dependency."""
    out: dict[str, Any] = {"pid": os.getpid(), "uptime_s": round(time.time() - _STARTED, 3)}
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        out["cpu_user_s"] = round(usage.ru_utime, 3)
        out["cpu_system_s"] = round(usage.ru_stime, 3)
        # ru_maxrss is kilobytes on Linux, bytes on macOS. This runs on Linux —
        # in a container, on a SLURM node — and saying which unit it is beats
        # being subtly wrong by 1024 on someone's laptop.
        out["max_rss_bytes"] = usage.ru_maxrss * 1024
    except Exception:
        pass
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = fh.read().split()
        out["rss_bytes"] = int(pages[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    return out


def _phase(entry: dict) -> dict[str, Any]:
    """One phase as it is published.

    ``ms_per_item`` is divided out of the PUBLISHED total, not the raw one.
    Dividing the raw total and rounding the total separately let the two
    numbers in the same object disagree: a reader who divides them got a
    different fourth decimal than the one printed beside them, for no reason
    they could see. It is a 1e-6 disagreement and it only shows when the
    quotient lands near a rounding boundary, which is exactly the kind of
    difference that makes a counter look untrustworthy.
    """
    total_ms = round(entry["total_ms"], 3)
    items = int(entry["items"])
    return {
        "calls": int(entry["calls"]),
        "items": items,
        "total_ms": total_ms,
        # Precomputed because every consumer wants it and dividing two
        # counters that were sampled a moment apart is how a graph ends
        # up with a spike nobody can reproduce.
        "ms_per_item": round(total_ms / items, 4) if items else None,
    }


def snapshot() -> dict[str, Any]:
    """Everything this service knows about its own cost, right now."""
    with _LOCK:
        phases = {
            name: _phase(entry) for name, entry in _PHASES.items()
        }
    return {"process": _process(), "gpus": _torch_devices(), "phases": phases, "inflight": inflight()}


# Phase names, spelled once. The search-service uses the same words for the same
# boundaries, so a run's two metric streams line up without a translation table.
EMBED_BATCH = "embed_batch"
RERANK = "rerank"
