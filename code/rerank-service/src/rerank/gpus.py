"""The cards this job holds, as the driver sees them: memory and utilisation.

NVML, not torch. Every model runs in a worker PROCESS of its own (core-lib
starts one per device), so torch's per-device accounting in this process sees
none of the weights; the card does. And utilisation is not a torch concept at
all. This is what the frontend's GPU panel draws, live, while a model loads.

CUDA_VISIBLE_DEVICES is honoured by hand: SLURM sets it to the cards this job
was given, but NVML enumerates every card on the node. Each entry here carries
the torch ordinal (`cuda:N`, which is what a model is placed on) and NVML's
physical index, and cards the job does not hold are not listed.
"""

from __future__ import annotations

import os
import threading
import time

try:  # nvidia-ml-py; absent on a CPU-only host or in a unit test
    import pynvml
except ImportError:  # pragma: no cover - exercised on hosts without the driver
    pynvml = None

_lock = threading.Lock()
_initialised: bool | None = None  # None: not tried; False: failed


def _init() -> bool:
    global _initialised
    with _lock:
        if _initialised is not None:
            return _initialised
        if pynvml is None:
            _initialised = False
            return False
        try:
            pynvml.nvmlInit()
            _initialised = True
        except Exception:  # noqa: BLE001 - no driver, no library, no permission
            _initialised = False
        return _initialised


def visible_devices() -> list[str] | None:
    """CUDA_VISIBLE_DEVICES as a list of entries (indices or UUIDs); None if unset."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    return [e.strip() for e in raw.split(",") if e.strip()]


def _matches(entry: str, index: int, uuid: str) -> bool:
    return entry == str(index) or (entry.startswith("GPU-") and uuid.startswith(entry))


def snapshot() -> dict:
    """{"available", "gpus": [...], "sampled_at", "reason"?}.

    Each GPU: cuda_index (torch's ordinal), nvml_index, name, uuid,
    memory_used_bytes, memory_total_bytes, utilization_percent.
    """
    if not _init():
        return {
            "available": False,
            "gpus": [],
            "sampled_at": time.time(),
            "reason": "NVML is not available on this host",
        }
    entries = visible_devices()
    cards = []
    try:
        count = pynvml.nvmlDeviceGetCount()
        physical = []
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            uuid = pynvml.nvmlDeviceGetUUID(h)
            uuid = uuid.decode() if isinstance(uuid, bytes) else str(uuid)
            physical.append((i, h, uuid))
        # Order by CUDA_VISIBLE_DEVICES, which is torch's order; unlisted cards
        # belong to someone else's job.
        chosen = (
            [
                next((p for p in physical if _matches(e, p[0], p[2])), None)
                for e in entries
            ]
            if entries is not None
            else physical
        )
        for ordinal, item in enumerate(chosen):
            if item is None:
                continue
            i, h, uuid = item
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            except Exception:  # noqa: BLE001 - not every card reports it
                util = None
            name = pynvml.nvmlDeviceGetName(h)
            cards.append(
                {
                    "cuda_index": ordinal,
                    "nvml_index": i,
                    "uuid": uuid,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "memory_used_bytes": int(mem.used),
                    "memory_total_bytes": int(mem.total),
                    "utilization_percent": util,
                }
            )
    except Exception as e:  # noqa: BLE001 - a driver hiccup must not take it down
        return {
            "available": False,
            "gpus": [],
            "sampled_at": time.time(),
            "reason": str(e),
        }
    return {"available": True, "gpus": cards, "sampled_at": time.time()}


def process_memory_bytes(cuda_index: int) -> dict[int, int] | None:
    """{pid: bytes} for every process holding memory on that card, or None
    when the driver cannot say.

    What a model costs, asked of the processes that hold it rather than of
    the card: models load side by side since 2026-09-11, so the card's
    growth during one load is the sum of several. core-lib runs a model's
    workers as processes of their own, and the container shares the host's
    pid namespace, so a worker's pid is what NVML reports.
    """
    if not _init():
        return None
    entries = visible_devices()
    try:
        count = pynvml.nvmlDeviceGetCount()
        physical = []
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            uuid = pynvml.nvmlDeviceGetUUID(h)
            physical.append((i, h, uuid.decode() if isinstance(uuid, bytes) else str(uuid)))
        chosen = (
            [next((p for p in physical if _matches(e, p[0], p[2])), None) for e in entries]
            if entries is not None
            else physical
        )
        if cuda_index >= len(chosen) or chosen[cuda_index] is None:
            return None
        h = chosen[cuda_index][1]
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        # usedGpuMemory is None on drivers that do not account per process;
        # then there is no answer, and the caller keeps its estimate.
        if any(p.usedGpuMemory is None for p in procs):
            return None
        return {int(p.pid): int(p.usedGpuMemory) for p in procs}
    except Exception:  # noqa: BLE001 - a driver hiccup is "cannot say"
        return None


def free_bytes_by_cuda_index() -> dict[int, tuple[int, int]]:
    """{cuda_index: (free_bytes, total_bytes)} for the cards this job holds."""
    snap = snapshot()
    return {
        g["cuda_index"]: (
            g["memory_total_bytes"] - g["memory_used_bytes"],
            g["memory_total_bytes"],
        )
        for g in snap["gpus"]
    }
