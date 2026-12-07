"""What a model load has actually done so far -- measured, never estimated.

A percentage from "seconds so far / seconds it took last time" was what
/system showed while a model loaded: a bar that moved whether or not the
load did, capped at 95 so only "done" completed it. A stalled load looked
like a slow one, and a load that failed at its first registry call sat at
"95%" for minutes (stage, 2026-10-18). Nothing here guesses. Two things
are counted, each in bytes against an exact total:

DOWNLOADING (:class:`Downloaded`): the bytes the registry has sent, against
the sizes its listing gives -- gitlab-registry-lib's ``progress=`` callback.
A pinned copy in the cache downloads nothing and this never appears.

READING THE WEIGHTS (:class:`WeightsRead`): how much of the model's
safetensors files the loading process has read. transformers maps the file
and copies tensors out of the mapping, so the pages of the file resident in
the process (``Rss`` of its mapping in ``/proc/<pid>/smaps``) are the bytes
read so far; the total is the tensors' bytes from the file's own header.
Measured on a GTX 1080 Ti host: BAAI-bge-reranker-v2-m3 (2.12 GiB) climbs
evenly from 0 to 96.5 % over 2.5 s and the mapping is released when the
last tensor has been copied. The embedders load in core-lib's worker
processes, which are this user's processes too: their smaps are read the
same way, by pid. The GPU's memory is no use for this -- transformers
reserves the whole model on the card before it copies the first tensor
(``caching_allocator_warmup``), so the card is "full" at 0 % read.

Every model is safetensors: gitlab-registry-lib uploads nothing else, and
a model without them is refused here (:class:`NotSafetensors`) rather than
loaded without a figure -- one format, one measurement, for every model
(the last ``.bin`` was the since-removed translator's, 2026-10-19).

Before the first byte is read the figure is there already, at 0, and says
why nothing moves yet (:data:`WAITING`, :data:`STARTING`): another load
holding the card, a worker process coming up and importing torch. It was no
figure at all for those seconds, which the frontend drew as a pulsing third
of a bar -- and then reset to 0 when "reading weights" began (Conrad,
2026-10-20). The same figure, the same total, from the step's start: a bar
that only ever grows.

What has no byte count is reported as a phase without a bar: placing the
model on the card after its weights are read, the registry being asked. The
frontend shows the phase and how long it has been running.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path

#: A figure younger than this is handed to the next caller instead of read
#: again. Reading a loading CUDA process's smaps takes the kernel ~0.5 s
#: (measured on gpu-node-1, 2026-10-19), and /healthz, /events and the push to the
#: search-service each ask for one -- each would have paid for its own.
FRESH_SECONDS = 0.2

DOWNLOADING = "downloading"
READING = "reading weights"
PLACING = "placing on the GPU"
#: Nothing read yet: another load holds the lock this one needs.
WAITING = "waiting for the load before it"
#: Nothing read yet: the loading process is coming up (imports, CUDA).
STARTING = "starting the loader"


def _tensor_bytes(file: Path) -> int:
    """The bytes of every tensor in a safetensors file, from its header; 0
    when the header cannot be read (the load then reports what it says)."""
    try:
        with open(file, "rb") as fh:
            (size,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(size))
    except (OSError, ValueError, struct.error):
        return 0
    return sum(
        meta["data_offsets"][1] - meta["data_offsets"][0]
        for key, meta in header.items()
        if key != "__metadata__"
    )


def _mapped_bytes(pid: int, files: set[str]) -> int:
    """Resident bytes of ``files``' mappings in process ``pid``; 0 when the
    process is gone or its smaps cannot be read.

    A CUDA process's smaps is some 40 000 lines; splitting every one of them
    in Python, for three processes four times a second, was most of what a
    frame cost during a load. The file's own mappings are found by a byte
    search instead: each mapping's header line ends in its path, and the
    first ``Rss:`` after it is that mapping's.
    """
    try:
        with open(f"/proc/{pid}/smaps", "rb") as fh:
            data = fh.read()
    except OSError:
        return 0
    total = 0
    for name in files:
        needle = b" " + name.encode() + b"\n"
        at = data.find(needle)
        while at != -1:
            rss = data.find(b"\nRss:", at)
            if rss == -1:
                break
            end = data.find(b"\n", rss + 1)
            total += int(data[rss + 5:end].split()[0]) * 1024
            at = data.find(needle, end)
    return total


class NotSafetensors(RuntimeError):
    """A model directory without safetensors weights."""


class WeightsRead:
    """How much of a model's weights its loading process(es) have read.

    ``pids`` names the processes loading the model now (several when the
    model has a worker per card; each reads the whole file, so the figure is
    their mean). The reading never goes backwards: the largest figure seen
    is kept, and once the mappings are released after having been seen, the
    weights have all been read and the load has moved on to placing them.

    Until the first byte is read the phase says why not: :data:`WAITING`
    while ``waiting`` is set (the caller clears it once it has its turn),
    :data:`STARTING` after that.
    """

    def __init__(self, path: str | Path, pids: Callable[[], list[int]]):
        path = Path(path)
        self._sizes = {
            str(f.resolve()): _tensor_bytes(f) for f in sorted(path.rglob("*.safetensors"))
        }
        if not self._sizes:
            raise NotSafetensors(
                f"{path}: no .safetensors weights; every model is uploaded as safetensors "
                "(gitlab-registry-lib refuses anything else) -- re-upload this one"
            )
        self.total_bytes = sum(self._sizes.values())
        self._pids = pids
        #: Set by a caller that has to wait its turn before loading.
        self.waiting = False
        self._best = 0
        self._released = False
        self._lock = threading.Lock()
        self._last: tuple[float, dict] | None = None

    def measure(self) -> dict | None:
        """``{"phase", "done_bytes", "total_bytes"}``; None only when the
        header could not be read (the load itself then says why)."""
        if not self.total_bytes:
            return None
        with self._lock:
            if self._last is not None and time.monotonic() - self._last[0] < FRESH_SECONDS:
                return dict(self._last[1])
            figure = self._read()
            self._last = (time.monotonic(), figure)
            return dict(figure)

    def _read(self) -> dict:
        """One reading of the mappings; called under the lock."""
        if self._released:
            return {"phase": PLACING, "done_bytes": self._best, "total_bytes": self.total_bytes}
        pids = [p for p in self._pids() if p]
        if pids:
            files = set(self._sizes)
            now = sum(_mapped_bytes(p, files) for p in pids) // len(pids)
            if now == 0 and self._best > 0:
                # Released: transformers lets go of the mapping once the
                # last tensor is copied out, so the whole file has been
                # read, whatever the last sample happened to catch.
                self._released = True
                self._best = self.total_bytes
                return {"phase": PLACING, "done_bytes": self._best, "total_bytes": self.total_bytes}
            self._best = max(self._best, min(now, self.total_bytes))
        if self._best == 0:
            phase = WAITING if self.waiting else STARTING
            return {"phase": phase, "done_bytes": 0, "total_bytes": self.total_bytes}
        return {"phase": READING, "done_bytes": self._best, "total_bytes": self.total_bytes}


class Downloaded:
    """Bytes received from the registry, fed by gitlab-registry-lib's
    ``progress=(done_bytes, total_bytes)`` callback -- the instance itself is
    one. Several downloads at once (the embedders resolve side by side) each
    take a :meth:`part`, and the measurement is their sum."""

    def __init__(self) -> None:
        self._parts: dict[int, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def __call__(self, done_bytes: int, total_bytes: int) -> None:
        self._set(0, done_bytes, total_bytes)

    def part(self) -> Callable[[int, int], None]:
        with self._lock:
            key = len(self._parts) + 1
            self._parts[key] = (0, 0)
        return lambda done_bytes, total_bytes: self._set(key, done_bytes, total_bytes)

    def _set(self, key: int, done_bytes: int, total_bytes: int) -> None:
        with self._lock:
            self._parts[key] = (done_bytes, total_bytes)

    def measure(self) -> dict | None:
        with self._lock:
            done = sum(d for d, _ in self._parts.values())
            total = sum(t for _, t in self._parts.values())
        if not total:
            return None
        return {"phase": DOWNLOADING, "done_bytes": done, "total_bytes": total}
