"""What a model takes on a card, known before it loads.

Four sources, in the order the plan prefers them:

1. **Declared** -- ``EMBED_MODEL_MEMORY``: ``<name>=<GiB>,<name>=<GiB>`` (the
   registry name, the value in GiB, e.g. ``FremyCompany-BioLORD-2023-M=1.3``).
   The operator's word in the deployment's pin (``rerank.embedModelMemory``),
   which overrides everything below for that model.
2. **Packaged** -- ``footprint.json`` inside the uploaded model itself
   (``{"vram_gib": 1.25}``, written beside the weights when the model is
   uploaded to the registry: model-registry-manifest's upload notebook), so
   the figure travels with the model rather than with each deployment, as
   Conrad asked (2026-09-17). The pin overrides it for one deployment.
3. **Remembered** -- what the model measured the last time it loaded on this
   hardware, written to ``EMBED_FOOTPRINT_DIR`` (default
   ``~/.cache/rerank-service/footprints``; the NFS home, so every node and every
   later job reads it). Keyed by name, version and the core-lib commit that
   loaded it: a different core-lib may hold the model differently.
4. **The weight files**, scaled to fp32 plus a CUDA context (placement.py).

A declared or packaged figure is CHECKED once the model has loaded: the
measured footprint against it, within the tolerance (``check()``), and the
verdict travels with the model's status, so the /system page and the e2e
suite see a figure that has gone stale (another core-lib, another dtype).

Why: the file estimate is about 0.1 GiB high per model, and the first placement
pass also counted the reranker's reserve while the driver was already counting
the bytes it stood for; on stage (2026-09-16) that sent e5-large to "no card"
and a second pass after every load was measured. A measured number places the
set right the first time, and the second pass becomes what it should be -- a
safety net that never runs.
"""

from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("rerank.footprints")

GIB = 1024**3


def _dir() -> str:
    return os.environ.get("EMBED_FOOTPRINT_DIR") or os.path.expanduser("~/.cache/rerank-service/footprints")


def _core_lib_commit() -> str:
    try:
        from semsearch_embedding import core_lib_info

        return str((core_lib_info() or {}).get("commit") or "")
    except Exception:  # noqa: BLE001 - a footprint keyed without it is still a footprint
        return ""


def _path(name: str, version: str | None) -> str:
    safe = f"{name}@{version or 'latest'}".replace("/", "_")
    return os.path.join(_dir(), safe + ".json")


def declared(name: str) -> int | None:
    """The operator's figure for ``name`` in bytes, from EMBED_MODEL_MEMORY, or None."""
    raw = os.environ.get("EMBED_MODEL_MEMORY", "")
    for item in raw.split(","):
        key, _, value = item.strip().partition("=")
        if key.strip() == name and value.strip():
            try:
                gib = float(value.strip())
            except ValueError:
                log.warning("EMBED_MODEL_MEMORY: %r is not a number of GiB for %s", value, name)
                return None
            if gib > 0:
                return int(gib * GIB)
    return None


#: What a measured footprint may differ from its declaration by and still be
#: "as told": the larger of a tenth and 128 MiB. The per-process figure moves
#: by a few tens of MiB between loads of the same weights (BioLORD: 1.205 and
#: 1.24 GiB on two boots, 2026-09-16/17), and a declaration is written to
#: two decimals of a GiB.
TOLERANCE_FRACTION = 0.10
TOLERANCE_MIN_BYTES = 128 * 1024**2

#: The file inside an uploaded model that says what it takes on a card.
PACKAGED_FILE = "footprint.json"


def check(measured: int | None, told: int | None) -> dict:
    """The measured footprint against what the model was declared to take.

    ``{"check": "ok" | "over" | "under" | None, "deviation_bytes": int | None}``:
    None when there is nothing to compare (no declaration, or not measured);
    "over" when the model holds more than told plus the tolerance -- the
    figure that can OOM a card the plan called full enough; "under" when it
    holds less by more than the tolerance -- a figure that costs a card.
    """
    if not measured or not told:
        return {"check": None, "deviation_bytes": None}
    deviation = int(measured) - int(told)
    allowed = max(TOLERANCE_MIN_BYTES, int(TOLERANCE_FRACTION * told))
    verdict = "ok" if abs(deviation) <= allowed else ("over" if deviation > 0 else "under")
    return {"check": verdict, "deviation_bytes": deviation}


def packaged(path: str | None) -> int | None:
    """The figure the model carries itself: ``vram_gib`` in ``footprint.json``
    under ``path`` (the resolved package), in bytes; None when the file is
    not there or does not say."""
    if not path:
        return None
    try:
        with open(os.path.join(path, PACKAGED_FILE), encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    gib = rec.get("vram_gib") if isinstance(rec, dict) else None
    try:
        gib = float(gib)
    except (TypeError, ValueError):
        log.warning("%s in %s carries no usable vram_gib: %r", PACKAGED_FILE, path, gib)
        return None
    return int(gib * GIB) if gib > 0 else None


def remembered(name: str, version: str | None) -> int | None:
    """What ``name@version`` measured the last time it loaded under this
    core-lib, in bytes, or None when nothing is remembered."""
    try:
        with open(_path(name, version), encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    if rec.get("core_lib") and rec["core_lib"] != _core_lib_commit():
        return None
    nbytes = rec.get("memory_bytes")
    return int(nbytes) if isinstance(nbytes, (int, float)) and nbytes > 0 else None


def remember(name: str, version: str | None, memory_bytes: int, load_seconds: float | None = None) -> None:
    """Write what ``name@version`` measured, for the next job. Never raises."""
    try:
        os.makedirs(_dir(), exist_ok=True)
        rec = {
            "name": name,
            "version": version,
            "memory_bytes": int(memory_bytes),
            "load_seconds": load_seconds,
            "core_lib": _core_lib_commit(),
            "measured_at": time.time(),
            "host": os.uname().nodename,
        }
        tmp = _path(name, version) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        os.replace(tmp, _path(name, version))
    except Exception as e:  # noqa: BLE001 - a footprint not written is the old estimate next time
        log.warning("could not remember the footprint of %s: %s", name, e)
