"""Everything that could have moved a number, recorded next to the numbers.

A benchmark result is only worth keeping if you can say what produced it. Two
runs that disagree are either a real change or a different setup, and without a
record there is no way to tell which — so a sweep that reports 0.8713 and
nothing else is a number you cannot act on six months later.

WHAT ACTUALLY MOVES A METRIC, and where each fact comes from:

    the benchmark itself      git commit + dirty flag, project version
    the dependency set        sha256 of uv.lock, plus the versions of the four
                              packages that do the arithmetic (torch,
                              sentence-transformers, beir, numpy)
    the dataset               name, document and query counts, and the
                              terminology it was built from
    the machine               GPU model and count decide batching, and
                              multi-device encoding is worth ~4e-4 on MRR@10 —
                              small, real, and invisible without this
    the model                 name, and for a service-backed run the model the
                              INDEX was embedded with

and, for a run that goes through the deployed system rather than in-process:

    search-service            its image, via the deployment
    the index                 build timestamp, builder commit, core-lib commit,
                              and the terminology versions it holds
    rerank / embed            the models the service can serve

Note what is deliberately NOT claimed. An in-process dense run never touches
core-lib, the search-service or the reranker: it loads a sentence-transformer
and scores against a local corpus. Recording a core-lib commit for such a run
would be a lie of association — so `execution` says which kind of run it was,
and the service block is absent rather than empty when it does not apply.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

SCHEMA = 1

#: The packages whose version can change a metric. Not a full freeze — uv.lock's
#: hash covers that — but the four worth reading without unpacking a lockfile.
DECISIVE_PACKAGES = ("torch", "sentence-transformers", "beir", "numpy")


def _run(*cmd: str, cwd: Path | None = None, strip: bool = True) -> str | None:
    """Run a command, or return None if it cannot be run at all.

    `strip=False` matters for `git status --porcelain`, whose format begins
    with a two-character status field that is SPACE-padded — " M path" for an
    unstaged modification. Stripping the output removes that leading space from
    the first line only, which silently shifts one filename by one character.
    """
    try:
        out = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() if strip else out.stdout


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_provenance(root: Path | None = None) -> dict:
    """Which commit ran, and whether the tree was clean.

    `dirty` matters more than it looks: a result produced from an edited tree
    is not reproducible from any commit, and a record that omitted that would
    make it look as though it were.
    """
    root = root or repo_root()
    commit = _run("git", "rev-parse", "HEAD", cwd=root)
    if commit is None:
        return {"available": False, "reason": "not a git checkout"}
    status = _run("git", "status", "--porcelain", cwd=root, strip=False)
    return {
        "available": True,
        "commit": commit,
        "short": commit[:8],
        "branch": _run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=root),
        "committed_at": _run("git", "log", "-1", "--format=%cI", cwd=root),
        "dirty": bool(status),
        # Named, not just counted: "3 files changed" is not actionable, and the
        # list is short by construction on any tree worth publishing from.
        "dirty_files": _dirty_files(status),
    }


def _dirty_files(status: str | None) -> list[str] | None:
    """Paths out of `git status --porcelain`.

    The format is a fixed two-character status field, one space, then the path
    — so the path starts at index 3. A rename reads "R  old -> new"; the new
    name is the one that exists, so that is the one recorded.
    """
    if not status:
        return None
    paths = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        # Paths with spaces or oddities are quoted by git; keep them as given
        # rather than guessing at an unquoting rule.
        paths.append(path)
    return sorted(paths)[:20] or None


def environment_provenance(root: Path | None = None) -> dict:
    """The dependency set, hashed, plus the versions that do the arithmetic."""
    root = root or repo_root()
    lock = root / "uv.lock"
    lock_sha = None
    if lock.exists():
        lock_sha = hashlib.sha256(lock.read_bytes()).hexdigest()

    versions: dict[str, str | None] = {}
    for name in DECISIVE_PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None

    return {
        "python": platform.python_version(),
        "uv_lock_sha256": lock_sha,
        "packages": versions,
    }


def machine_provenance() -> dict:
    """What it ran on. Batching, and therefore the last bits of every vector,
    depends on how many devices there are."""
    gpus: list[dict] = []
    cuda = None
    try:
        import torch  # noqa: PLC0415 — optional, and only here

        cuda = torch.version.cuda
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "total_memory_gib": round(props.total_memory / 2**30, 1),
            })
    except Exception:  # noqa: BLE001 — a CPU-only box is a valid place to run
        pass

    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda": cuda,
        "gpus": gpus,
        "gpu_count": len(gpus),
        # A SLURM run is reproducible in a way a laptop run is not.
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "ci_pipeline": os.environ.get("CI_PIPELINE_ID"),
    }


def dataset_provenance(dataset_dir: Path) -> dict:
    """What the benchmark measured against.

    `stats.json` is written by the dataset builder and carries the counts; the
    terminology version comes from the dataset artifact's own metadata when the
    dataset was published as one (see `datasets.py`), and is absent for a
    locally built dataset — which is itself worth recording, because a local
    build is not comparable with a published one.
    """
    dataset_dir = Path(dataset_dir)
    record: dict[str, Any] = {"name": dataset_dir.name}

    stats = dataset_dir / "stats.json"
    if stats.exists():
        try:
            s = json.loads(stats.read_text())
            record["corpus_documents"] = s.get("corpus")
            record["queries"] = s.get("queries")
            record["primary_split"] = s.get("primary_split")
        except (OSError, json.JSONDecodeError):
            pass

    # Written by the publish step; absent for a dataset built on the spot.
    meta = dataset_dir / "dataset-metadata.json"
    if meta.exists():
        try:
            record["artifact"] = json.loads(meta.read_text())
        except (OSError, json.JSONDecodeError):
            record["artifact"] = None
    else:
        record["artifact"] = None
        record["built_locally"] = True
    # The bytes measured, published or not: what a comparison of two runs
    # pairs on (dev/bench.py compare), so rows of two different instruments
    # never meet as one.
    from retrieval_benchmark.datasets import content_digest

    record["content_sha256"] = content_digest(dataset_dir)
    return record


@dataclass
class PhaseTimer:
    """Named checkpoints through a run, in the same shape resmon emits.

    The index builder learned that where the time goes is not where anyone
    expects — embedding was 44% of its wall time and two single-threaded phases
    after it were 38%. The benchmark deserves the same visibility, and the
    cheapest way to get it is to say when each part started and stopped.
    """

    _marks: list[dict] = field(default_factory=list)
    _open: dict[str, float] = field(default_factory=dict)
    _t0: float = field(default_factory=time.monotonic)

    def start(self, label: str) -> None:
        self._open[label] = time.monotonic()

    def end(self, label: str) -> None:
        started = self._open.pop(label, None)
        if started is None:
            return
        self._marks.append({
            "phase": label,
            "seconds": round(time.monotonic() - started, 2),
        })

    def record(self) -> dict:
        return {
            "wall_seconds": round(time.monotonic() - self._t0, 2),
            "phases": list(self._marks),
        }


def run_provenance(
    *,
    dataset_dir: Path | None = None,
    execution: str = "in-process",
    extra: dict | None = None,
) -> dict:
    """The full record for one sweep.

    `execution` names how the numbers were produced — "in-process" (a
    sentence-transformer against a local corpus) or "search-service" (through
    the deployed system). It decides which facts are relevant, and the record
    omits the ones that are not rather than filling them with nulls that read
    as "unknown" when the truth is "does not apply".
    """
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution": execution,
        "benchmark": git_provenance(),
        "environment": environment_provenance(),
        "machine": machine_provenance(),
    }
    if dataset_dir is not None:
        record["dataset"] = dataset_provenance(dataset_dir)
    if extra:
        record.update(extra)
    return record


def project_version(root: Path | None = None) -> str | None:
    root = root or repo_root()
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        return None
    try:
        import tomllib  # noqa: PLC0415
    except ModuleNotFoundError:  # pragma: no cover — Python < 3.11
        return None
    try:
        return tomllib.loads(pyproject.read_text())["project"]["version"]
    except (OSError, KeyError, ValueError):
        return None


def have_git() -> bool:
    return shutil.which("git") is not None


__all__ = [
    "SCHEMA",
    "PhaseTimer",
    "dataset_provenance",
    "environment_provenance",
    "git_provenance",
    "machine_provenance",
    "project_version",
    "run_provenance",
]


if __name__ == "__main__":  # a quick look, without a sweep
    json.dump(run_provenance(), sys.stdout, indent=2)
    print()
