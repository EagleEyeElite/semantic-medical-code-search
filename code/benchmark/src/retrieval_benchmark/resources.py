"""What the machine and the services were doing while the sweep ran.

Two sources, on one time axis, in one directory (sweep.py --resources DIR):

  the machine    the cluster's `slurm-monitor` (cluster
                 tooling): the job's own cgroup -- CPU, memory, IO -- and every
                 card through nvidia-smi, sampled on the node, from outside
                 the processes it measures. the cluster launcher starts it
                 around the sweep; it writes DIR/samples.jsonl.
  the services   what the search-service and the embed/rerank service say
                 about themselves (their /metrics): the only source that can
                 say WHOSE work a busy card was -- "embedding, at 4.1 ms per
                 term". Polled here, into DIR/services.jsonl.

and the sweep's own phases, appended to DIR/events.jsonl -- the file
slurm-monitor's trace and summary read too.

The figure is slurm-monitor's (`slurm-monitor plot DIR`), the same one the
index build publishes. What only the sweep can add to it -- the services'
work, the sweep's own process -- write_series() puts in DIR/series.jsonl, the
monitor's format for a job's own curves; the monitor draws them, it does not
need to know what they mean.

Until 2026-10-14 this module sampled the machine itself (psutil, nvidia-smi,
the job cgroup, torch), and later merged the monitor's samples into that
sampler's row shape (resources.jsonl) for a figure of its own. Runs published
before then carry that resources.jsonl; runs after it the monitor's files.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ResourceLog:
    """The sweep's phase events and the services' readings."""

    events: list[dict] = field(default_factory=list)
    services: list[dict] = field(default_factory=list)

    def mark(self, label: str, kind: str = "point") -> None:
        self.events.append({"t": time.time(), "label": label, "kind": kind})

    def write(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # APPENDED: slurm-monitor owns events.jsonl in this directory too.
        with (out_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            for row in self.events:
                fh.write(json.dumps(row) + "\n")
        with (out_dir / "services.jsonl").open("w", encoding="utf-8") as fh:
            for row in self.services:
                fh.write(json.dumps(row) + "\n")
        write_series(out_dir)


class ServicePoller:
    """A background thread polling each service's /metrics -- and this process's
    own CPU, memory and torch reservation -- into a ResourceLog.

    Never raises into the sweep: a benchmark that fell over because a metrics
    endpoint did not answer would be a poor trade."""

    def __init__(self, log: ResourceLog, services: "dict[str, str]", interval: float = 1.0):
        self.log = log
        # {name: metrics url}. Given by the caller, which knows where the stack
        # it started is listening (the cluster launcher picks the ports at run time).
        self.services = services
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval * 3)

    def __enter__(self) -> "ServicePoller":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                row: dict = {"t": time.time(), "self": _own_process()}
                readings = _service_metrics(self.services) if self.services else {}
                if readings:
                    row["services"] = readings
                self.log.services.append(row)
            except Exception:
                continue


def _own_process() -> dict:
    """This process, as only it can see itself: its CPU time, its resident
    memory, and -- when it embeds in-process -- what torch reserved on each
    card. The monitor sees the job; a sweep that is a network client should
    be able to show that it is one (nearly nothing), and an in-process sweep
    what it took."""
    import os

    out: dict = {}
    t = os.times()
    out["cpu_s"] = t.user + t.system + t.children_user + t.children_system
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            out["rss"] = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    import sys

    torch = sys.modules.get("torch")  # only if the sweep already loaded it
    if torch is not None:
        try:
            if torch.cuda.is_available():
                out["reserved"] = {str(i): torch.cuda.memory_reserved(i)
                                   for i in range(torch.cuda.device_count())}
        except Exception:
            pass
    return out


def _service_metrics(endpoints: "dict[str, str]") -> dict:
    """What each service says about itself, this second.

    Counters, not gauges: every service reports monotonic totals, so a reader
    differences consecutive samples -- and a failed poll writes nothing rather
    than a zero, which would read as a reset that never happened. 0.5 s is the
    timeout: an endpoint that cannot answer in half a second is itself the
    finding, and blocking on it would distort the series being collected.
    """
    import urllib.request

    out: dict = {}
    for name, url in endpoints.items():
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                out[name] = json.loads(response.read().decode("utf-8"))
        except Exception:
            continue
    return out


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


#: The services' phases drawn, as (service, phase): where the sweep's wall time
#: went -- embedding and reranking on the GPU service, retrieval and the query
#: embedding in the search-service.
SERVICE_PHASES = (
    ("rerank-service", "embed_batch"),
    ("rerank-service", "rerank"),
    ("search-service", "retrieve"),
    ("search-service", "embed"),
)
SERVICES_PANEL = "services at work"
OWN = "the sweep's own process"


def series(directory: Path) -> list[dict]:
    """The sweep's own curves for the monitor's figure, from DIR/services.jsonl:

      SERVICES_PANEL   each service phase's work per second of wall clock (its
                       monotonic total_ms, differenced: how many were running at
                       once -- the card was busy, this says WHOSE work it was)
      cpu, memory      the sweep's own process, beside the job's cgroup
      GPU memory the sweep itself reserved
                       torch, per card, when the sweep embeds in-process

    A curve that is zero throughout is left out: a through-service sweep holds
    no GPU memory, and a flat line would be a claim the figure need not make.
    """
    rows = sorted(_read_jsonl(Path(directory) / "services.jsonl"), key=lambda r: r["t"])
    out: list[dict] = []
    previous_total: dict = {}   # (service: phase) -> (total_ms, t)
    previous_own = None
    signal: dict = {}
    for r in rows:
        t = r["t"]
        work = {}
        for service, phase in SERVICE_PHASES:
            total = ((((r.get("services") or {}).get(service) or {}).get("phases") or {})
                     .get(phase) or {}).get("total_ms")
            if total is None:
                continue
            key = f"{service}: {phase}"
            if key in previous_total:
                total_before, t_before = previous_total[key]
                if t > t_before:
                    work[key] = max(0.0, (total - total_before) / 1000.0 / (t - t_before))
            previous_total[key] = (total, t)
        own = r.get("self") or {}
        cpu = None
        if previous_own and "cpu_s" in own and "cpu_s" in previous_own and t > previous_own["t"]:
            cpu = (own["cpu_s"] - previous_own["cpu_s"]) / (t - previous_own["t"])
        if own:
            previous_own = dict(own, t=t)
        reserved = {f"GPU {d}": v / 2 ** 30 for d, v in (own.get("reserved") or {}).items()}
        for panel, unit, values in (
            (SERVICES_PANEL, "s of work per s", work),
            ("cpu", "cores", {OWN: cpu} if cpu is not None else {}),
            ("memory", "bytes", {OWN: own["rss"]} if own.get("rss") is not None else {}),
            ("GPU memory the sweep itself reserved", "GiB", reserved),
        ):
            if values:
                out.append({"t": t, "panel": panel, "unit": unit, "values": values})
                for label, v in values.items():
                    signal[(panel, label)] = signal.get((panel, label)) or bool(v)
    # Drop the curves that never left zero.
    for row in out:
        row["values"] = {k: v for k, v in row["values"].items() if signal.get((row["panel"], k))}
    return [row for row in out if row["values"]]


def write_series(directory: Path) -> int:
    """series() into DIR/series.jsonl, where `slurm-monitor plot` reads it; the
    number of lines."""
    rows = series(directory)
    (Path(directory) / "series.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python -m retrieval_benchmark.resources <resources-dir>   (writes <dir>/series.jsonl)")
    print(f"{write_series(Path(sys.argv[1]))} lines -> {sys.argv[1]}/series.jsonl")
