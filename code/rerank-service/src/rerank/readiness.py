"""Startup progress, and what to answer while it is still happening.

This service used to build everything it needs at module import: the
reranker (Qwen onto the GPU) and the embedding registry
(resolved from the model registry, over the network). uvicorn therefore did
not bind until all of it had finished, which had one appealing property — a
socket that answers is a service that works — and two bad ones:

  * Nothing could report progress, because nothing was listening to ask. A
    cold start was a closed port for minutes, and the only thing any caller
    could say about it was "connection refused".
  * slurm-proxy's readiness probe was right by accident. It accepted any
    non-5xx, including the 404 from a service with no /healthz at all; that
    only worked because the port did not open until loading was done.

So the server now binds first and loads in the background, and this module is
what makes that safe: it tracks which step is running and lets every endpoint
refuse work it cannot do yet, precisely and honestly.

WHY 503 AND NOT A STREAM
------------------------
The alternative was to hold each request open until the models were ready and
stream progress down it. It is rejected on purpose:

  * It hides a wait inside a request that cannot describe itself. A caller
    watching bytes trickle has no way to distinguish "loading, 40s in" from
    "wedged" without inventing a protocol on top.
  * It pins a connection and a worker per waiting caller, for minutes, for
    something no caller can act on.
  * slurm-proxy ALREADY holds requests during a cold start
    (`startup_timeout`), so this would be a second, competing wait for the
    same event, with two timeouts to reconcile.

503 with `Retry-After` says the true thing in the protocol's own vocabulary:
temporarily unavailable, come back. Progress lives on the control plane —
`GET /healthz` here, and slurm-proxy's `/admin/events` above it — where it can
be subscribed to once and watched by anyone, instead of being smuggled into
every data request.

502 would be wrong: it means an upstream failed. Nothing upstream of this
service has failed; it is this service that is not ready.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Step:
    key: str
    #: What to tell a human waiting on it.
    detail: str
    done: bool = False
    seconds: float | None = None
    #: What measures the step while it runs (rerank/load_progress.py): a
    #: callable answering ``{"phase", "done_bytes", "total_bytes"}`` or None.
    #: There is no expected duration and no percentage from the clock: a step
    #: nothing can count shows how long it has been running, and that is all.
    probe: Callable[[], dict | None] | None = None
    #: When ``begin`` was called, None until then. Per step, because the
    #: served models load side by side: several steps run at once, each on
    #: its own clock.
    started: float | None = None
    #: The phase the probe last answered (None: no figure), and since when --
    #: so a step says how long ITS CURRENT PHASE has run, not only the step:
    #: "starting the loader · 0 of 282 MiB" reads 0 s when the loader starts,
    #: after twenty seconds of waiting for the load before it. Kept by the
    #: process doing the load rather than by whoever watches: a page opened
    #: mid-phase, or a relay that restarted, would count from when IT first
    #: looked -- and kept whether or not anyone looks: the Readiness samples
    #: its running steps itself (SAMPLE_SECONDS), from the moment one begins.
    #: Stamped on the first snapshot instead, a phase began when the first
    #: watcher arrived: on int the job's first frame, 8 s in, said "starting
    #: the loader · 0.5 s" of a loader that had been starting for 7.7 s.
    phase: str | None = None
    phase_started: float | None = None

    @property
    def running(self) -> bool:
        return self.started is not None and not self.done


#: How often a running step's probe is read for its phase clock, watched or not.
SAMPLE_SECONDS = 0.25


class Readiness:
    """Ordered startup steps, and the current position in them.

    Thread-safe because loading runs on a worker thread while the event loop
    serves /healthz from the same object.
    """

    def __init__(self, steps: list[tuple[str, str]]) -> None:
        self._lock = threading.Lock()
        self._sampler: threading.Thread | None = None
        self._steps = [Step(key, detail) for key, detail in steps]
        self._current = 0
        self._started = time.monotonic()
        self._step_started = self._started
        #: When the last step completed: the boot's length is fixed from then
        #: on. Computed from the clock on every snapshot, `startup_seconds`
        #: was the uptime, and /system said "ready to serve 1050 s total".
        self._ready_at: float | None = None
        #: The step that finished most recently; the loading line leads with it.
        self._last_done: Step | None = None
        self._error: str | None = None
        # Told on every change, outside the lock: the /events stream pokes its
        # subscribers so a step's begin, completion or rewording reaches a
        # watcher when it happens, not on the next probe.
        self._listeners: list = []

    def subscribe(self, listener) -> None:
        with self._lock:
            self._listeners.append(listener)

    def unsubscribe(self, listener) -> None:
        with self._lock:
            self._listeners = [l for l in self._listeners if l is not listener]

    def _notify(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:  # noqa: BLE001 - a watcher must not break a load
                pass

    # ── driving it ─────────────────────────────────────────────────────────

    def add_step(self, key: str, detail: str) -> None:
        """Append a step that was not known when the list was written -- one
        per served model, decided at runtime -- so a load is part of "ready"
        and reported like any other step."""
        with self._lock:
            if all(st.key != key for st in self._steps):
                self._steps.append(Step(key, detail))
        self._notify()

    def measure(self, key: str, probe: Callable[[], dict | None] | None) -> None:
        """What measures the step from now on (None: nothing does). Read on
        every snapshot while the step runs."""
        with self._lock:
            for st in self._steps:
                if st.key == key:
                    st.probe = probe
                    break
        self._sample()
        self._notify()

    def describe(self, key: str, detail: str) -> None:
        """Reword a step once more is known (which card a model landed on)."""
        with self._lock:
            for st in self._steps:
                if st.key == key:
                    st.detail = detail
                    break
        self._notify()

    def begin(self, key: str) -> None:
        with self._lock:
            for i, step in enumerate(self._steps):
                if step.key == key:
                    self._current = i
                    self._step_started = time.monotonic()
                    step.started = self._step_started
                    step.phase, step.phase_started = None, step.started
                    break
        self._sample()
        self._start_sampler()
        self._notify()

    def complete(self, key: str) -> None:
        with self._lock:
            for step in self._steps:
                if step.key == key:
                    step.done = True
                    step.probe = None
                    # Its own clock; a step completed without begin (a model
                    # that found no card) counts from the last begun step.
                    since = step.started if step.started is not None else self._step_started
                    step.seconds = round(time.monotonic() - since, 1)
                    self._last_done = step
                    break
            if self._ready_at is None and all(s.done for s in self._steps):
                self._ready_at = time.monotonic()
        self._notify()

    def _sample(self) -> None:
        """Read every running step's probe now, for its phase clock alone."""
        with self._lock:
            now = time.monotonic()
            for step in self._steps:
                if step.running:
                    _in_phase(step, _measured(step), now)

    def _start_sampler(self) -> None:
        """Sample while anything runs, so a phase's beginning is stamped when
        it happens rather than when someone first asks. Ends with the load."""
        with self._lock:
            if self._sampler is not None and self._sampler.is_alive():
                return
            self._sampler = threading.Thread(target=self._sample_while_loading, name="readiness-sampler", daemon=True)
            self._sampler.start()

    def _sample_while_loading(self) -> None:
        while True:
            time.sleep(SAMPLE_SECONDS)
            with self._lock:
                if self._error is not None or not any(s.running for s in self._steps):
                    return
            self._sample()

    def fail(self, message: str) -> None:
        with self._lock:
            self._error = message
        self._notify()

    # ── reading it ─────────────────────────────────────────────────────────

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._error is None and all(s.done for s in self._steps)

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._error is not None

    def snapshot(self) -> dict:
        """The body of /healthz, ready or not.

        `detail` is deliberately the top-level, human-readable field: it is
        what slurm-proxy relays into its own event stream, and from there onto
        a page someone is watching. Everything else is for machines.
        """
        with self._lock:
            done = sum(1 for s in self._steps if s.done)
            total = len(self._steps)
            if self._error is not None:
                return {
                    "status": "failed",
                    "detail": self._error,
                    "step": done,
                    "of": total,
                    "steps": self._step_list(),
                    "uptime_seconds": round(time.monotonic() - self._started, 1),
                }
            if done == total:
                return {
                    "status": "ready",
                    "detail": "ready",
                    "step": total,
                    "of": total,
                    "steps": self._step_list(),
                    "startup_seconds": round((self._ready_at or time.monotonic()) - self._started, 1),
                    "uptime_seconds": round(time.monotonic() - self._started, 1),
                }
            now = time.monotonic()
            # The step to headline: of those running, the one begun first.
            # With one step running (every step but the models) that is
            # simply the current.
            running = [s for s in self._steps if s.running]
            current = min(running, key=lambda s: s.started) if running else self._steps[self._current]
            in_step = now - (current.started if current.started is not None else self._step_started)
            figure = _measured(current)
            detail = current.detail
            if len(running) > 1:
                detail = f"{current.detail} (+{len(running) - 1} more loading)"
            # A new line of the transcript appears when a step finishes (the
            # "+N more" drops by one), and it used to name only what was still
            # running, so a reader watching "loading BioLORD (+3 more)" become
            # "loading BioLORD (+2 more)" could not tell which model had just
            # landed. The line leads with what finished (Conrad, 2026-09-17).
            last = self._last_done
            if last is not None and last.done:
                detail = f"{_finished(last)} · {detail}"
            return {
                "status": "loading",
                "detail": detail,
                "step": done + 1,
                "of": total,
                "current": current.key,
                "running": [s.key for s in running],
                "seconds_in_step": round(in_step, 1),
                "seconds_in_phase": _in_phase(current, figure, now),
                "progress": figure,
                "steps": self._step_list(now),
                "uptime_seconds": round(now - self._started, 1),
            }

    def _step_list(self, now: float | None = None) -> list[dict]:
        now = time.monotonic() if now is None else now
        out = []
        for s in self._steps:
            entry = {
                "key": s.key,
                "detail": s.detail,
                "done": s.done,
                "seconds": s.seconds,
                "running": s.running,
                # When it began, on the process's clock, so a reader can tell
                # from the finished list whether steps ran side by side: two
                # whose [started, started + seconds] overlap did.
                "started_seconds": (
                    round(s.started - self._started, 1) if s.started is not None else None
                ),
            }
            # Each running step carries its own measurement, so a watcher can
            # draw one bar per model while several load at once.
            if s.running:
                figure = _measured(s)
                entry["seconds_in_step"] = round(now - s.started, 1)
                entry["seconds_in_phase"] = _in_phase(s, figure, now)
                entry["progress"] = figure
            out.append(entry)
        return out


def _measured(step: Step) -> dict | None:
    """The step's probe, read now; None when nothing measures it or the
    probe fails (a measurement must never break a snapshot)."""
    if step.probe is None:
        return None
    try:
        return step.probe()
    except Exception:  # noqa: BLE001
        return None


def _in_phase(step: Step, figure: dict | None, now: float) -> float:
    """Seconds since the step's current phase began: the phase its figure
    names, or no figure at all (the registry being asked, before anything is
    counted). A new phase starts the clock again; more bytes in the same
    phase do not. Called under the Readiness lock, which is what makes the
    clock on the step safe to move."""
    phase = figure.get("phase") if isinstance(figure, dict) else None
    if step.phase_started is None or phase != step.phase:
        step.phase, step.phase_started = phase, now
    return round(now - step.phase_started, 1)


def _finished(step) -> str:
    """The step's detail, as a thing that happened: "loading BioLORD onto a
    card" becomes "loaded BioLORD onto a card"; a step re-described with its
    outcome ("BioLORD on cuda:0") reads "loaded BioLORD on cuda:0"; an outcome
    that is not a load ("... not loaded -- no card") is left as it is."""
    d = str(step.detail or step.key)
    low = d.lower()
    if low.startswith("loading "):
        return "loaded " + d[len("loading "):] + (f" in {step.seconds}s" if step.seconds else "")
    if low.startswith("resolving "):
        return "resolved " + d[len("resolving "):]
    if "not loaded" in low or "failed" in low or "no " in low:
        return d
    return "loaded " + d + (f" in {step.seconds}s" if step.seconds else "")


class NotReady(Exception):
    """Raised by an endpoint that cannot do its job yet.

    Carries the readiness snapshot so the handler can answer 503 with the same
    progress /healthz would report — a caller that gets refused should not have
    to make a second request to find out why.
    """

    def __init__(self, snapshot: dict) -> None:
        super().__init__(snapshot.get("detail", "not ready"))
        self.snapshot = snapshot
