"""The embedding models this service can serve.

Until now there was exactly one: a module-level SapBERT loaded at import. That
made the multi-model index unusable end to end — the lucene index can carry an
``embedding.<model>.<variant>`` field per model, but a query could only ever be
embedded with the single model this service happened to hold, so asking another
model's field compared vectors from two different spaces.

Two properties matter here, and they pull in opposite directions:

* **Model identity must be knowable without loading anything.** search-service
  decides at startup which retrievers it can offer by comparing the model its
  index recorded for a vector field against the models this service reports. If
  reporting required instantiating every model, a ``GET /version`` would cost
  several GB of VRAM.
* **Weights must not be loaded until used.** A deployment may configure five
  models and query one.

Resolving a model from the registry is a cached download that yields a
``ModelRef`` — name, version, project and package_id — which IS the identity
published here; nothing about it needs the loaded model. So resolution happens
eagerly at startup
(cheap, and it fails fast on a bad spec) while ``EmbedderWrapper`` construction
is deferred to first use.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import TYPE_CHECKING, Callable, Optional

from gitlab_registry import GitLabConfig, load_model_from_gitlab_with_ref

if TYPE_CHECKING:
    from semsearch_embedding import EmbedderWrapper

log = logging.getLogger(__name__)


def make_embedder(*args, **kwargs) -> EmbedderWrapper:
    """core-lib's EmbedderWrapper, with sentence-transformers imported on first
    use by the thread that loads a model, not with this module (see
    main.load_reranker), one thread at a time (heavy_imports)."""
    with heavy_imports.LOCK:
        from semsearch_embedding import EmbedderWrapper

    return EmbedderWrapper(*args, **kwargs)

DEFAULT_PROJECT = "semantic-search/deployment/model-registry-manifest"


from . import gpus as gpu_probe
from . import footprints, heavy_imports, load_progress, pins, placement
from .device_plan import devices_for


class UnknownModelError(KeyError):
    """A model name that is not configured on this deployment."""


class EmbedderUnavailable(RuntimeError):
    """A configured model that could not be loaded, with the reason it could not.

    Distinct from UnknownModelError: the deployment DOES serve this model, it
    just is not usable right now. That distinction is the whole point — the
    caller of an unknown model made a mistake, and the caller of an unloadable
    one has met an operational fault that should be visible as such rather than
    as a 500 from deep inside an embedder.
    """

    def __init__(self, model: str, reason: str):
        super().__init__(f"embedding model {model!r} failed to load: {reason}")
        self.model = model
        self.reason = reason


class ResolvedModel:
    """A model resolved from the registry but not necessarily loaded."""

    def __init__(
        self,
        name: str,
        version: str,
        path: str,
        model_id: str,
        identity: dict,
    ):
        self.name = name
        self.version = version
        self.path = path
        # The registry ref's own fingerprint string, which EmbedderWrapper takes as its
        # model_id. Kept for that one use; what is PUBLISHED is the structured identity.
        self.model_id = model_id
        # How the registry identifies this model: name, version, project, package_id.
        # package_id is the part that matters -- it pins the exact upload, so "the same
        # model" re-uploaded is a different identity, which is the case a version string
        # alone cannot express.
        self.identity = identity
        #: Why the last load attempt failed, or None. Published on /version so a
        #: CUDA OOM is visible to a caller instead of only to whoever reads the
        #: SLURM job log.
        self._load_error: "str | None" = None
        self._embedder: Optional[EmbedderWrapper] = None
        #: unloaded | loading | ready | failed | unloading -- what the frontend
        #: shows next to the model while a load is in flight.
        self.state: str = "unloaded"
        #: The card it is on (`cuda:N`), once placed. None on CPU or unloaded.
        self.device: "str | None" = None
        #: Measured footprint on the card after the first successful load;
        #: until then the estimate from the weight files. Bytes.
        self.memory_bytes: "int | None" = None
        #: What the plan counts before a load: what the operator declared in
        #: the pin (EMBED_MODEL_MEMORY), else the figure the uploaded model
        #: carries itself (footprint.json), else what this model
        #: measured the last time it loaded on this hardware
        #: (footprints.remembered), else the weight files scaled to fp32 plus
        #: a context. The first three place a set right the first time; the
        #: file estimate was ~0.1 GiB high per model and, with the reranker's
        #: reserve counted while its bytes were also landing, sent stage's
        #: e5-large to a second pass.
        declared = footprints.declared(name)
        packaged = footprints.packaged(path)
        remembered = footprints.remembered(name, version)
        self.estimate_bytes: int = (
            declared
            or packaged
            or remembered
            or placement.need_bytes(placement.estimate_weights_bytes(path))
        )
        self.estimate_source: str = (
            "declared" if declared else "packaged" if packaged else "measured" if remembered else "files"
        )
        #: What the model was TOLD to take -- the pin's or the package's
        #: figure -- and, once it has loaded, the measured footprint against
        #: it (footprints.check): "ok", "over" or "under". A figure that has
        #: gone stale (another core-lib, another dtype) shows here rather
        #: than as a card the plan called full enough and was not.
        self.told_bytes: "int | None" = declared or packaged
        self.footprint_check: "str | None" = None
        self.footprint_deviation_bytes: "int | None" = None
        self.state_since: float = time.monotonic()
        self.load_seconds: "float | None" = None
        #: What measures the load while it runs (load_progress.WeightsRead,
        #: over the workers' reads of the weights); None otherwise.
        self._probe: "Callable[[], dict | None] | None" = None
        #: Set when the model is wanted but no card has room for it.
        self.waiting_reason: "str | None" = None

    @property
    def loaded(self) -> bool:
        return self._embedder is not None

    def progress(self) -> "dict | None":
        """The load's measured progress while it runs, else None."""
        return self.measure_load() if self.state == "loading" else None

    def measure_load(self) -> "dict | None":
        """The last load's measurement, whatever the state: the readiness
        step reads it until the step closes, which is after the model is
        ready (its footprint is measured and remembered in between)."""
        probe = self._probe
        if probe is None:
            return None
        try:
            return probe()
        except Exception:  # noqa: BLE001 - a measurement never breaks a status
            return None

    def status(self) -> dict:
        return {
            "model": dict(self.identity),
            "state": self.state,
            "loaded": self.loaded,
            "device": self.device,
            "memory_bytes": self.memory_bytes,
            "estimate_bytes": self.estimate_bytes,
            "estimate_source": self.estimate_source,
            "told_bytes": self.told_bytes,
            "footprint_check": self.footprint_check,
            "footprint_deviation_bytes": self.footprint_deviation_bytes,
            "seconds_in_state": round(time.monotonic() - self.state_since, 1),
            "load_seconds": self.load_seconds,
            "progress": self.progress(),
            **({"load_error": self._load_error} if self._load_error else {}),
            **({"waiting_reason": self.waiting_reason} if self.waiting_reason else {}),
        }


class EmbedderRegistry:
    """Every configured model, keyed by registry name.

    ``EMBED_MODELS`` is a comma-separated list of ``name@version``, each
    pinned (rerank/pins.py); the first entry is the default, mirroring the
    index builder's convention that ``models[0]`` fills the ``embedding``
    field. Unset or a model without a version is refused: a job states the
    models it serves.

    ``gpu_count`` defaults to 1, matching the ``EMBED_GPU_COUNT`` default in
    ``main``: the two are read together and drifting apart would make the
    service's behaviour depend on which one a caller went through. core-lib
    clamps it to the visible device count, so 1 on a CPU-only host means CPU.

    WHAT ``gpu_count`` MEANS WHEN THERE ARE SEVERAL MODELS. It is the number of
    GPUs this service may use, not the number each model gets. Models are
    SHARDED across them, one card each, round-robin — because the point of
    having five cards and five models is to host five models, not to hold five
    copies of every model.

    It used to be passed unchanged to every model, so N models on N GPUs meant
    N x N copies. Nothing noticed until an environment served more than one
    model for the first time: five models on five 11 GiB cards asked for 25
    copies, every card filled to ~9.5 GiB, and the model that happened to load
    last died with "CUDA out of memory. Tried to allocate 30.00 MiB. GPU 0 has
    9.31 MiB free". One card per model uses about 2 GiB of each instead.

    A model still gets more than one card when there are more cards than models
    — the remainder is dealt out round-robin — so a single-model deployment with
    gpu_count=4 still shards that model four ways, exactly as before.
    """

    def __init__(
        self,
        specs: Optional[str] = None,
        *,
        project: Optional[str] = None,
        gpu_count: int = 1,
        own_reservations: "dict[str, int] | None" = None,
        downloads: "load_progress.Downloaded | None" = None,
    ):
        #: Where each resolution reports the bytes it downloads (a pinned copy
        #: in the cache downloads none): main.py measures the "embedders"
        #: step with it.
        self._downloads = downloads
        self.project = project or os.environ.get("EMBED_MODEL_PROJECT", DEFAULT_PROJECT)
        self.gpu_count = gpu_count
        self._config = GitLabConfig.from_env()
        # One lock for all loads: two concurrent requests for the same unloaded
        # model would otherwise both build it and one would be thrown away, after
        # both had already claimed VRAM.
        self._lock = threading.Lock()

        raw = specs if specs is not None else os.environ.get("EMBED_MODELS", "")
        names = [s.strip() for s in raw.split(",") if s.strip()]
        if not names:
            raise ValueError("EMBED_MODELS resolved to an empty list")

        self._models: dict[str, ResolvedModel] = {}
        # Resolved at once, not one after another: each resolution is one
        # registry call on a cache hit (no bytes move), and three in a row
        # were the 2.6-2.9 s "resolving embedding models" step of stage's
        # 9 s boot -- the step every model's load waits for. Threads, joined
        # in configuration order so the default model and the served set keep
        # their order.
        from concurrent.futures import ThreadPoolExecutor

        parsed = [(spec.partition("@")[0], spec.partition("@")[2]) for spec in names]
        with ThreadPoolExecutor(max_workers=max(1, len(parsed))) as pool:
            resolved_all = list(
                pool.map(lambda nv: self._resolve(nv[0], nv[1]), parsed)
            )
        for resolved in resolved_all:
            self._models[resolved.name] = resolved
        self.default_name = next(iter(self._models))
        # THE SERVED SET. What /version lists, and therefore what search-service
        # offers retrievers for. Starts as everything configured -- the
        # behaviour every deployment had -- and is changed at runtime by
        # set_desired(): a model taken out is unloaded and disappears from
        # /version; one put in is resolved (if new), placed and loaded.
        self._desired: list[str] = list(self._models)
        self._listeners: list[Callable[[], None]] = []
        self._work: "queue.Queue[tuple[str, str] | None]" = queue.Queue()
        self._idle = threading.Event()
        #: Bytes this PROCESS is about to put on the first card -- the
        #: reranker while it loads beside the embedders -- so a placement
        #: made in the meantime does not hand them to a model. Keyed so a
        #: load that finishes releases only its own. The caller may hand in
        #: the dict (main.py does): the reranker's load and this registry's
        #: construction start at the same moment on two threads, and the
        #: reservation must not wait for the registry to exist.
        self._pending_own: dict[str, int] = own_reservations if own_reservations is not None else {}
        self._idle.set()
        self._worker = threading.Thread(target=self._run, name="model-loader", daemon=True)
        self._worker.start()
        log.info(
            "Embedding models configured: %s (default: %s)",
            list(self._models),
            self.default_name,
        )

    def _resolve(self, name: str, version: str) -> ResolvedModel:
        if not version:
            raise ValueError(f"{name} names no @version: every model is loaded at the version its pin names")
        log.info("Resolving embedding model %s@%s from %s", name, version, self.project)
        path, ref = load_model_from_gitlab_with_ref(
            model_name=name, version=version, project=self.project, config=self._config,
            pin=pins.pin_for(f"{name}@{version}"),
            progress=self._downloads.part() if self._downloads is not None else None,
        )
        identity = {
            "name": ref.name,
            "version": str(ref.version),
            "project": str(ref.project),
            "package_id": ref.package_id,
            # One sha256 over every file of the upload, as the registry hashes
            # them and the download was checked against (gitlab-registry-lib
            # files_digest): what a deployment pins and holds every copy of
            # the model to. The version names it; this says it is the bytes.
            "sha256": ref.sha256,
            **pins.origin(ref),
        }
        log.info("  %s ready at %s (package %s/-/packages/%s, sha256 %s, from %s%s)",
                 name, path, ref.project, ref.package_id, (ref.sha256 or "none")[:12],
                 ref.source, ", pinned" if ref.pin else "")
        return ResolvedModel(name, version, str(path), ref.fingerprint, identity)

    # ------------------------------------------------------------------ lookup

    def __contains__(self, name: str) -> bool:
        return name in self._desired

    @property
    def names(self) -> list[str]:
        """The served set, in configuration order."""
        return list(self._desired)

    @property
    def known(self) -> list[str]:
        """Every model this process has resolved, served or not."""
        return list(self._models)

    def identity(self, name: Optional[str] = None) -> dict:
        return dict(self._model(name).identity)

    def describe(self) -> dict:
        """What ``GET /version`` publishes. Loads nothing. Served models only."""
        return {
            "default_model": self.default_name,
            "models": {
                name: {
                    "model": dict(m.identity),
                    "loaded": m.loaded,
                    # The state is what search-service decides availability
                    # from: only "ready" can embed; the rest carry a reason.
                    "state": m.state,
                    "device": m.device,
                    **({"load_error": m._load_error} if m._load_error else {}),
                    **({"waiting_reason": m.waiting_reason} if m.waiting_reason else {}),
                }
                for name, m in self._models.items()
                if name in self._desired
            },
        }

    # ------------------------------------------------------------ dynamic set

    def status(self) -> dict:
        """What ``GET /models`` publishes: every known model and its state."""
        busy = [n for n, m in self._models.items() if m.state in ("loading", "unloading")]
        return {
            "default_model": self.default_name,
            "desired": list(self._desired),
            "busy": busy,
            "models": {name: m.status() for name, m in self._models.items()},
        }

    def subscribe(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Call ``listener`` on every state change; returns the unsubscribe."""
        self._listeners.append(listener)

        def off() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return off

    def _notify(self) -> None:
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:  # noqa: BLE001 - a listener must not stop the loader
                log.exception("model listener failed")

    def _set_state(self, model: ResolvedModel, state: str, **fields) -> None:
        model.state = state
        model.state_since = time.monotonic()
        for k, v in fields.items():
            setattr(model, k, v)
        self._notify()

    def set_desired(self, specs: list[str]) -> dict:
        """Make ``specs`` the served set: resolve the new, queue loads and
        unloads, and answer at once with the plan.

        Loads run on the worker thread, one at a time, so each footprint is
        measured on its own; the caller watches ``status()`` or the event
        stream. A model no card has room for stays in the set with a
        ``waiting_reason`` -- and the plan says how many cards the whole set
        would need, which is what a caller asks SLURM for.
        """
        wanted: list[str] = []
        errors: dict[str, str] = {}
        for spec in specs:
            spec = spec.strip()
            if not spec:
                continue
            name, _, version = spec.partition("@")
            if name not in self._models:
                try:
                    resolved = self._resolve(name, version)
                    self._models[resolved.name] = resolved
                    name = resolved.name
                except Exception as e:  # noqa: BLE001 - a bad name is the caller's, report it
                    errors[name] = f"{type(e).__name__}: {e}"
                    continue
            if name not in wanted:
                wanted.append(name)
        if not wanted and not errors:
            raise ValueError("the served set cannot be empty")

        previous = list(self._desired)
        with self._lock:
            if wanted:
                self._desired = wanted
                if self.default_name not in wanted:
                    self.default_name = wanted[0]
        to_unload = [n for n in previous if n not in self._desired]
        to_load = [n for n in self._desired if not self._models[n].loaded]

        cards = self._cards()
        for name in to_unload:
            self._models[name].waiting_reason = None
            self._work.put(("unload", name))
        for name in to_load:
            self._work.put(("load", name))
        if to_load or to_unload:
            self._idle.clear()
        self._notify()

        needs = [self._models[n].memory_bytes or self._models[n].estimate_bytes for n in self._desired]
        total = max((c.total_bytes for c in cards), default=0)
        return {
            "desired": list(self._desired),
            "loading": to_load,
            "unloading": to_unload,
            "errors": errors,
            "cards": len(cards),
            "cards_needed": placement.cards_needed(needs, total, self._reserved_bytes(cards)) if total else None,
        }

    def plan(self, specs: list[str], reserved_bytes: "int | None" = None) -> dict:
        """What ``specs`` would take, without changing anything.

        The answer a caller needs BEFORE restarting the job with a set: how
        many cards. Footprints measured in this process are used where known,
        estimates from the weight files otherwise (a model this process has
        never resolved is resolved now, which is a cached download, not a
        load). ``cards`` is what this job holds; ``cards_needed`` is what the
        set wants on cards of this size.

        ``reserved_bytes`` is what will sit on the first card whatever the
        embedders do -- the rerankers. Given, it replaces
        what THIS job happens to hold, which is the only honest answer when
        the caller is asking about a different set of rerankers: a page ticking
        a second reranker was told the card count for the one currently
        loaded, so it asked for one card and the job came back with everything
        packed onto it.
        """
        wanted: list[str] = []
        errors: dict[str, str] = {}
        for spec in specs:
            spec = spec.strip()
            if not spec:
                continue
            name, _, version = spec.partition("@")
            if name not in self._models:
                try:
                    resolved = self._resolve(name, version)
                    self._models[resolved.name] = resolved
                    name = resolved.name
                except Exception as e:  # noqa: BLE001
                    errors[name] = f"{type(e).__name__}: {e}"
                    continue
            if name not in wanted:
                wanted.append(name)
        cards = self._cards()
        total = max((c.total_bytes for c in cards), default=0)
        needs = {n: (self._models[n].memory_bytes or self._models[n].estimate_bytes) for n in wanted}
        reserved = self._reserved_bytes(cards) if reserved_bytes is None else reserved_bytes
        cards_needed = (
            placement.cards_needed(list(needs.values()), total, reserved) if total else None
        )
        # A set this job already holds whole needs no more cards than it is
        # on: the proof is running. The arithmetic is first-fit-decreasing
        # against a card less its headroom, and a set at the line comes out
        # a card higher than the loader, which placed each model against
        # the live free memory, needed -- stage 2026-09-17: four models, the
        # reranker and the translator (since removed) at 9.02 GiB on one 11 GiB card, the
        # plan wanting two for a capacity of 9.0, and the second card held
        # empty by every restart.
        # ... but only when the question is about THIS job. A caller that gave
        # its own reservation is asking about a different set of rerankers, and
        # what this job fits says nothing about that.
        if (
            reserved_bytes is None
            and cards_needed is not None
            and wanted
            and all(self._models[n].loaded for n in wanted)
        ):
            occupied = {
                int(m.device.split(":")[1])
                for m in (self._models[n] for n in wanted)
                if m.device and m.device.startswith("cuda:")
            }
            if cards:
                occupied.add(cards[0].cuda_index)  # the reranker's card, whatever else
            if occupied:
                cards_needed = min(cards_needed, len(occupied))
        return {
            "models": wanted,
            "errors": errors,
            "needs_bytes": needs,
            "cards": len(cards),
            "card_bytes": total or None,
            "cards_needed": cards_needed,
        }

    def preload(self, readiness=None) -> None:
        """Load every served model now and block until they are done.

        Part of startup, not after it: a job started FOR a set of models is
        not ready until it holds them, and each load is a readiness step of
        its own -- so slurm-proxy holds the first request while they load, and
        its event stream (hence the corner bubble) names each model as it goes
        onto its card. A model that fails to load completes its step with the
        failure in the wording and does not fail the service: the others still
        answer, and /models says what happened.

        SIDE BY SIDE, not one after another (2026-09-11). Every model is
        placed first, in configuration order, under the lock and against
        cards that already count what the earlier ones will take; then each
        builds on a thread of its own. Sequential, five models on stage took
        80 s of a 105 s boot; what a load costs is mostly a worker process
        coming up and reading weights, which five can do at once. The
        footprint is measured per worker process (``gpus.process_memory_
        bytes``), because the card's growth is now the sum of several loads.
        """
        for name in self._desired:
            if readiness is not None:
                readiness.add_step(f"model:{name}", f"loading {short(name)}")
        placed: list[tuple[ResolvedModel, list[str]]] = []
        with self._lock:
            for name in self._desired:
                model = self._models[name]
                if model.loaded:
                    continue
                devices = self._place(model)
                if devices is not None:
                    placed.append((model, devices))

        def build(model: ResolvedModel, devices: list[str]) -> None:
            key = f"model:{model.name}"
            if readiness is not None:
                readiness.describe(key, f"loading {short(model.name)} onto a card")
                readiness.measure(key, model.measure_load)
                readiness.begin(key)
            try:
                self._build(model, devices)
            finally:
                if readiness is not None:
                    readiness.describe(key, self._outcome(model))
                    readiness.complete(key)

        threads = [
            threading.Thread(target=build, args=(m, d), name=f"load-{short(m.name)}", daemon=True)
            for m, d in placed
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # A SECOND PASS, against what is measured (2026-09-16). The placement
        # above ran on estimates, and on cards from which the reranker's
        # reserve was still subtracted while its bytes were also landing on
        # them -- so a set that fits by the measured numbers can miss by the
        # planned ones. stage, with the reranker moved to fp32: BioLORD,
        # arctic and e5-large beside it measure 8.6 of 11 GiB, 2.4 free and
        # above the headroom, and e5-large got "no card has 2.3 GiB free" at
        # a moment the plan counted 9.4. Once every load is measured and
        # nothing is on its way onto the first card, whatever found no card
        # is placed again, one at a time so each is measured alone. A model
        # that still finds no card keeps its reason; nothing gets worse.
        unplaced = [
            self._models[n]
            for n in self._desired
            if not self._models[n].loaded and self._models[n].waiting_reason
        ]
        if unplaced:
            self._wait_for_own_reservations(timeout=OWN_RESERVATION_WAIT_SECONDS)
            for model in unplaced:
                with self._lock:
                    devices = self._place(model)
                if devices is not None:
                    placed.append((model, devices))
                    build(model, devices)
        # The ones that found no card (or were loaded already) still own a
        # step; say so and close it.
        if readiness is not None:
            for name in self._desired:
                model = self._models[name]
                if not any(m is model for m, _ in placed):
                    readiness.describe(f"model:{name}", self._outcome(model))
                    readiness.complete(f"model:{name}")

    def _outcome(self, model: ResolvedModel) -> str:
        if model.loaded:
            return f"{short(model.name)} on {model.device or 'the CPU'}"
        if model.waiting_reason:
            return f"{short(model.name)} not loaded — {model.waiting_reason}"
        return f"{short(model.name)} failed — {model._load_error or 'unknown'}"

    def wait_idle(self, timeout: "float | None" = None) -> bool:
        """Block until the loader has drained its queue (tests, mostly)."""
        return self._idle.wait(timeout)

    def _run(self) -> None:
        while True:
            item = self._work.get()
            if item is None:
                return
            op, name = item
            try:
                if op == "load":
                    with self._lock:
                        self._load(self._models[name])
                elif op == "unload":
                    with self._lock:
                        self._unload(self._models[name])
            except Exception:  # noqa: BLE001 - the state carries the error
                log.exception("model %s: %s failed", name, op)
            finally:
                if self._work.empty():
                    self._idle.set()

    def reserve_own(self, key: str, nbytes: int) -> None:
        """This process is about to load ``nbytes`` onto the first card
        (the reranker, which shares the card with the embedders and loads at
        the same time as they do). Until ``release_own`` the placement counts
        those bytes as taken, exactly as it counts a model whose workers are
        still coming up -- less what this process has put on the card since
        (``_own_pending_now``): the reserve used to be subtracted whole while
        the driver was already counting the bytes it stood for, and that
        double count is what sent stage's e5-large to a second pass."""
        with self._lock:
            self._pending_own[key] = max(0, int(nbytes))
            self._own_baseline = self._own_bytes_on_first_card()

    def _own_bytes_on_first_card(self) -> int:
        """What this process holds on the first card, per the driver."""
        try:
            cards = sorted(gpu_probe.free_bytes_by_cuda_index())
            if not cards:
                return 0
            per = gpu_probe.process_memory_bytes(cards[0]) or {}
            return int(per.get(os.getpid(), 0))
        except Exception:  # noqa: BLE001 - accounting must not fail a placement
            return 0

    def _own_pending_now(self) -> int:
        """The reserved bytes that are not on the card yet."""
        reserved = sum(self._pending_own.values())
        if not reserved:
            return 0
        landed = max(0, self._own_bytes_on_first_card() - getattr(self, "_own_baseline", 0))
        return max(0, reserved - landed)

    def release_own(self, key: str) -> None:
        """The load is on the card (the driver counts it now) or gave up."""
        with self._lock:
            self._pending_own.pop(key, None)

    def _wait_for_own_reservations(self, timeout: float) -> None:
        """Block until nothing this process is loading onto the first card is
        still only reserved (the reranker, mid-load), or ``timeout`` passes:
        a second placement against a reserve AND the bytes it stands for
        would count them twice, which is what the first pass had to accept."""
        deadline = time.monotonic() + timeout
        while self._pending_own and time.monotonic() < deadline:
            time.sleep(0.2)

    def _cards(self) -> list[placement.Card]:
        """The cards as the driver sees them, less what is on its way onto
        them: a model whose workers are still coming up has been placed but
        holds little or nothing yet, and a second placement must not be
        handed the same bytes. The same for what this process itself is
        loading onto the first card (``reserve_own``)."""
        cards = [
            placement.Card(idx, free, total)
            for idx, (free, total) in sorted(gpu_probe.free_bytes_by_cuda_index().items())
        ]
        own = self._own_pending_now()
        if cards and own:
            c = cards[0]
            cards[0] = placement.Card(c.cuda_index, max(0, c.free_bytes - own), c.total_bytes)
        for m in self._models.values():
            if m.state == "loading" and m.device:
                idx = int(m.device.split(":")[1])
                for i, c in enumerate(cards):
                    if c.cuda_index == idx:
                        need = m.memory_bytes or m.estimate_bytes
                        cards[i] = placement.Card(c.cuda_index, max(0, c.free_bytes - need), c.total_bytes)
        return cards

    def _reserved_bytes(self, cards: list[placement.Card]) -> int:
        """What sits on the first card regardless of any embedding model."""
        if not cards:
            return 0
        first = cards[0]
        on_first = sum(
            (m.memory_bytes or m.estimate_bytes)
            for m in self._models.values()
            if m.loaded and m.device == f"cuda:{first.cuda_index}"
        )
        return max(0, (first.total_bytes - first.free_bytes) - on_first) + self._own_pending_now()

    def _load(self, model: ResolvedModel) -> None:
        """Place and build one model, measuring what it took. Caller holds the lock."""
        if model.loaded or model.name not in self._desired:
            return
        devices = self._place(model)
        if devices is not None:
            self._build(model, devices)

    def _place(self, model: ResolvedModel) -> "list[str] | None":
        """Choose the model's card and mark it loading there, or record why
        no card takes it. Caller holds the lock; the card is reserved from
        here on (see ``_cards``)."""
        cards = self._cards()
        need = model.memory_bytes or model.estimate_bytes
        if cards:
            chosen = placement.place(cards, need)
            if chosen is None:
                needs = [self._models[n].memory_bytes or self._models[n].estimate_bytes for n in self._desired]
                wanted = placement.cards_needed(needs, cards[0].total_bytes, self._reserved_bytes(cards))
                self._set_state(
                    model,
                    "unloaded",
                    waiting_reason=(
                        f"no card has {need / 1024**3:.1f} GiB free for it; the served set "
                        f"needs {wanted} card(s) and this job holds {len(cards)}"
                    ),
                )
                return None
            devices = [f"cuda:{chosen}"]
        else:
            devices = self._devices_for(model.name)
        self._set_state(model, "loading", device=devices[0] if devices else None, waiting_reason=None)
        return devices

    def _build(self, model: ResolvedModel, devices: list[str]) -> None:
        """Bring the model's workers up on the devices ``_place`` chose.
        Runs without the lock -- several build at once during preload -- and
        touches shared state only through ``_set_state``."""
        started = time.monotonic()
        before = self._cards()
        # Whether the card's growth during this load could be this model's
        # alone (see _measure): checked now and again after, since a
        # neighbour can begin or finish meanwhile.
        alone = not self._loading_beside(model)
        try:
            # Measured while the workers come up: their reads of the weights,
            # by pid, as core-lib starts them (load_progress.WeightsRead). A
            # model without safetensors is refused here, before any card.
            workers: list = []
            reads = load_progress.WeightsRead(
                model.path, lambda: [p.pid for w in workers for p in getattr(w, "_procs", []) if p.pid]
            )
            # From the step's first second: "starting the loader · 0 of N"
            # while core-lib comes up, then the read, on the same figure.
            model._probe = reads.measure
            built = (
                make_embedder(model.path, model.model_id, devices=devices)
                if devices
                else make_embedder(model.path, model.model_id, gpu_count=self.gpu_count)
            )
            workers.append(built)
            # Bring the workers up now, so "ready" means the weights are on the
            # card and the first query does not pay for them.
            ensure = getattr(built, "_ensure_pool", None)
            if callable(ensure):
                ensure()
        except Exception as cause:  # noqa: BLE001 - reported, not raised
            model._probe = None
            model._load_error = f"{type(cause).__name__}: {cause}"
            log.error("Embedding model %s FAILED TO LOAD on %s: %s", model.name, devices, cause)
            self._set_state(model, "failed", device=None, load_seconds=round(time.monotonic() - started, 1))
            return
        # The probe stays while the footprint is measured below: the weights
        # are read and released by now, so it says "placing", not nothing.
        model._load_error = None
        model._embedder = built
        alone = alone and not self._loading_beside(model)
        measured = self._measure(built, before if alone else [], devices[0] if devices else None)
        self._set_state(
            model,
            "ready",
            memory_bytes=measured or model.memory_bytes,
            load_seconds=round(time.monotonic() - started, 1),
        )
        if measured:
            # For the next job: a measured footprint places the set right the
            # first time, where the file estimate needed a second pass.
            footprints.remember(model.name, model.version, measured, model.load_seconds)
            verdict = footprints.check(measured, model.told_bytes)
            model.footprint_check = verdict["check"]
            model.footprint_deviation_bytes = verdict["deviation_bytes"]
            if verdict["check"] not in (None, "ok"):
                log.warning(
                    "Embedding model %s holds %.2f GiB on %s, %s the %.2f GiB it was told to take (%s)",
                    model.name,
                    measured / 1024**3,
                    devices,
                    "more than" if verdict["check"] == "over" else "less than",
                    (model.told_bytes or 0) / 1024**3,
                    model.estimate_source,
                )
        log.info("Embedding model %s ready on %s in %.1fs", model.name, devices, model.load_seconds or 0)

    def _loading_beside(self, model: ResolvedModel) -> bool:
        """Is another model on its way onto the same card right now?"""
        return any(
            m is not model and m.state == "loading" and m.device == model.device
            for m in self._models.values()
        )

    def _measure(self, built, before: list[placement.Card], device: "str | None") -> "int | None":
        """What the model holds on its card: the sum over its worker
        processes when the driver accounts per process, else the card's
        growth since the load began -- and the caller passes no ``before``
        when that growth was not this model's alone, so the estimate stands
        rather than a neighbour's bytes being booked here. (Per-process
        accounting needs the worker's pid to be the one NVML sees: true in
        the job, whose singularity shares the host's pid namespace; not in a
        pod with a namespace of its own.)"""
        if not device:
            return None
        idx = int(device.split(":")[1])
        pids = {p.pid for p in getattr(built, "_procs", []) or [] if getattr(p, "pid", None)}
        per_process = gpu_probe.process_memory_bytes(idx) if pids else None
        if per_process is not None:
            held = sum(b for pid, b in per_process.items() if pid in pids)
            if held > 0:
                return held
        if not before:
            return None
        prior = next((c for c in before if c.cuda_index == idx), None)
        after = next((c for c in self._cards() if c.cuda_index == idx), None)
        if prior is None or after is None:
            return None
        delta = prior.free_bytes - after.free_bytes
        return delta if delta > 0 else None

    def _unload(self, model: ResolvedModel) -> None:
        """Close the model's workers and give the card back. Caller holds the lock."""
        if not model.loaded:
            self._set_state(model, "unloaded", device=None)
            return
        self._set_state(model, "unloading")
        embedder = model._embedder
        model._embedder = None
        try:
            close = getattr(embedder, "close", None)
            if callable(close):
                close()
        except Exception:  # noqa: BLE001 - it is gone either way
            log.exception("closing %s", model.name)
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        self._set_state(model, "unloaded", device=None)
        log.info("Embedding model %s unloaded", model.name)

    def embedder(self, name: Optional[str] = None) -> EmbedderWrapper:
        """The loaded embedder, loading it on first use.

        The same placement and bookkeeping as a load asked for through
        set_desired(), run inline: a query that arrives for a model nobody
        pre-loaded waits for it, once, and the frontend sees the same
        "loading on cuda:1" it would have seen from the panel.
        """
        model = self._model(name)
        if model._embedder is None:
            with self._lock:
                if model._embedder is None:
                    self._load(model)
            if model._embedder is None:
                reason = model._load_error or model.waiting_reason or "not loaded"
                raise EmbedderUnavailable(model.name, reason)
        return model._embedder

    def _devices_for(self, name: str) -> list[str]:
        """This model's share of the GPUs, from device_plan.devices_for."""
        try:
            import torch

            visible = torch.cuda.device_count()
        except Exception:
            return []
        ordered = list(self._models)
        index = ordered.index(name) if name in ordered else 0
        return devices_for(index, len(ordered), min(self.gpu_count, visible))

    def _model(self, name: Optional[str]) -> ResolvedModel:
        key = name or self.default_name
        if key not in self._desired:
            raise UnknownModelError(
                f"unknown model {key!r}; this deployment serves: {self.names}"
            ) from None
        return self._models[key]


#: How long preload's second pass waits for the reranker's reserve on the
#: first card to turn into measured bytes before placing again regardless.
OWN_RESERVATION_WAIT_SECONDS = 60.0

#: The part of a registry name people say. Mirrors the frontend's shortName.
SHORT_NAMES = {
    "cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large": "SapBERT",
    "FremyCompany-BioLORD-2023-M": "BioLORD",
    "intfloat-multilingual-e5-small": "e5-small",
    "intfloat-multilingual-e5-large-instruct": "e5-large",
    "Snowflake-snowflake-arctic-embed-l-v2.0": "arctic",
}


def short(name: str) -> str:
    return SHORT_NAMES.get(name, name)
