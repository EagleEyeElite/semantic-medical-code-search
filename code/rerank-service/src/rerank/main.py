import asyncio
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
import json
import queue
import threading
import time

from pydantic import BaseModel
from typing import Optional
from semsearch_embedding import core_lib_info, prepare_workers
from semsearch_embedding.render import QUERY_TEMPLATES

from gitlab_registry import GitLabConfig, load_model_from_gitlab_with_ref
from rerank.core_lib_guard import require_core_lib
from . import load_progress, models, pins
from .models import EmbedderRegistry, EmbedderUnavailable, UnknownModelError
from .readiness import NotReady, Readiness
from typing import TYPE_CHECKING, List
from .embedding import embed_batch
from . import footprints
from . import heavy_imports
from . import gpus as gpu_probe
from . import metrics
from . import push

#: Callables to tell when a model or a card changes, registered before the
#: registry exists (the pusher starts with the app; the registry after).
_pokers: list = []
from .schemas import RerankResponse, RerankRequest, RerankedItem

load_dotenv()

log = logging.getLogger("rerank.main")

# ── startup ────────────────────────────────────────────────────────────────
#
# Everything below used to be built at import, which meant the server did not bind
# until it was finished: a cold start was a closed port for minutes and no
# caller could learn anything about it. The server now binds first and loads in
# the background; see readiness.py for why the answer while loading is a 503
# and not a held-open stream.
#
# TWO LOADS, SIDE BY SIDE (2026-09-13). The reranker and the embedding models
# are independent: the reranker is a weight load into this process, the
# embedders worker processes forked from the preloaded server. They used to
# run one after another and the boot was their sum. Now each runs on a thread
# of its own from the first moment, and the boot is the longer of them. (A
# third, the opus-mt-de-en translator, was removed on 2026-11-10: no query had
# been translated for months -- search-service embeds every query as given.)
# Resolving the embedding registry still comes before the models' preload (it
# is what names them), but no longer before the reranker.
#
# The one thing the two share is the first card: the reranker loads onto
# it in this process while the embedders are being PLACED onto it from
# their estimates, and a placement made before the reranker's bytes are on
# the card would hand them to a model. So the reranker's expected footprint
# is reserved with the registry first (``reserve_own``) and released once it
# is loaded and the driver counts it.
#
# What a step reports while it runs is measured (load_progress.py): bytes
# downloaded, bytes of weights read. There is no expected duration.
readiness = Readiness(
    [
        ("embedders", "resolving embedding models from the model registry"),
        ("reranker", "loading the reranking model onto the GPU"),
    ]
)

if TYPE_CHECKING:
    from .reranker import RerankerWrapper


# torch, transformers and sentence-transformers are imported by the load
# threads, on first use, and not with this module: importing them is 8-10 s
# of CPU, and the port this process
# serves on is bound only once the module is imported. Until it is, the job
# publishes no endpoint, slurm-proxy has nothing to hand over to, and no
# load starts -- the job showed "the container is starting" for 14 s of a
# 25 s start (stage, 2026-10-19). Imported here, by name, so the tests can
# put stand-ins in their place.
def load_reranker(path: str) -> "RerankerWrapper":
    with heavy_imports.LOCK:
        from .reranker import load_reranker as load

    return load(path)


#: The loaded rerankers, by bare registry name. A name in RERANK_NAMES that is
#: not in here yet is still loading; one that never arrives failed, and the
#: readiness snapshot says why.
rerankers: "dict[str, RerankerWrapper]" = {}
#: Where _resolve_registry_model() put each own-tenant's weights, by kind
#: ("reranker:<name>"). Empty until it runs for that kind.
_registry_paths: dict[str, str] = {}
#: The same kinds' registry digest (ModelRef.sha256, one sha256 over every
#: file of the upload), published beside the model's name.
_registry_sha256: dict[str, "str | None"] = {}
#: And where their bytes came from (pins.origin): {"source"}.
_registry_origin: dict[str, dict] = {}

#: One model into memory at a time, for the models this PROCESS loads itself
#: (the rerankers).
#:
#: transformers' loader is not thread-safe where it matters: `device_map` goes
#: through accelerate, which materialises a model on the meta device and copies
#: the weights in, and two of those running at once can leave one of them on
#: meta. The symptom is "Cannot copy out of meta tensor; no data!" (int job
#: 11684, 2026-09-16; on 2026-09-23 a second model loading beside the reranker
#: in this process -- the translator, removed since -- failed int's job on all
#: three of the reranker's attempts).
#:
#: The lock is only around construction, not around resolving: the downloads are
#: I/O, they are the slow part, and they are safe to overlap. The embedders are
#: in worker processes and are not affected by any of this.
_own_load_lock = threading.Lock()
embedders: Optional[EmbedderRegistry] = None

# A comma-separated list of model-registry specs, like EMBED_MODELS -- NOT
# HuggingFace ids, and not one model.
#
# It was RERANK_MODEL, a single spec, which made "which reranker" a property of
# the job rather than of a request: comparing two rerankers on one query meant
# restarting the job between them, and nothing could hold the two answers side
# by side. A job serves the set it was asked for now, and /rerank picks one per
# request; the first is what a request that names none gets.
#
# Empty, "none" or "off" is a job with no reranker at all, which is what the
# frontend's ticks send when every reranker is turned off.
_RERANK_MODELS_RAW = os.environ.get("RERANK_MODELS", "").strip()
#: Empty when the deployment runs without a reranker.
#: The specs this job serves, in order; empty for a job without a reranker.
#: Each name appears once -- two specs of one model would be one wrapper under
#: two names, and the second would silently win.
RERANK_SPECS: list[str] = (
    []
    if _RERANK_MODELS_RAW.lower() in ("", "none", "off")
    else list(dict.fromkeys(x.strip() for x in _RERANK_MODELS_RAW.split(",") if x.strip()))
)
#: The rerankers this DEPLOYMENT allows, from rerank.rerankers in
#: values/<env>.yaml via register-rerank.sh. A job may be asked for any subset
#: of these and nothing else.
#:
#: The allowed set lives in the registered slurm profile, which CI writes; the
#: set a job actually loads comes from a restart, which anyone with the proxy
#: can ask for. Without this the second could name a model the deployment never
#: offered -- one with no declared footprint to plan the load against or check
#: it afterwards, and no row on /system to show it. Empty means no restriction
#: was registered, which is itself refused below: a deployment that does not
#: say what it allows has not said.
_RERANK_ALLOWED_RAW = os.environ.get("RERANK_MODELS_ALLOWED", "").strip()
RERANK_ALLOWED: list[str] = [
    x.strip() for x in _RERANK_ALLOWED_RAW.split(",") if x.strip()
]

#: The bare registry name of each, in the same order. This is the ID: what
#: /rerank selects by, what search-service derives its stage ids from, and what
#: EMBED_MODEL_MEMORY is keyed by -- a footprint is a property of the model, not
#: of the upload pinned. The specs keep their @version, because that is the
#: identity /version publishes.
RERANK_NAMES: list[str] = [spec.partition("@")[0] for spec in RERANK_SPECS]
#: What a request that names no reranker gets.
RERANK_DEFAULT: Optional[str] = RERANK_NAMES[0] if RERANK_NAMES else None


def _rerank_spec(name: str) -> Optional[str]:
    """The full spec for a bare name, or None when this job does not serve it."""
    for spec, bare in zip(RERANK_SPECS, RERANK_NAMES):
        if bare == name:
            return spec
    return None

#: What the reranker is expected to take on the first card while it loads,
#: when its weights cannot be sized beforehand: Qwen3-Reranker-0.6B in fp32
#: (reranker.py says why fp32) is 2.2 GiB of weights plus this process's
#: CUDA context.
RERANKER_RESERVE_FALLBACK_BYTES = 3 * 1024**3

#: Bytes this process is about to put on the first card, by what for. Read
#: by the embedder registry's placement (models.py ``_cards``) so a model is
#: not handed the bytes the reranker is loading into at the same moment.
_own_on_first_card: dict[str, int] = {}


#: What each reranker takes, worked out once each: the
#: status frame asks twice a second while models load.
_own_footprints: dict[str, dict] = {}


def _resolve_registry_model(kind: str, spec: str, step: Optional[str] = None) -> str:
    """A model this process loads itself, from the GitLab model registry.

    ``spec`` is ``name@version`` -- the same shape as an entry of EMBED_MODELS,
    because it names the same kind of thing. Until 2026-09-23 the reranker (and
    the translator, removed since) were HuggingFace ids and were the only models
    in this process that did not come from the registry: the embedders resolved
    through ``load_model_from_gitlab_with_ref`` while these called
    ``from_pretrained`` on a Hub name, so they depended on the Hub being
    reachable from a GPU node and on whatever that node's Hub cache held, and
    nothing downstream could say WHICH weights had answered. One resolution
    path now, one cache verified against the registry's sha256, and each
    model's footprint.json travels with its weights.

    Returns the local path, which is what the wrapper reads. The NAME stays the
    spec: that is the identity /version, /models and the deployment's pins use.

    ``step``: the readiness step to measure the download on (bytes received
    against the registry's listed sizes); a pinned copy in the cache
    downloads nothing and the step shows no bar meanwhile.
    """
    cached = _registry_paths.get(kind)
    if cached is not None:
        return cached
    name, _, version = spec.partition("@")
    project = os.environ.get("EMBED_MODEL_PROJECT", models.DEFAULT_PROJECT)
    log.info("Resolving %s %s@%s from %s", kind, name, version, project)
    received = load_progress.Downloaded()
    if step:
        readiness.measure(step, received.measure)
    path, ref = load_model_from_gitlab_with_ref(
        model_name=name, version=version, project=project, config=GitLabConfig.from_env(),
        pin=pins.pin_for(f"{name}@{version}"), progress=received,
    )
    if step:
        readiness.measure(step, None)
    log.info("  %s ready at %s (package %s/-/packages/%s, sha256 %s, from %s%s)",
             name, path, ref.project, ref.package_id, (ref.sha256 or "none")[:12],
             ref.source, ", pinned" if ref.pin else "")
    _registry_paths[kind] = str(path)
    _registry_sha256[kind] = ref.sha256
    _registry_origin[kind] = pins.origin(ref)
    return _registry_paths[kind]


def _own_footprint(kind: str, model_name: str, fallback_bytes: int,
                   path: Optional[str] = None) -> dict:
    """The figure for a model this process loads itself (a reranker), the same way the embedders get theirs (footprints.py): the
    pin's word for it (EMBED_MODEL_MEMORY keyed by the model's name as pinned,
    "Qwen-Qwen3-Reranker-0.6B"), else footprint.json in the package it
    resolved to, else its cached weights scaled to fp32 plus a context,
    else ``fallback``.
    ``{"estimate_bytes", "estimate_source", "told_bytes"}``."""
    if kind in _own_footprints:
        return _own_footprints[kind]
    declared = footprints.declared(model_name)
    # ``path`` is the registry package this model resolved to, which is where
    # footprint.json lives. It used to fall back to a Hub snapshot when the
    # caller had none; nothing in this process has a Hub snapshot any more
    # (see rerank/__init__.py), and a footprint read from one would have
    # described different weights than the ones loaded.
    packaged = footprints.packaged(path)
    files = 0
    if path:
        from . import placement

        weights = placement.estimate_weights_bytes(path)
        if weights > 0:
            files = placement.need_bytes(weights)
    out = {
        "estimate_bytes": declared or packaged or files or fallback_bytes,
        "estimate_source": (
            "declared" if declared else "packaged" if packaged else "files" if files else "fallback"
        ),
        "told_bytes": declared or packaged,
    }
    _own_footprints[kind] = out
    return out


def _reranker_reserve_bytes(name: str) -> int:
    """One reranker's footprint before it is loaded (``_own_footprint``):
    what the plan nets while its bytes land beside the embedders'."""
    return int(_own_footprint(f"reranker:{name}", name, RERANKER_RESERVE_FALLBACK_BYTES,
                              _registry_paths.get(f"reranker:{name}"))["estimate_bytes"])


def _weights_read(path: str) -> load_progress.WeightsRead:
    """What measures this process's read of the model's weights
    (load_progress.WeightsRead); a model without safetensors is refused.
    Waiting for _own_load_lock until the caller says it has it."""
    reads = load_progress.WeightsRead(path, lambda: [os.getpid()])
    reads.waiting = True
    return reads


def _load_reranker() -> None:
    """RERANK_MODELS is the SET this job serves, and each environment sizes it
    to its GPU. Every card here is an 11 GiB 1080 Ti and this service loads
    fp32, so the ceiling is lower than a model card suggests: bge-reranker-v2-m3
    takes 2.30 GiB and Qwen3-Reranker-0.6B 2.50, while the 8B variant would want
    30.5 and is not in the registry. Both fit beside three embedders only if
    the job holds more than one card, which is what the
    placement plan is for. Infrastructure-injected (slurm-proxy .sub), not code.
    Empty or "none": no reranker at all. The job then holds only the embedding
    models -- chosen on the frontend, where each reranker is one more thing to
    tick -- and /rerank says so with a 503.

    Any reranker of either protocol ``load_reranker`` speaks may be listed, so
    the set is not limited to one family: bge-reranker-v2-m3 is a
    sequence-classification cross-encoder and Qwen3-Reranker is a causal LM
    scored on its yes/no logits, and a job can hold both.

    WHICH ONE RANKS BETTER IS STILL UNMEASURED, and serving both is what makes
    that answerable at all. The benchmark sweeps retrievers and a rerank
    pipeline is never one of its rows, so the only reranked numbers that exist
    are ad hoc -- the ones in values/stage.yaml, where Qwen3-Reranker cost
    0.0195 NDCG@10 and 0.042 recall@10 against plain biolord_bare on one split.
    With a set, the console can put two rerankers on the same query side by
    side and the difference can be read rather than argued about."""
    readiness.begin("reranker")
    if not RERANK_SPECS:
        readiness.describe("reranker", "no reranker configured (RERANK_MODELS is empty)")
        readiness.complete("reranker")
        return
    # ONLY WHAT THE DEPLOYMENT ALLOWS. Checked before anything is resolved or
    # reserved, so a job asked for a reranker nobody offered fails at once with
    # the reason, rather than downloading it and holding a card for it.
    refused = [spec for spec in RERANK_SPECS if spec not in RERANK_ALLOWED]
    if not RERANK_ALLOWED:
        raise RuntimeError(
            "RERANK_MODELS_ALLOWED is empty: this job was registered without the set of "
            "rerankers its deployment allows, so there is nothing to hold the request "
            "against. Register the profile from a values file that sets rerank.rerankers."
        )
    if refused:
        raise RuntimeError(
            f"this deployment does not allow the reranker(s) {', '.join(refused)}; "
            f"it allows {', '.join(RERANK_ALLOWED)}. RERANK_MODELS may name any subset "
            "of RERANK_MODELS_ALLOWED and nothing else."
        )
    # One step for the set, described per model as it goes: the rerankers are
    # loaded one after another because they land on the same card and share
    # _own_load_lock anyway, so there is nothing to gain from starting them
    # together and a meta-tensor race to lose.
    # EVERY reranker is reserved BEFORE the first one loads.
    #
    # The embedders place themselves on cards while this runs, and they read
    # this dict to know what the rerankers will take. Reserving one at a time
    # -- inside the loop, as this did -- told them only about the one being
    # loaded at that moment, so with two rerankers they saw 2.3 GiB coming
    # instead of 4.8 and packed onto the first card. int came back with all six
    # tenants on cuda:0, 10.1 GiB of an 11 GiB card and nothing left of the
    # 2 GiB the placement plan keeps free for query-time activations, and every
    # reranked search failed with "the rerank service returned no result".
    #
    # The rerankers go on the first card whatever the plan says (RerankerWrapper
    # takes cuda:0), so what they will take has to be known before anything
    # else is placed.
    for name in RERANK_NAMES:
        _own_on_first_card[f"reranker:{name}"] = _reranker_reserve_bytes(name)
    try:
        for spec, name in zip(RERANK_SPECS, RERANK_NAMES):
            readiness.describe("reranker", f"loading {name} onto the GPU")
            # Resolved first: the download touches no card, and it is what
            # makes the package's footprint.json readable.
            path = _resolve_registry_model(f"reranker:{name}", spec, step="reranker")
            reads = _weights_read(path)
            readiness.measure("reranker", reads.measure)
            started = time.monotonic()
            try:
                with _own_load_lock:
                    reads.waiting = False
                    rerankers[name] = load_reranker(path)
                _load_seconds[f"reranker:{name}"] = round(time.monotonic() - started, 1)
                _account_own_tenants()
            finally:
                # This one's bytes are on the card now and the driver counts
                # them; the rest stay reserved until they are.
                _own_on_first_card.pop(f"reranker:{name}", None)
    finally:
        for name in RERANK_NAMES:
            _own_on_first_card.pop(f"reranker:{name}", None)
    readiness.complete("reranker")


def _load_embedders() -> None:
    """EMBED_MODELS (comma-separated name@version, first is the default) is
    what makes a multi-model index queryable -- one model per vector field.
    Required, like every model's pin. Resolving locates each model in the registry
    (what makes GET /version truthful, and what search-service reads to decide
    which vector retrievers it can offer at all); the served models then load
    as one readiness step each, so the first request is held while they load
    and the corner bubble names each model as it goes onto its card
    (EMBED_PRELOAD=0 to load lazily on first use instead, the behaviour
    before c2ec901b).

    EMBED_GPU_COUNT sizes the embed path. Defaults to 1: batch embedding is
    the load that matters and it wants a GPU. Safe without one -- core-lib
    clamps to the visible device count and falls back to CPU. Raise it on a
    multi-GPU node; 0 forces the old CPU-only path."""
    global embedders
    readiness.begin("embedders")
    received = load_progress.Downloaded()
    readiness.measure("embedders", received.measure)
    embedders = EmbedderRegistry(
        gpu_count=int(os.environ.get("EMBED_GPU_COUNT", "1")),
        own_reservations=_own_on_first_card,
        downloads=received,
    )
    for poker in _pokers:
        embedders.subscribe(poker)
    readiness.complete("embedders")
    if os.environ.get("EMBED_PRELOAD", "1") != "0":
        embedders.preload(readiness)


def _load_everything() -> None:
    """Blocking construction, run on a worker thread: the two loads on a
    thread each, joined; the first failure fails the startup with its reason."""
    try:
        # The worker fork server was started in serve.py, before this process
        # imported torch; for any other way of running the app (tests, an
        # ASGI server of one's own) this is the first moment, and a no-op
        # when the server already runs.
        prepare_workers()

        failures: list[BaseException] = []

        def run(step, fn) -> None:
            try:
                fn()
            except BaseException as e:  # noqa: BLE001 - reported below, not lost
                log.exception("startup step %s failed", step)
                failures.append(e)

        threads = [
            threading.Thread(target=run, args=(name, fn), name=f"load-{name}", daemon=True)
            for name, fn in (
                ("embedders", _load_embedders),
                ("reranker", _load_reranker),
            )
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if failures:
            raise failures[0]

        log.info("startup complete: %s", readiness.snapshot())
    except Exception as e:  # noqa: BLE001 — a failed load must be reportable
        log.exception("startup failed")
        readiness.fail(f"{type(e).__name__}: {e}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(asyncio.to_thread(_load_everything))
    # Push our status outward from the first second: the search-service holds
    # a WebSocket for it (SEARCH_SERVICE_PUSH_URL), and every change of the
    # startup, every model and every card reaches the browsers through it
    # without anyone polling this service. Nothing configured: nothing pushed.
    pusher_task = None
    if push.configured_url():
        pusher = push.Pusher(
            push.configured_url(),
            os.environ.get("GPU_PUSH_TOKEN") or None,
            status_frame,
            ready=lambda: readiness.ready,
        )
        readiness.subscribe(pusher.poke)
        _pokers.append(pusher.poke)
        pusher_task = asyncio.create_task(pusher.run())
    yield
    if pusher_task is not None:
        pusher_task.cancel()
    task.cancel()


app = FastAPI(lifespan=lifespan)


def _require_ready() -> None:
    """Refuse work this service cannot do yet, with the reason."""
    if not readiness.ready:
        raise NotReady(readiness.snapshot())


@app.exception_handler(NotReady)
async def _not_ready(_request, exc: NotReady) -> JSONResponse:
    # 503, not 502: nothing upstream failed, this service is not ready.
    # Retry-After is the machine-readable half of the same statement.
    return JSONResponse(
        status_code=503,
        content=exc.snapshot,
        headers={"Retry-After": "10"},
    )


@app.get("/healthz")
def healthz(response: Response):
    """Readiness, and what is happening while it is false.

    slurm-proxy polls this to decide when to start forwarding, and relays
    `detail` into its own event stream — so the words here end up in front of
    whoever is waiting for a search.
    """
    snapshot = readiness.snapshot()
    if snapshot["status"] != "ready":
        response.status_code = 503
        response.headers["Retry-After"] = "10"
    return snapshot

# The embedding models this deployment serves, from the same registry + project
# as the lucene-index-builder pipeline, so the fingerprints reported at /version
# are byte-identical to the ones stamped into the index at build time. That
# equality is the contract: search-service refuses to offer a vector retriever
# whose index fingerprint does not match what we report for its model.
#
# EMBED_MODELS (comma-separated name@version, first is the default) is what
# makes a multi-model index queryable — one model per vector field. Required:
# the service refuses to start without it (rerank/pins.py).
#
# EMBED_GPU_COUNT sizes the embed path to the deployment, and defaults to 1.
# It used to default to 0 -- CPU, single process -- which is fine for the
# one-query interactive path and badly wrong for the other caller: POST
# /embed/batch, tens of thousands of terms per dataset from the retrieval
# benchmark. Measured on loinc-de, 256 queries: 31.3 s on the CPU path against
# 5.0 s on one GPU, i.e. ~37 min per split instead of ~6. No deployment set this
# variable, so every environment silently took the interactive default.
#
# 1 is safe on a machine with no GPU: core-lib clamps the request to the visible
# device count and falls back to CPU (with a log line saying so), so this cannot
# break a CPU-only host -- it only stops one from being the default. Raise it on
# a multi-GPU node; core-lib shards batches across that many GPUs. 0 restores the
# old behaviour explicitly. Infrastructure-injected, like RERANK_MODEL.
#
# Built in _load_everything, on the loader thread, and NOT here: a registry
# built at import resolves every served model against GitLab before hypercorn
# has bound, and was then thrown away and built again as the "embedders"
# step. Measured in the job on gpu-node-1: `import rerank.main` 14.1 s with the
# job's environment against 6.4 s without -- seven seconds during which
# /healthz did not answer and the proxy saw nothing, for a registry nobody
# used. Until the step has run, `embedders` is None and _embedder says so.


def _embedder(name: Optional[str]):
    """Resolve a requested model, or 400 with the names this deployment serves."""
    if embedders is None:
        raise NotReady(readiness.snapshot())
    try:
        return embedders.embedder(name)
    except UnknownModelError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    except EmbedderUnavailable as e:
        # 503, not 500: this deployment does serve the model, it just could not
        # load it — a CUDA OOM, a registry that would not answer. The reason
        # travels with the status instead of living only in a job log, because
        # the previous shape of this failure was an opaque 500 saying "embed()
        # called on a closed EmbedderWrapper" for the life of the pod.
        raise HTTPException(status_code=503, detail=str(e)) from None


class BatchInput(BaseModel):
    terms: List[str]
    #: None = the default model. Naming one is how a caller embeds a query for
    #: a specific vector field of a multi-model index.
    model: Optional[str] = None
    #: A query template of core-lib's renderer (semsearch_embedding.render
    #: QUERY_TEMPLATES): the terms are rendered with it before they are
    #: embedded, e.g. "arctic_query" -> "query: <term>". None: as given.
    template: Optional[str] = None
    #: The code system URL the query is searched in, for a template that
    #: names it ("label": "<term> | ICD-10-GM").
    system: Optional[str] = None
    #: The core-lib commit the caller's index was built with.
    #:
    #: Sent on every request rather than checked once, because "checked once"
    #: is what failed: search-service verified this at startup and then served
    #: for six days against an embed service that had been replaced underneath
    #: it, comparing document vectors from one core-lib against query vectors
    #: from another. This service is a SLURM job whose profile is re-registered
    #: independently of the deployment that calls it, so there is no moment
    #: after which the answer stays true.
    #:
    #: Stated by the caller and enforced here, rather than echoed back for the
    #: caller to check, so that forgetting to check is not possible. Omitted,
    #: nothing is enforced — an older caller keeps working.
    expect_core_lib: Optional[str] = None


@app.get("/version")
def get_version():
    """What this service embeds with: core-lib, and the identity of every model.

    Two independent facts, and search-service checks both. ``core_lib`` must equal
    what the index recorded, because query vectors and document vectors have to
    come out of the same code. Each entry under ``models`` must match the model an
    index recorded for a vector field, or that field cannot be queried here.

    There is no embedding_fingerprint any more. It packed core-lib version, model
    name, model version and package into one string that had to be split to read
    any part, and its core-lib component made a core-lib bump invalidate every
    model identity even when not a single vector changed.

    Nothing here loads a model -- the identities come from the registry refs.
    """
    # Refuse rather than answer with an empty model list: search-service reads
    # this ONCE, at its own startup, to decide which vector retrievers exist.
    # A half-true answer here would cost every vector retriever until it was
    # restarted. slurm-proxy does not forward traffic until /healthz is 200, so
    # in the deployed path this 503 is only ever seen by a direct caller.
    if embedders is None:
        raise NotReady(readiness.snapshot())
    return {
        # This build: which commit of rerank-service is answering.
        "service": service_info(),
        # Which core-lib this service embeds with: {"version", "commit"}, the same
        # shape the index records. The commit is read from core-lib's own install
        # metadata, so it states what is running rather than what was intended.
        "core_lib": core_lib_info(),
        "rerankers": rerankers_status(),
        **embedders.describe(),
    }


#: Which commit of THIS repository the image was built from. A process cannot
#: read the git tree it came from, so the pipeline passes it as a build arg
#: (RERANK_SERVICE_COMMIT, Dockerfile) and /version and every pushed status
#: frame report it beside core-lib's -- the same {"name", "version", "commit"} shape the
#: search-service reports at /api/v1/version, and for the same reader: the
#: benchmark's manifest, which records what a run was measured through, and
#: the deployment's /system, which checks the job against the pin. Unset it
#: is None, the honest answer for an image someone built by hand.
SERVICE_COMMIT = os.environ.get("RERANK_SERVICE_COMMIT", "").strip() or None


def service_info() -> dict:
    from importlib.metadata import PackageNotFoundError, version as installed_version

    try:
        version = installed_version("rerank-service")
    except PackageNotFoundError:
        version = None
    return {"name": "rerank-service", "version": version, "commit": SERVICE_COMMIT}


#: How long each of this process's own loads took, for the rows on /system
#: (the same "loaded in 3.8s" every embedder's row carries).
_load_seconds: dict[str, float] = {}

#: What each of this process's own models took on the first card when it was
#: loaded. The embedders live in worker processes and account for
#: themselves; the rerankers share this process. An allocation delta around
#: a construction counts whatever else loaded meanwhile (stage's rows once
#: summed to 1.5 GiB more than the process held, 2026-09-17), so a row is
#: read from the driver's figure for this pid instead (_account_own_tenants).
_held: dict[str, int] = {}
_held_lock = threading.Lock()


def _parameter_bytes(model) -> int:
    """What a model's weights take, from the tensors themselves."""
    try:
        params = getattr(model, "parameters", None)
        if params is None:
            return 0
        return int(sum(p.numel() * p.element_size() for p in params()))
    except Exception:  # noqa: BLE001 - accounting must not fail a load
        return 0


def _own_process_bytes_on_first_card() -> int:
    """What this process holds on the first card, per the driver; 0 when it
    cannot say (no card, or a driver without per-process accounting)."""
    try:
        cards = sorted(gpu_probe.free_bytes_by_cuda_index())
        if not cards:
            return 0
        per = gpu_probe.process_memory_bytes(cards[0]) or {}
        return int(per.get(os.getpid(), 0))
    except Exception:  # noqa: BLE001
        return 0


def _account_own_tenants() -> None:
    """Book the rerankers' footprints from what is loaded right now; called
    when each finishes, so the last call sees all of them."""
    with _held_lock:
        loaded = list(rerankers.items())
        if len(loaded) == 1:
            # One reranker: what this process holds on the card, so its row
            # carries the CUDA context and sums to what the card shows for
            # this pid.
            name, rr = loaded[0]
            own = _own_process_bytes_on_first_card()
            if own > 0:
                _held[f"reranker:{name}"] = own
            else:
                _held[f"reranker:{name}"] = _parameter_bytes(getattr(rr, "model", None))
        elif loaded:
            # Several. The driver reports the PROCESS, so the only thing it can
            # say is the total; what is divisible is each model's weights, and
            # what is left over is the CUDA context, which they share.
            #
            # Each row is its weights plus an equal share of that remainder.
            # Charging the whole context to whichever loaded first would make
            # one row read high and the others low; leaving it out entirely --
            # which this did -- makes EVERY row read low against a figure that
            # was measured with a context in it, and the footprint check then
            # calls a correct load "0.28 GiB under the declared 2.50".
            weights = {name: _parameter_bytes(getattr(rr, "model", None)) for name, rr in loaded}
            own = _own_process_bytes_on_first_card()
            shared = max(0, own - sum(weights.values()))
            share = shared // len(loaded)
            for name, w in weights.items():
                _held[f"reranker:{name}"] = w + share


def reranker_status(name: str) -> dict:
    """One reranker as a stage: which model, and whether it is on the card."""
    rr = rerankers.get(name)
    status: dict = {"model": _rerank_spec(name) or name, "loaded": rr is not None,
                    "sha256": _registry_sha256.get(f"reranker:{name}"),
                    **_registry_origin.get(f"reranker:{name}", {})}
    if rr is not None:
        # Which card, from the model itself -- "cpu" here is the silent
        # fallback that looks like success and costs every reranked search.
        status["device"] = str(rr.model.device)
        status["memory_bytes"] = _held.get(f"reranker:{name}") or _reranker_memory_bytes(rr)
        status["load_seconds"] = _load_seconds.get(f"reranker:{name}")
    # The same figures as every embedder (footprints.py): the estimate and
    # where it came from, what the pin or the package TOLD it to take, and
    # once loaded the measured footprint against that.
    status.update(_own_footprint(f"reranker:{name}", name, RERANKER_RESERVE_FALLBACK_BYTES,
                                _registry_paths.get(f"reranker:{name}")))
    verdict = footprints.check(status.get("memory_bytes"), status["told_bytes"])
    status["footprint_check"] = verdict["check"]
    status["footprint_deviation_bytes"] = verdict["deviation_bytes"]
    return status


def rerankers_status() -> Optional[dict]:
    """Every reranker this job serves, by its id. None when it serves none.

    A MAP, where this used to be one object. Which reranker answered is a
    property of a request now, not of the job, so a consumer that wants to
    compare two of them needs to see both -- and search-service derives one
    catalog stage per entry here.
    """
    if not RERANK_NAMES:
        return None
    return {name: reranker_status(name) for name in RERANK_NAMES}


def _reranker_memory_bytes(rr) -> Optional[int]:
    """What this process holds on the reranker's card: the reranker and its
    working set. The embedders live in worker processes of their own, so this
    process's allocation on that card is the rerankers'."""
    try:
        import torch

        device = rr.model.device
        if device.type != "cuda":
            return None
        return int(torch.cuda.memory_allocated(device))
    except Exception:
        return None


@app.get("/metrics")
def get_metrics():
    """What this service is costing, measured by this service.

    The GPU work of the whole system happens in this process, and everyone else
    sees it from outside: the benchmark's sampler reads the CARD, which cannot
    say how much of it was this service, and a cgroup profiler cannot see a
    phase at all. So this reports torch's own per-device accounting, the card's
    totals for context, and monotonic counters for embed and rerank — calls,
    items and milliseconds, so per-item cost is readable and batching can be
    shown to be working.

    Answered while models are still loading, deliberately: a cold start is
    exactly when someone wants to know what the process is doing, and requiring
    readiness would make the endpoint useless in the only window it is
    interesting.
    """
    return metrics.snapshot()


#: How often /events sends a frame when nothing changes. Three seconds: the
#: frontend redraws each card on every frame and marks it with a tick, and a
#: faster cadence made the figures flicker more than they informed.
FRAME_SECONDS = 3.0
#: While the service is still loading its models: the bytes the running
#: step has downloaded or read are what a watcher looks at, sampled four
#: times a second.
FRAME_SECONDS_LOADING = 0.25


class DesiredModels(BaseModel):
    """The served set: registry names, optionally ``name@version``."""

    models: List[str]
    #: The rerankers the job would hold, for a plan about a set this job is
    #: not running. Omitted, the plan reserves what THIS job holds on its first
    #: card -- right for "can I add a model", wrong for "can I add a reranker".
    rerankers: Optional[List[str]] = None


@app.get("/gpus")
def get_gpus():
    """The cards this job holds -- memory and utilisation from the driver, and
    which model sits on each. Answered while loading, which is when it is
    watched: a card's memory climbing IS the progress bar of a load."""
    snap = gpu_probe.snapshot()
    placed: dict[str, list[dict]] = {}
    if embedders is not None:
        for name, m in embedders.status()["models"].items():
            if m.get("device"):
                placed.setdefault(m["device"], []).append(
                    {"name": name, "state": m["state"], "memory_bytes": m.get("memory_bytes")}
                )
    # The rerankers are on a card too, and the one card that shows less free
    # memory than its models account for is the one they sit on.
    for name in RERANK_NAMES:
        rr = reranker_status(name)
        if (rr.get("device") or "").startswith("cuda"):
            placed.setdefault(rr["device"], []).insert(
                0, {"name": f"reranker:{name}", "state": "ready",
                    "memory_bytes": rr.get("memory_bytes")}
            )
    for g in snap["gpus"]:
        g["models"] = placed.get(f"cuda:{g['cuda_index']}", [])
    return snap


@app.get("/models")
def get_models():
    """Every model this process knows, its state, its card and its footprint."""
    if embedders is None:
        raise NotReady(readiness.snapshot())
    return {**embedders.status(), "rerankers": rerankers_status()}


@app.post("/models/plan")
def plan_models(body: DesiredModels):
    """What a set would take -- how many cards -- without changing anything.

    The question to ask before restarting the job for a set: this process
    knows the footprints it has measured and can estimate the rest from the
    weight files, so its answer beats a guess from outside.
    """
    if embedders is None:
        raise NotReady(readiness.snapshot())
    return embedders.plan(body.models, _first_card_reservation(body.rerankers))


def _first_card_reservation(rerankers: Optional[List[str]]) -> Optional[int]:
    """What a job holding ``rerankers`` would keep on its first card.

    None when the caller named none, so the plan falls back to what this job
    holds. Otherwise the declared footprint of each reranker -- they go on the
    first card whatever the plan says, so they are counted before any
    embedding model is placed.
    """
    if rerankers is None:
        return None
    total = 0
    for spec in rerankers:
        name = spec.strip().partition("@")[0]
        if not name:
            continue
        total += int(
            _own_footprint(
                f"reranker:{name}", name, RERANKER_RESERVE_FALLBACK_BYTES,
                _registry_paths.get(f"reranker:{name}"),
            )["estimate_bytes"]
        )
    return total


@app.put("/models", status_code=202)
def put_models(body: DesiredModels):
    """Make ``body.models`` the served set, loading and unloading to match.

    Answers at once with the plan; the loads themselves run one at a time in
    the background and are watched on GET /models, GET /gpus or GET /events.
    A model no card has room for stays wanted with a ``waiting_reason``, and
    ``cards_needed`` says how many cards the whole set would take -- which is
    what a caller asks SLURM for.
    """
    if embedders is None:
        raise NotReady(readiness.snapshot())
    try:
        return embedders.set_desired(body.models)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


def status_frame() -> dict:
    """Everything a watcher wants in one frame: the models and their states,
    the cards and their figures, what the job is doing for callers right now
    (a page that sees "serving" and a failing search can tell "busy" from
    "broken"), and the startup as /healthz reports it -- status, current
    step, its measured progress, seconds in step, the step list. The same frame goes out on
    /events to whoever asks and is PUSHED to the search-service (push.py)
    without anyone asking."""
    return {
        "models": {
            **(embedders.status() if embedders is not None else {"models": {}, "desired": [], "busy": []}),
            "rerankers": rerankers_status(),
        },
        "gpus": get_gpus(),
        "busy": metrics.inflight(),
        "readiness": readiness.snapshot(),
        # Which core-lib this job embeds with: the search-service builds its
        # catalog from pushed frames now and needs it there, not on /version.
        "core_lib": core_lib_info(),
        "service": service_info(),
        # The query templates this core-lib renders a ``retriever~name``
        # pipeline's query with, by name: the catalog lists them so a page
        # shows the text a query is embedded through, never a copy of it.
        "query_templates": query_templates(),
    }


def query_templates() -> dict:
    """Every query template core-lib knows: name -> its text (one string, or
    one per language where the wording differs)."""
    return {
        name: t.text if isinstance(t.text, str) else dict(t.text)
        for name, t in QUERY_TEMPLATES.items()
    }


#: Set when the process is told to stop (serve.py, on SIGTERM): every /events
#: stream ends, so its connection closes. hypercorn closes the listening
#: socket and then waits for every open connection (asyncio's
#: Server.wait_closed, since Python 3.12) BEFORE its graceful timeout
#: applies, and slurm-proxy holds one stream open for as long as the job
#: runs -- so a scancel'd job never stopped, and was killed 30 s later.
_stopping = threading.Event()
_stream_pokes: set = set()


def stop_streams() -> None:
    """End every /events stream now (and every one opened after)."""
    _stopping.set()
    for poke in list(_stream_pokes):
        poke()


@app.get("/events")
async def model_events():
    """Server-sent events: a snapshot of models and cards on every change,
    four times a second while the service loads, and a heartbeat otherwise.

    Served from the first moment the server is up, not once the embedders
    exist: the startup's measured progress (bytes downloaded, bytes of the
    weights read) is what a watcher wants most, and it is over in seconds
    when the models come from the cache. Answering 503 until the registry
    existed made slurm-proxy retry every 2 s, and a cached load was read and
    placed before its first frame went out (release 606617: nothing measured
    relayed for loads of 1-6 s). Until the registry exists a frame carries
    the readiness and no models.
    """
    wake: "queue.Queue[None]" = queue.Queue(maxsize=8)

    def poke() -> None:
        try:
            wake.put_nowait(None)
        except queue.Full:
            pass

    # The startup itself: a step's begin, completion or rewording is a frame
    # the moment it happens, so whoever follows this stream (slurm-proxy does,
    # and relays it) learns of it then rather than on the next probe. The
    # registry's changes once it exists (subscribed in the loop below).
    readiness.subscribe(poke)
    _stream_pokes.add(poke)
    subscribed: list = []

    async def frame() -> str:
        # On a worker thread, like the pusher's: built on the event loop, a
        # frame during a load (the cards, the loads' smaps) held every request
        # to this service until the load was over (606784: /healthz 3.8 s).
        return f"data: {json.dumps(await asyncio.to_thread(status_frame))}\n\n"

    async def stream():
        try:
            yield await frame()
            while not _stopping.is_set():
                if not subscribed and embedders is not None:
                    subscribed.append(embedders.subscribe(poke))
                # A frame on every change, and at least every FRAME_SECONDS
                # (FRAME_SECONDS_LOADING while loading): the cards' figures are
                # watched live, and the frontend draws a tick per frame.
                try:
                    await asyncio.to_thread(
                        wake.get, True, FRAME_SECONDS if readiness.ready else FRAME_SECONDS_LOADING
                    )
                    while not wake.empty():
                        wake.get_nowait()
                except queue.Empty:
                    pass
                if _stopping.is_set():
                    return
                yield await frame()
        finally:
            for off in subscribed:
                off()
            readiness.unsubscribe(poke)
            _stream_pokes.discard(poke)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/embed/batch")
def embed_terms(input_data: BatchInput):
    """THE embed endpoint: every query vector of the system comes from here,
    one embedder call for the whole list, the terms embedded as given (under
    ``template`` when one is named). The single-term ``/embed`` and its
    translate-before-embed path were removed on 2026-11-10; nothing had
    called them since search-service batched its queries.

    Response is columnar (``embeddings[i]`` belongs to ``terms[i]``).
    ``model`` selects which embedding model runs; omitted, the default.
    Provenance is GET /version's, not the response's.
    """
    _require_ready()
    require_core_lib(input_data.expect_core_lib, (core_lib_info() or {}).get("commit"))
    # Counted per TERM as well as per call: a 512-term batch and a 4-term one
    # are both one call, and per-item cost is the only figure that says whether
    # the batching this service exists for is actually working.
    embedder = _embedder(input_data.model)
    with metrics.timed(metrics.EMBED_BATCH, items=len(input_data.terms or [])):
        try:
            return embed_batch(
                embedder,
                input_data.terms,
                template=input_data.template,
                system=input_data.system,
            )
        except KeyError as e:
            if input_data.template is None or input_data.template in QUERY_TEMPLATES:
                raise
            raise HTTPException(
                status_code=400, detail=f"unknown query template {input_data.template!r}"
            ) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

#: One rerank on the card at a time. The endpoint used to be `async def`
#: calling the blocking model directly, which stalled the whole event loop
#: for the length of a rerank: no /version, no /healthz, no /events frame,
#: no other request -- every concurrent caller timed out and the proxy's
#: probes saw a dead job. A plain `def` runs in the threadpool; the lock
#: queues reranks so their working sets never add up on the card, and a
#: queued request counts as in flight (see metrics.timed), which is what
#: "busy" on the page reads.
_rerank_lock = threading.Lock()


@app.post("/rerank", response_model=RerankResponse)
def rerank(request: RerankRequest):
    """Rerank with one of the models this job serves.

    ``model`` names it, by bare registry name or by full spec; omitted, it is
    the first of RERANK_MODELS. A name this job does not serve is a 400 and not
    a silent fall back to the default: the caller asked for a comparison
    between two rerankers, and answering with the wrong one looks like an
    answer.
    """
    if not RERANK_NAMES:
        raise HTTPException(
            status_code=503,
            detail="this job runs without a reranker (RERANK_MODELS is empty)",
        )
    asked = (request.model or "").strip()
    name = (asked.partition("@")[0] or RERANK_DEFAULT) if asked else RERANK_DEFAULT
    if name not in RERANK_NAMES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"this job does not serve the reranker {asked!r}; "
                f"it serves {', '.join(RERANK_NAMES)}"
            ),
        )
    rr = rerankers.get(name)
    # The rerankers are the heaviest thing this service loads, so they are the
    # most likely to be asked for before they exist.
    if rr is None:
        raise NotReady(readiness.snapshot())
    # Items are the candidate pool: cross-encoder cost is linear in it, and the
    # measured OOM ceiling on an 11 GB card (200 candidates fails, 100 does not)
    # is a statement about this number rather than about the request count.
    #
    # One lock for every reranker, not one each: the ceiling is the card, and
    # two models reranking at once would add their working sets on it.
    try:
        with metrics.timed(
            metrics.RERANK, items=len(getattr(request, "preliminaryResults", None) or [])
        ):
            with _rerank_lock:
                results = rr.rerank(request)
    except Exception as e:  # noqa: BLE001 - every failure is answered, in words
        raise _rerank_failure(name, e, len(request.preliminaryResults or [])) from e
    return RerankResponse(rerankedResults=results, model=_rerank_spec(name) or name)


def _rerank_failure(name: str, error: Exception, candidates: int) -> HTTPException:
    """A rerank that failed, as a status and a sentence saying what happened.

    WHY THIS EXISTS. Every failure in here used to leave the endpoint as an
    unhandled exception -- a bare 500 with no body worth reading -- and
    search-service turned that into "the rerank service returned no result" for
    the reader. On 2026-09-25 that sentence was the only thing int said while
    the real cause was a card packed to 11.0 of 11.0 GiB with nothing left for
    the activations a rerank needs. A reader could not tell an out-of-memory
    card from a crashed model from a reranker that was never loaded.

    507 for "the card has no room": it is the one a caller can act on, by
    reranking fewer candidates or restarting the job with fewer models, and it
    is not the service being broken.
    """
    if error.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower():
        free = ""
        try:
            import torch

            if torch.cuda.is_available():
                got, total = torch.cuda.mem_get_info(0)
                free = f" {got / 2**30:.2f} GiB free of {total / 2**30:.2f}."
        except Exception:  # noqa: BLE001 - a detail, not the answer
            free = ""
        return HTTPException(
            status_code=507,
            detail=(
                f"{name} ran out of memory reranking {candidates} candidates on its card."
                f"{free} The candidate pool is what costs: rerank fewer, or restart the job "
                f"with fewer models so the card keeps the headroom a rerank needs."
            ),
        )
    return HTTPException(
        status_code=502,
        detail=f"{name} failed to rerank {candidates} candidates: {type(error).__name__}: {error}",
    )