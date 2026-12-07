"""Deterministic, sharded embedder.

Design goals:
- Embeddings are bit-identical regardless of how many GPUs are used, so
  the Lucene index produced with N GPUs matches the index produced with 1.
- Each text always ends up in the same batch, with the same batchmates, so
  padding and reduction patterns are shard-invariant.
- GPU workers are forked from a ``forkserver`` that has imported this module
  (torch, sentence-transformers) and nothing else; each loads the model onto
  its own device. Forking the PARENT is faster still (copy-on-write weights)
  but deadlocks: see the comment in ``embed`` for the failure it caused.
- CPU fallback when no CUDA is available.
"""

from __future__ import annotations

import base64
import gzip
import io
import logging
import os
import queue as _queue_mod
import threading
from typing import Optional

# A library, so this logs rather than prints: the callers are a CI build whose
# stdout is the build log and a service with its own logging config, and neither
# wants a dependency writing to stdout uninvited.
logger = logging.getLogger(__name__)

# MUST be set before torch initializes any cuBLAS state. Module import is
# the earliest reliable point; workers reset it in their spawn target too.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

DEFAULT_BATCH_SIZE = 32
# Vector encoding (npy -> gzip -> base64) is pure CPU and ran single-threaded in
# the parent while every GPU sat idle waiting for the next embed() call. See
# _encode_as_gzip_b64 for why four and not more.
_ENCODE_THREADS = 4
_ENCODE_THREAD_MIN = 2048  # below this the pool costs more than it saves
_ERROR_SENTINEL = "__error__"
_READY_SENTINEL = "__ready__"
# How long to wait on a result before checking whether a worker died.
# Long enough that a slow batch never trips it, short enough that a dead
# worker is noticed in seconds rather than at the CI timeout.
_RESULT_TIMEOUT_S = 300
# Model load is the slow part of worker startup: a 2.2 GB checkpoint off NFS
# with several workers reading at once has been measured near 100 s.
_READY_TIMEOUT_S = 600

# How a worker process comes to be: forked from a server that has this
# module imported -- see workers.py, which is importable without torch so a
# service can start the server before paying its own imports.
from .workers import context as _worker_context  # noqa: E402


def _configure_torch_determinism() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True: a handful of ops (e.g. bincount on CUDA) have no
    # deterministic kernel; none are on the embedding path, but we stay
    # permissive against library internals changing.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(0)


#: How many times a model load is attempted before giving up.
#:
#: Not a tuning knob. It exists because the load fails INTERMITTENTLY, and three
#: is what the observed failure needed: see _load_model.
_LOAD_ATTEMPTS = 3


def _load_model(
    model_path: str, device: str, attempts: int = _LOAD_ATTEMPTS,
    max_seq_length: Optional[int] = None,
):
    """A SentenceTransformer on ``device``, retried when the loader leaves it on meta.

    The failure this exists for::

        NotImplementedError: Cannot copy out of meta tensor; no data! Please use
        torch.nn.Module.to_empty() instead of torch.nn.Module.to() when moving
        module from meta to a different device.

    With accelerate installed, transformers may initialise a model on the ``meta``
    device -- allocated but with no data -- and materialise it while loading the
    checkpoint. When that materialisation does not complete, the parameters stay on
    meta and SentenceTransformer's own ``self.to(device)`` raises the above.
    ``low_cpu_mem_usage=False`` is meant to keep it off that path and is kept here,
    because it is right and because it is not sufficient.

    What makes retrying the correct answer rather than a shrug is that the failure
    is per ATTEMPT, not per model. Measured against the deployed integration embed
    service on 2026-09-03, one process served three of five models on the first
    attempt, four on the second and all five on the third -- the same model that
    raised, asked again, loaded. A build or a request that gave up on the first
    attempt was throwing away a model that was about to work.

    Loading on the target device rather than on CPU and moving afterwards is
    deliberate: moving a meta tensor ANYWHERE raises this, cpu included, so a
    load-then-move would fail in exactly the same place with one more copy paid
    for it.

    Between attempts, whatever was half-built is dropped and the allocator caches
    are released. That is not known to be the cause, and it is what a caller with
    no other lever can do about a failure that looks like memory pressure.

    Nothing here touches a vector: same weights, same dtype, same device, same
    eval mode. A model that loads on the first attempt is loaded exactly as
    before.

    ``max_seq_length`` overrides the model's own token limit (its
    ``sentence_bert_config.json``); None keeps it. BioLORD-2023-M ships 64, which
    cuts a templated input mid-designation (the preamble alone is ~32 tokens), so
    a template can ask for more. It changes vectors only for inputs longer than
    the model's limit -- a shorter text is encoded identically.
    """
    import gc

    last: "Exception | None" = None
    for attempt in range(1, attempts + 1):
        try:
            model = SentenceTransformer(
                model_path, device=device, model_kwargs={"low_cpu_mem_usage": False}
            )
            model.eval()
            if max_seq_length is not None:
                model.max_seq_length = max_seq_length
            if attempt > 1:
                logger.warning(
                    "loaded %s on %s at attempt %d of %d", model_path, device,
                    attempt, attempts
                )
            return model
        except NotImplementedError as e:
            # Only the meta-tensor case is retried. Anything else that reaches
            # NotImplementedError is a real incompatibility and retrying it would
            # turn one clear failure into three slow ones.
            if "meta tensor" not in str(e):
                raise
            last = e
            logger.warning(
                "attempt %d of %d loading %s on %s left the model on the meta "
                "device; retrying", attempt, attempts, model_path, device
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(
        f"could not load {model_path} on {device} in {attempts} attempts: the loader "
        f"left it on the meta device every time. Last error: {last}"
    ) from last


def _chunk_into_batches(texts: list[str], batch_size: int) -> list[list[str]]:
    return [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]


def _batches_for(
    texts: list[str], batch_size: int, sort_by_length: bool
) -> "tuple[list[list[str]], Optional[np.ndarray]]":
    """Batches plus the permutation needed to put the results back in input order.

    With ``sort_by_length`` the texts are grouped by length before being cut into
    batches. Nothing in a transformer needs that; padding does. Every batch is
    padded to its longest member, so one 1,300-character outlier makes the other
    31 texts in its batch cost as much as it does. Terminology input is exactly
    that shape -- median 160 characters, 90th percentile 246, maximum 1,323 --
    and sorting is what stops the tail from setting the price for everything.

    How much it is worth depends entirely on what shares a batch, and the first
    measurement of it here was too generous. On a SHUFFLED mix of all eight
    terminologies it looked like 2.35x on the CI hardware; on the real workload
    it is not, because the builder embeds one terminology at a time and each
    one's strings are already close to the same length -- SNOMED, 65% of the
    corpus, has a standard deviation of 18 characters. Measured on the real
    per-CSV groups -- all 300,176 of them -- with SapBERT on the 8 GPUs CI uses:

        per-CSV embed(), input order      863 texts/s     1.00x   (what it was)
        per-CSV embed(), length-sorted    845             0.98x
        embed_many(), input order         934             1.08x   byte-identical
        embed_many(), length-sorted      1115             1.29x

    So on its own, against the call pattern the builder used to have, sorting is
    a slight LOSS on the CI GPUs -- each terminology is homogeneous enough that
    there is nothing for it to fix, and it still costs a sort. It pays only once
    embed_many deals batches across devices: they then arrive ordered by length,
    so each device gets an even spread of the spectrum rather than one CSV's
    worth of it. The 1.29x is the pair; neither half reaches it alone.

    On a single newer card the picture is different -- an RTX 6000 Ada gained
    1.19x over a whole five-model build from sorting alone, where embed_many
    degrades to a plain loop because there is only one device to deal to.

    It is NOT free of numerical effect. A text's padding changes, and with it the
    shapes of the matmuls it goes through, so vectors move in the last few bits:
    at most 8e-6 absolute on a unit-scale component, with cosine against the
    unsorted vector still 1.0 to six decimals. That is far below anything
    retrieval can see -- the benchmark already treats 4e-4 on MRR as noise -- but
    it does mean an index built this way is not byte-identical to one built
    without it, which is why the flag exists and is recorded rather than being
    silently switched on.

    Returns ``(batches, inverse)``; ``inverse`` is None when no reordering
    happened, so the common path allocates nothing.
    """
    if not sort_by_length or len(texts) <= 1:
        return _chunk_into_batches(texts, batch_size), None
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[np.asarray(order)] = np.arange(len(order))
    return _chunk_into_batches([texts[i] for i in order], batch_size), inverse


def _restore(matrix: "np.ndarray", inverse: "Optional[np.ndarray]") -> "np.ndarray":
    return matrix if inverse is None else matrix[inverse]


def _contiguous_slices(total: int, n_shards: int) -> list[tuple[int, int]]:
    per = -(-total // n_shards)  # ceil division
    out: list[tuple[int, int]] = []
    for i in range(n_shards):
        start = min(i * per, total)
        stop = min(start + per, total)
        out.append((start, stop))
    return out


#: Arithmetic used for the forward pass. "fp32" is the default and what every
#: published index was built with.
PRECISIONS = ("fp32", "tf32", "bf16", "fp16")


def _configure_precision(precision: str) -> "Optional[torch.dtype]":
    """Set up matmul precision; returns the autocast dtype, or None for no autocast.

    Why this exists: on the CI GPUs it would not, because a GTX 1080 Ti has no
    tensor cores and runs fp16 at 1/64 rate -- measured there, fp16 is SLOWER
    than fp32. On anything newer it is the largest lever there is, because the
    fp32 path uses a small fraction of what the card can do. Measured on an
    RTX 6000 Ada with 6,000 real templated texts, length-sorted:

        fp32, batch 32 (the default)     494 texts/s   1.00x   reference
        tf32, batch 32                  1157           2.34x   min cos 0.999996
        bf16, batch 32                  1196           2.42x   min cos 0.999281
        fp16, batch 32                  1194           2.42x   min cos 0.999996
        fp16, batch 128                 1836           3.72x   min cos 0.999993

    In FLOPS: the fp32 path gets 24.5 TFLOPS out of a card whose fp32 peak is
    91 -- 27% -- where the same model on a 1080 Ti gets 9.3 of 11.3, i.e. 82%.
    The old card is saturated and the new one is idling, which is also why
    length-sorted batching helps on one and not the other.

    Not free: fp16 and tf32 move a vector by up to 2e-2 absolute (cosine 0.99999
    against the fp32 vector), which is two orders of magnitude more than
    length-sorted batching and still far below anything retrieval resolves. bf16
    is worse than both for the same speed and there is no reason to pick it.

    fp32 stays the default so CI and every published index are unaffected.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    _set_tf32(precision in ("tf32", "bf16", "fp16"))
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)


def _set_tf32(enabled: bool) -> None:
    """TF32 for fp32 matmuls and cuDNN convolutions, on or off.

    PyTorch 2.9 replaced the allow_tf32 flags with a per-backend fp32_precision
    ("tf32" or "ieee"), and setting an old flag logs a UserWarning into every
    index build and every job start ("Please use the new API settings to
    control TF32 behavior..."). The new API where the installed torch has it,
    the old flags where it does not -- the dependency floor is torch>=2. The
    same two switches either way: fp32 matmuls, and cuDNN (convolutions and
    RNNs, which cudnn.allow_tf32 covered together).
    """
    import torch

    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        mode = "tf32" if enabled else "ieee"
        matmul.fp32_precision = mode
        torch.backends.cudnn.conv.fp32_precision = mode
        torch.backends.cudnn.rnn.fp32_precision = mode
    else:
        matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled


def tf32_enabled() -> bool:
    """Whether fp32 matmuls may run as TF32, read the way _set_tf32 wrote it."""
    import torch

    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        return matmul.fp32_precision == "tf32"
    return bool(matmul.allow_tf32)


def _encode_batch(
    model: SentenceTransformer, batch: list[str],
    autocast_dtype: "Optional[torch.dtype]" = None,
) -> np.ndarray:
    def _encode():
        return model.encode(
            batch,
            batch_size=len(batch),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

    with torch.inference_mode():
        if autocast_dtype is None:
            return _encode()
        with torch.autocast("cuda", dtype=autocast_dtype):
            return np.asarray(_encode(), dtype=np.float32)


def _pool_worker(
    device: str,
    model_path: str,
    task_queue: "mp.Queue",
    out_queue: "mp.Queue",
    ready_queue: "mp.Queue",
    precision: str = "fp32",
    max_seq_length: Optional[int] = None,
) -> None:
    """Long-lived worker: load the model once, then serve shards until told to stop.

    The one-shot :func:`_worker` above loads the model, encodes its shard and
    exits, so a caller that embeds repeatedly pays a fresh load every time. That
    is the dominant cost of an index build: the builder makes one embed() call
    per (CSV x variant x model), and each call costs one model load PER DEVICE.
    At 8 CSVs x 2 variants x 5 models x 4 GPUs that is 320 loads, and about half
    of a single-model build was already startup rather than compute.

    Nothing about the encoding changes -- same batches, same batchmates, same
    determinism flags, same per-batch encode call -- so output stays
    bit-identical to both the one-shot and the single-device paths. The only
    difference is that the model stays resident between calls, which is exactly
    what the single-device path has always done with ``self._model``.
    """
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        _configure_torch_determinism()
        autocast_dtype = _configure_precision(precision)
        model = _load_model(model_path, device, max_seq_length=max_seq_length)
    except Exception as e:
        # Report load failure through the ready channel: the parent is blocked
        # there and would otherwise wait for a worker that will never serve.
        ready_queue.put((_ERROR_SENTINEL, (device, repr(e))))
        return

    ready_queue.put((_READY_SENTINEL, device))

    while True:
        task = task_queue.get()
        if task is None:  # shutdown
            return
        try:
            for batch_idx, batch in task:
                out_queue.put((batch_idx, _encode_batch(model, batch, autocast_dtype)))
        except Exception as e:
            out_queue.put((_ERROR_SENTINEL, (device, repr(e))))
            return
        _trim_cache_if_low(device)


#: Below this much free memory on the card, a worker gives its allocator's
#: cache back after a task. Several workers share one card (the rerank job
#: packs models onto as few cards as it can), and torch's caching allocator
#: never returns memory on its own: a large batch leaves gigabytes reserved
#: in one process that another process on the same card cannot use, which
#: is how a rerank OOMed on a card whose models summed to seven gigabytes.
_LOW_WATER_BYTES = 2 * 1024**3


def _trim_cache_if_low(device: str) -> None:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return
    try:
        free, _total = torch.cuda.mem_get_info(torch.device(device))
        if free < _LOW_WATER_BYTES:
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - housekeeping must not fail a task
        pass


def _encode_as_gzip_b64(matrix: np.ndarray) -> list[str]:
    """Per-row: numpy .npy → gzip → base64, matching Java VectorHelper.

    mtime=0 because gzip stamps the current time into bytes 4-7 of its header by
    default, which made this function non-reproducible: the same vector encoded
    twice a second apart produced different output. That silently undermined the
    module's central claim — that embeddings are bit-identical regardless of how
    many GPUs ran them — and it made the shard-equivalence test unable to pass
    even on correct output, since single- and multi-worker runs finish at
    different moments. The timestamp is ignored on decompression, so Java's
    VectorHelper is unaffected and existing indexes stay readable.
    """
    # float32, always, whatever dtype the model produced.
    #
    # A model whose checkpoint declares torch_dtype float16 (e.g.
    # intfloat/multilingual-e5-large-instruct) makes encode() return a float16
    # array. The Java side reads this .npy as float32 without consulting the
    # dtype in the header, so a 1024-element float16 vector -- 2048 bytes --
    # was read as 512 float32 values of reinterpreted bit pairs, and indexed as
    # a 512-dimensional field of noise. Nothing failed at build time; it
    # surfaced only because a query vector later came back 1024-dimensional and
    # Lucene refused the mismatch. Had both sides been float16 it would have
    # ranked on garbage silently.
    #
    # Casting here rather than at load time keeps the wire format the contract:
    # whatever a model does internally, what leaves this function is float32.
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape[0] < _ENCODE_THREAD_MIN:
        return _encode_rows(matrix)

    # Threads, not processes: zlib releases the GIL for the duration of the
    # compress call, which is where nearly all of this function's time goes, and
    # threads keep the rows in this process rather than pickling several GB of
    # strings back from workers.
    #
    # Four, not "all the cores". The parts that stay under the GIL -- np.save
    # into a BytesIO, the base64 call, building the list -- stop it scaling, and
    # measured on 40,000 1024-dim vectors more threads make it slower again:
    #
    #     serial 11,257/s   4 threads 31,498/s   8 threads 24,264/s   16 threads 16,729/s
    #
    # Output is byte-identical to the serial path (each row is encoded
    # independently and the chunks are concatenated in order), which the
    # shard-equivalence test covers.
    chunks = np.array_split(np.arange(matrix.shape[0]), _ENCODE_THREADS * 4)
    with ThreadPoolExecutor(max_workers=_ENCODE_THREADS) as pool:
        parts = pool.map(lambda idx: _encode_rows(matrix[idx[0]: idx[-1] + 1]),
                         [c for c in chunks if len(c)])
        return [row for part in parts for row in part]


def _encode_rows(matrix: np.ndarray) -> list[str]:
    out: list[str] = []
    for i in range(matrix.shape[0]):
        buf = io.BytesIO()
        np.save(buf, matrix[i], allow_pickle=False)
        buf.seek(0)
        out.append(
            base64.b64encode(gzip.compress(buf.read(), mtime=0)).decode("utf-8")
        )
    return out


def _decode_for_test(encoded: str) -> "np.ndarray":
    """base64 -> gzip -> .npy, i.e. what Java's VectorHelper does on the other side.

    Here rather than in the test so the wire format has exactly one reader in
    this repository, and a change to _encode_as_gzip_b64 that forgot the decoder
    cannot pass.
    """
    return np.load(io.BytesIO(gzip.decompress(base64.b64decode(encoded))))


def _resolve_devices(
    gpu_count: Optional[int], devices: Optional[list[str]] = None
) -> list[str]:
    # An explicit list wins over detection. Its reason for existing is testing:
    # the shard-equivalence test needs more than one worker, and CI runners have
    # no GPUs, so without this the guarantee that N shards equal 1 shard is
    # asserted only on hardware nobody runs the suite on.
    if devices is not None:
        return list(devices)
    available = torch.cuda.device_count()
    if gpu_count is None:
        resolved = available
    else:
        # The clamp was already here; the log was not. A request above what is
        # visible was silently reduced, so a caller that asked for 8 on a 4-GPU
        # node saw 4 workers and no explanation -- indistinguishable from a
        # configuration that had asked for 4.
        resolved = min(gpu_count, available)
        if gpu_count > available:
            logger.warning(
                "gpu_count=%d requested but only %d CUDA device(s) visible; "
                "using %d. More workers than devices share the same GPUs and "
                "slow each other down rather than adding throughput.",
                gpu_count, available, resolved,
            )
    if resolved <= 0:
        logger.info("No CUDA device visible; embedding on CPU")
        return ["cpu"]
    return [f"cuda:{k}" for k in range(resolved)]


class EmbedderWrapper:
    """Deterministic multi-GPU embedder.

    The output is identical for any valid gpu_count, as long as the hardware
    kernels match (same GPU SKU, fp32, deterministic cuBLAS).
    """

    def __init__(
        self,
        model_path: str,
        model_id: str,
        *,
        gpu_count: Optional[int] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        sort_by_length: bool = False,
        precision: str = "fp32",
        devices: Optional[list[str]] = None,
        max_seq_length: Optional[int] = None,
    ):
        """
        Args:
            model_path: Local filesystem path to the model directory
                ``SentenceTransformer`` will load. Opaque to this class.
            model_id: Symbolic identifier stamped into :attr:`fingerprint`.
                Should be stable across hosts/caches — typically
                ``ModelRef.fingerprint`` from ``gitlab-registry-lib``.
            gpu_count: GPUs to shard across; ``None`` = all visible,
                ``0`` = CPU.
            batch_size: Texts per encode call.
            sort_by_length: Group texts of similar length into the same batch so
                padding is not set by the longest outlier. OFF by default: it is
                worth 1.29x with embed_many but it does not produce the same
                vectors, so it is a decision rather than a default. ~1.7x on real
                terminology input; moves vectors by <= 8e-6 (cosine 1.0 to six
                decimals), so it is not byte-identical to input order. See
                :func:`_batches_for`.
            precision: Arithmetic for the forward pass, one of "fp32" (default),
                "tf32", "bf16", "fp16". Worth 2.3x-3.7x on a card with tensor
                cores and NOTHING on the CI GPUs, which have none. See
                :func:`_configure_precision`.
            devices: Explicit device list, overriding ``gpu_count``. Exists so
                the shard-equivalence test can run more than one worker on a
                CPU-only machine; production passes ``gpu_count``.
            max_seq_length: Token limit overriding the model's own; None (the
                default) keeps it, and so every vector. See :func:`_load_model`.
        """
        self.model_path = model_path
        self.model_id = model_id
        self.batch_size = batch_size
        self.sort_by_length = sort_by_length
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        self.precision = precision
        self.max_seq_length = max_seq_length
        self._devices = _resolve_devices(gpu_count, devices)
        # Single-device model cache (see embed()). None until first use.
        self._model = None
        # Multi-device worker pool (see _ensure_pool). None until first use.
        self._procs: list = []
        self._task_queues: list = []
        self._out_queue = None
        self._closed = False
        # One pool round-trip at a time. The workers answer on ONE queue and
        # results are keyed by batch index, so two embed() calls in flight at
        # once would read each other's batches: the first to reach the queue
        # takes whichever key arrives, the other waits for a key that was
        # already consumed (KeyError: 0, int 2026-09-11, the benchmark's
        # concurrent requests against a service whose single-device queries
        # had just moved onto the pool). Callers queue here instead; a
        # worker per device could not have served them faster anyway.
        # Re-entrant because embed_many() takes it and may fall back to
        # embed().
        self._pool_lock = threading.RLock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return None

    def __del__(self):
        # Best-effort: a caller that never used `with` should still not leak
        # four processes holding a GPU each.
        try:
            self.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- pool

    def _ensure_pool(self) -> None:
        """Start one long-lived worker per device, each loading the model once.

        Idempotent, and lazy so that constructing an EmbedderWrapper costs
        nothing: the builder resolves every model up front to read fingerprints
        and would otherwise pay for pools it never uses.
        """
        with self._pool_lock:
            if self._procs:
                return
            self._start_pool()

    def _start_pool(self) -> None:
        ctx = _worker_context()
        ready: "mp.Queue" = ctx.Queue()
        self._out_queue = ctx.Queue()
        self._task_queues = []
        self._procs = []

        for device in self._devices:
            task_queue: "mp.Queue" = ctx.Queue()
            proc = ctx.Process(
                target=_pool_worker,
                args=(device, self.model_path, task_queue, self._out_queue, ready,
                      self.precision, self.max_seq_length),
                daemon=False,
            )
            proc.start()
            self._task_queues.append(task_queue)
            self._procs.append(proc)

        # Every worker must finish loading before any work is dispatched, so a
        # load failure surfaces here rather than as a shard that never returns.
        #
        # Bounded, and the bound matters: a worker killed before it can report
        # (OOM, segfault) sends nothing, and an unbounded get() would then wait
        # forever. That is the exact shape of the failure this module already
        # hit once -- 52 minutes of silence ending in a CI timeout that named
        # nothing -- so waits here check liveness rather than trust the queue.
        errors: list = []
        ready_count = 0
        while ready_count + len(errors) < len(self._procs):
            try:
                key, val = ready.get(timeout=_READY_TIMEOUT_S)
            except _queue_mod.Empty:
                dead = [(p.pid, p.exitcode) for p in self._procs if not p.is_alive()]
                if dead:
                    errors.append(("worker exited before reporting ready", dead))
                    break
                continue
            if key == _ERROR_SENTINEL:
                errors.append(val)
            else:
                ready_count += 1

        if errors:
            self.close()
            raise RuntimeError(f"Embedding worker failed to load the model: {errors}")

    def close(self) -> None:
        """Stop the workers. Safe to call twice, and to call before any start."""
        if self._closed or not self._procs:
            self._closed = True
            return
        self._closed = True
        for task_queue in self._task_queues:
            try:
                task_queue.put(None)
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
        self._procs = []
        self._task_queues = []
        self._out_queue = None

    @property
    def fingerprint(self) -> str:
        from semsearch_embedding import __version__
        return f"core-lib@{__version__}|{self.model_id}"

    def embed_many(self, groups: "dict[str, list[str]]") -> "dict[str, list[str]]":
        """Embed several named groups of texts in ONE dispatch.

        Why this exists: the index builder calls embed() once per (CSV, variant,
        model) and does something with each result before asking for the next.
        Every one of those hand-offs is a moment when all N GPUs have finished
        and are waiting for a single-threaded parent to encode the last result --
        measured on a real CI build, 31% of the embedding phase had every GPU at
        0%, in stretches of 20-48 s that line up exactly with the gaps between
        calls.

        This closes the gap in the only way that does not touch the numbers:

        * Batches are still cut per group, with the same batch size, so a group's
          batchmates are exactly the batchmates it would have had on its own.
          Which device runs a batch does not enter the arithmetic, so the output
          is byte-identical to calling embed() per group -- the shard-equivalence
          test is the same guarantee, extended across groups.
        * All batches are queued at once, so a small group no longer costs a
          whole dispatch-and-drain cycle of its own.
        * A group's vectors are encoded (npy -> gzip -> base64) as soon as that
          group's last batch lands, on a worker thread, while the GPUs are still
          busy with other groups. That is what actually removes the idle: the
          encoding is unavoidable CPU work, but it no longer has to happen
          between the GPU's turns.

        Returns one encoded list per key, in the input order of that key's texts.
        """
        if not groups:
            return {}
        n_dev = len(self._devices)
        if n_dev == 1 and not self._procs:
            return {k: self.embed(v) for k, v in groups.items()}
        if self._closed:
            raise RuntimeError("embed_many() called on a closed EmbedderWrapper")

        # (group, index within that group) for every batch, in a stable order.
        prepared = {
            k: _batches_for(v, self.batch_size, self.sort_by_length)
            for k, v in groups.items()
        }
        per_group: dict[str, list[list[str]]] = {k: b for k, (b, _) in prepared.items()}
        inverses = {k: inv for k, (_, inv) in prepared.items()}
        flat: list[tuple[str, int, list[str]]] = [
            (k, i, b) for k in groups for i, b in enumerate(per_group[k])
        ]
        empty = {k: [] for k, v in groups.items() if not v}
        if not flat:
            return empty

        _configure_torch_determinism()
        self._ensure_pool()
        with self._pool_lock:
            return self._embed_many_pooled(groups, per_group, inverses, flat, empty, n_dev)

    def _embed_many_pooled(self, groups, per_group, inverses, flat, empty, n_dev) -> dict[str, list[str]]:
        # Round-robin, NOT contiguous. embed() slices one group's batches across
        # the devices, so every device gets a proportional share of that group.
        # Slicing the concatenation of all groups contiguously does not: the
        # batches arrive grouped by CSV, and the CSVs differ enormously in how
        # much a batch of theirs costs. Measured on the real corpus at batch 32,
        # a contiguous 8-way split hands one device 118 batches of ORPHA and
        # LOINC (padded cost 35,674) and another 118 batches of SNOMED (16,045)
        # -- a 2.22x imbalance, and the slowest device sets the wall time. It
        # made embed_many SLOWER than the per-CSV loop it replaces: 66.8 s
        # against 37.3 s on 8 GPUs.
        #
        # Dealing round-robin at batch granularity interleaves the CSVs across
        # devices and takes the same measurement to 1.05x. Which device runs a
        # batch does not enter the arithmetic, so this is still byte-identical.
        for d, task_queue in enumerate(self._task_queues):
            shard = [(gi, flat[gi][2]) for gi in range(d, len(flat), n_dev)]
            if shard:
                task_queue.put(shard)

        remaining = {k: len(per_group[k]) for k in groups if per_group[k]}
        parts: dict[str, list] = {k: [None] * len(per_group[k]) for k in remaining}
        pending: dict[str, object] = {}
        results: dict[str, list[str]] = dict(empty)
        errors: list = []
        received = 0
        # One pool for the whole call: encoding a finished group overlaps with
        # the GPUs still working on the others.
        with ThreadPoolExecutor(max_workers=_ENCODE_THREADS) as encoders:
            while received < len(flat) and not errors:
                try:
                    key, val = self._out_queue.get(timeout=_RESULT_TIMEOUT_S)
                except _queue_mod.Empty:
                    dead = [(p.pid, p.exitcode) for p in self._procs if not p.is_alive()]
                    if dead:
                        errors.append(("worker exited", dead))
                        break
                    continue
                if key == _ERROR_SENTINEL:
                    errors.append(val)
                    break
                group, local_idx, _ = flat[key]
                parts[group][local_idx] = val
                received += 1
                remaining[group] -= 1
                if remaining[group] == 0:
                    matrix = _restore(np.concatenate(parts.pop(group), axis=0),
                                      inverses[group])
                    pending[group] = encoders.submit(_encode_as_gzip_b64, matrix)
            if errors:
                for fut in pending.values():
                    fut.cancel()
                self.close()
                raise RuntimeError(f"Embedding worker failed: {errors}")
            for group, fut in pending.items():
                results[group] = fut.result()
        return results

    def embed(self, texts: list[str]) -> list[str]:
        if not texts:
            return []

        batches, inverse = _batches_for(texts, self.batch_size, self.sort_by_length)
        n_dev = len(self._devices)

        # Single device: no subprocess overhead. Same batching, same model,
        # same determinism flags, same per-batch encode call as workers —
        # so the output bytes match the multi-device path.
        #
        # UNLESS the pool is already up. A service that called _ensure_pool()
        # to have the weights on the card before the first query used to get
        # nothing for it here: this branch loaded the model a second time,
        # in-process, on that first query -- every model held twice, once by
        # a worker that never answered and once by the service (stage's card
        # at 10.9 of 11 GiB with three models on it, 2026-09-06), and the
        # first query still the slow one. With workers running, they answer.
        if n_dev == 1 and not self._procs:
            if self._model is None:
                _configure_torch_determinism()
                # Load ONCE per process and cache: long-lived services
                # (rerank) call embed() per request, and a fresh 2.2 GB model
                # load per call is both slow and -- with accelerate installed --
                # intermittently fails with "Cannot copy out of meta tensor".
                # _load_model retries that specific failure, which is what the
                # deployed service needed: it is per attempt, not per model, and
                # a caller that gave up on the first one lost a model that was
                # about to work for the life of the process.
                #
                # ONLY published on success. A wrapper that cached a half-loaded
                # model stayed broken for every later request; assigning after
                # the call returns means a failed load leaves self._model None
                # and the next request tries again.
                self._model = _load_model(
                    self.model_path, self._devices[0], max_seq_length=self.max_seq_length)
            autocast_dtype = _configure_precision(self.precision)
            pieces = [_encode_batch(self._model, b, autocast_dtype) for b in batches]
            return _encode_as_gzip_b64(_restore(np.concatenate(pieces, axis=0), inverse))

        if self._closed:
            raise RuntimeError("embed() called on a closed EmbedderWrapper")

        slices = _contiguous_slices(len(batches), n_dev)
        shards = [
            [(bi, batches[bi]) for bi in range(start, stop)]
            for (start, stop) in slices
        ]

        # Workers are started once and reused, NOT started per call.
        #
        # They are `spawn`ed, and each loads the model itself. This used to load
        # the model once on CPU here and `fork`, so workers inherited the weights
        # copy-on-write and only paid a CPU->GPU memcpy. That saved ~70-100 s of
        # redundant disk reads per run and deadlocked the pipeline instead.
        #
        # `fork` copies only the calling thread. Every lock held by any OTHER
        # thread at that instant stays locked forever in the child — and by the
        # time we get here the parent is deep in torch, which is thoroughly
        # threaded (128 OS threads after a bare CPU model load on a 384-core
        # host, 704 after a single encode). The children then block on the
        # first inherited lock they touch. Observed on lucene-index-builder
        # pipelines 537343 and 537387: all four workers parked in
        # `model.to(cuda:N)` -> `torch.cuda._lazy_init` -> `_device_count_nvml`
        # -> `_parse_visible_devices`, every GPU at 0% with 3 MiB allocated (no
        # CUDA context was ever created), the parent blocked on `queue.get()`,
        # and the job killed by the CI timeout after ~52 minutes of silence.
        #
        # `spawn` gives each worker a clean interpreter, so there is nothing to
        # inherit and nothing to race. What it costs is a model load per worker
        # — which is why they are now kept alive across calls instead of being
        # rebuilt for every embed(). A single-model index build made 16 calls
        # and paid 64 loads; the five-model manifest would have paid 320.
        #
        # `forkserver` (2026-09-11) keeps that property -- the server process
        # has imported this module and done nothing else: no CUDA context, no
        # encode, nothing running -- and drops the ~10 s interpreter start
        # from every worker. See workers.py.
        _configure_torch_determinism()
        self._ensure_pool()
        with self._pool_lock:
            return self._embed_pooled(batches, shards, inverse)

    def _embed_pooled(self, batches, shards, inverse) -> list[str]:
        total_expected = 0
        for task_queue, shard in zip(self._task_queues, shards):
            if not shard:
                continue
            total_expected += len(shard)
            task_queue.put(shard)

        results: dict[int, np.ndarray] = {}
        errors: list = []
        while len(results) < total_expected and not errors:
            try:
                key, val = self._out_queue.get(timeout=_RESULT_TIMEOUT_S)
            except _queue_mod.Empty:
                dead = [
                    (p.pid, p.exitcode) for p in self._procs if not p.is_alive()
                ]
                if dead:
                    # A worker died without reporting: without this the parent
                    # waits on a result that can never arrive, which is how the
                    # fork deadlock presented — an hour of silence, then a
                    # timeout that named nothing.
                    errors.append(("worker exited", dead))
                    break
                continue
            if key == _ERROR_SENTINEL:
                errors.append(val)
                break
            results[key] = val

        if errors:
            self.close()
            raise RuntimeError(f"Embedding worker failed: {errors}")

        ordered = [results[bi] for bi in range(len(batches))]
        return _encode_as_gzip_b64(_restore(np.concatenate(ordered, axis=0), inverse))
