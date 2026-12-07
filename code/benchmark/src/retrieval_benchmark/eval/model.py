"""Dense embedding model wrapper for BEIR retrieval.

beir's ``DenseRetrievalExactSearch`` only needs an object exposing
``encode_queries`` and ``encode_corpus``. :class:`PrefixedSentenceBERT` wraps a
SentenceTransformer so E5-style asymmetric prefixes are applied automatically
when the model id looks like an E5 model.

Heavy imports (sentence-transformers -> torch) are deferred to instantiation so
that importing this module stays cheap.
"""

from __future__ import annotations

import pathlib

# E5 models are trained with asymmetric prefixes; without them retrieval quality
# drops noticeably. Other models (e.g. BioLORD, Arctic) use no prefix by default.
E5_QUERY_PREFIX = "query: "
E5_DOC_PREFIX = "passage: "

def _encoding_path_digest() -> str:
    """A hash of this file, standing in for "the encoding path changed".

    This used to be `_CACHE_VERSION = 2`, an integer someone had to remember to
    bump whenever a change here moved vectors -- pooling, prefixes, the dtype
    that leaves _encode. That is a habit, not a mechanism, and the failure mode
    of a forgotten bump is a cache that serves vectors produced by code that no
    longer exists: confident, specific, wrong numbers with nothing in the output
    to suggest anything happened.

    Hashing the source makes it automatic. It is deliberately coarse -- editing
    a comment here invalidates the cache -- because the cost of that is
    re-encoding, and the cost of the opposite mistake is a wrong result nobody
    catches. Cheap direction, expensive direction.

    Read at import and never again: the file cannot change under a running
    process, and a per-call read would put a stat in the hash of every batch.
    """
    import hashlib

    try:
        source = pathlib.Path(__file__).read_bytes()
    except OSError:
        # Running from a zipimport or a stripped install. Fall back to the
        # module's version rather than silently keying on nothing.
        return "unreadable"
    return hashlib.sha256(source).hexdigest()[:16]


#: Covers the inputs' code half: the key covers what was encoded, this covers
#: what encoded it. See _encoding_path_digest.
_CACHE_VERSION = _encoding_path_digest()


class UnresolvedWeights(RuntimeError):
    """The loaded model's files could not be identified.

    Fatal rather than degraded. The cache key exists to make it impossible to
    serve vectors produced by different weights; a key that quietly drops the
    one component describing the weights still looks like a key and no longer
    is one.
    """


def _weights_fingerprint(model) -> str:
    """What the loaded model's files actually are, not what they are called.

    The cache key held the model ID -- `FremyCompany/BioLORD-2023-M` -- and an
    ID is a name, not a checksum. Publish a new revision under the same name,
    or let a HuggingFace cache refresh, and every vector changes while the key
    does not. That is the shape of cache bug that produces confident, wrong
    numbers with nothing in the output to suggest anything happened.

    For a hub model this returns the SNAPSHOT COMMIT: the directory HuggingFace
    resolved the weights from is named after the revision, which is precisely
    "which checkpoint is this" and is the same string on every machine that
    holds the same checkpoint. For a local directory it is the file names and
    sizes -- not mtimes, which differ between two copies of identical bytes and
    would make a shared cache miss every time.

    THIS USED TO RETURN "unresolved" AND ALWAYS DID. It looked for a directory
    at `config._name_or_path`, which for a hub model is the repo id and never a
    path, so `isdir` failed on every model this benchmark has ever run and the
    weights component silently vanished from every key -- while the README said
    it was there. Degrading quietly is how that survived; raising is how it
    cannot happen again.
    """
    import os

    module = model._first_module()
    name = getattr(getattr(module, "auto_model", None), "config", None)
    name = getattr(name, "_name_or_path", None)
    if not isinstance(name, str) or not name:
        raise UnresolvedWeights(
            "the loaded model does not say what it was loaded from, so its "
            "weights cannot be identified and no cache key can be trusted"
        )

    # A path on disk: fingerprint the files themselves.
    if os.path.isdir(name):
        parts = []
        for root, _dirs, files in os.walk(name):
            for entry in sorted(files):
                full = os.path.join(root, entry)
                try:
                    size = os.stat(full).st_size
                except OSError:
                    continue
                parts.append(f"{os.path.relpath(full, name)}:{size}")
        if not parts:
            raise UnresolvedWeights(f"{name} is a directory with no files in it")
        return "dir:" + "|".join(sorted(parts))

    # A hub id: the snapshot directory is named after the revision.
    try:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(name, local_files_only=True)
    except Exception as cause:  # not cached, offline, not a hub id
        raise UnresolvedWeights(
            f"cannot identify the weights behind {name!r}: {cause}"
        ) from cause
    return "hub:" + os.path.basename(os.path.normpath(snapshot))


def _environment_key(devices) -> str:
    """Everything outside this file that decides what a vector comes out as.

    Measured, not assumed: the same torch and the same texts on a GTX 1080 Ti
    and an RTX 6000 Ada moved 42 of 176 benchmark metrics. Different
    architectures select different matmul kernels and reduce in a different
    order. A cache written on one card and served to the other would put two
    machines' arithmetic inside one set of numbers, and nothing downstream
    could tell.

    Library versions are here for the same reason one step removed: a torch or
    sentence-transformers upgrade can change kernels, pooling or dtype defaults
    without anything in this repository changing at all.
    """
    import torch

    try:
        import sentence_transformers
        st_version = sentence_transformers.__version__
    except Exception:
        st_version = "?"
    try:
        import transformers
        tf_version = transformers.__version__
    except Exception:
        tf_version = "?"

    gpus = "cpu"
    try:
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            gpus = ",".join(sorted({torch.cuda.get_device_name(i) for i in range(n)}))
    except Exception:
        gpus = "?"

    return f"torch={torch.__version__};st={st_version};tf={tf_version};gpu={gpus};n={len(devices or []) or 1}"


class PrefixedSentenceBERT:
    """A beir-compatible dense model that prepends query/document prefixes.

    beir's DRES only needs an object exposing ``encode_queries`` and
    ``encode_corpus``. We wrap SentenceTransformer so E5-style prefixes are
    applied automatically when the model name looks like an E5 model.
    """

    def __init__(
        self,
        model_path: str,
        sep: str = " ",
        device: str | None = None,
        devices: list[str] | None = None,
        cache_dir: str | None = None,
        encode_block_size: int | None = None,
        **kwargs,
    ):
        # Lazy import: pulling in sentence_transformers loads torch, which we
        # only want to pay for when a dense model is actually instantiated.
        from sentence_transformers import SentenceTransformer

        # `<model_id>#cls` forces CLS-token pooling. Needed for SapBERT: its
        # checkpoint ships without a sentence-transformers config, so the plain
        # load below auto-wraps it with MEAN pooling — which is exactly what
        # production does (core-lib's EmbedderWrapper is a plain
        # SentenceTransformer(path) over the same registry files), but not what
        # the SapBERT authors trained (CLS representation). Benchmark both:
        # the bare id measures the model as deployed, `#cls` as intended, and
        # the delta is what the deployed pooling choice costs.
        model_path, _, variant = model_path.partition("#")
        if variant == "cls":
            from sentence_transformers import models

            transformer = models.Transformer(model_path)
            pooling = models.Pooling(
                transformer.get_word_embedding_dimension(), pooling_mode="cls"
            )
            self.model = SentenceTransformer(
                modules=[transformer, pooling], device=device, **kwargs
            )
        elif variant:
            raise ValueError(f"unknown model variant {variant!r}; only 'cls' is supported")
        else:
            self.model = SentenceTransformer(model_path, device=device, **kwargs)

        self.sep = sep
        is_e5 = "e5" in model_path.lower()
        self.query_prefix = E5_QUERY_PREFIX if is_e5 else ""
        self.doc_prefix = E5_DOC_PREFIX if is_e5 else ""

        # Multi-GPU encoding. A dense evaluation is almost entirely corpus
        # encoding -- snomed-de is 118,790 documents against 77,278 queries --
        # and it ran on one device while the rest of the node sat idle.
        # sentence-transformers spawns one worker per target device and splits
        # the input across them; order is preserved, so beir still sees the
        # embeddings in the order it passed the texts.
        #
        # Started once here rather than per encode() call: the workers each load
        # the model, and encode_queries/encode_corpus are called once per
        # evaluation, so a per-call pool would pay that load twice.
        #
        # OPT-IN, and it is not bit-identical to single-device encoding.
        # encode() sorts its input by length to minimise padding; with a pool
        # that sort happens within each worker's chunk rather than across the
        # whole input, so a text gets different batchmates, different padding
        # and last-bit-different embeddings. Measured on icdo3-de/inclusion with
        # multilingual-e5-small, one worker vs two:
        #
        #     NDCG@10, NDCG@100, Recall@10, Recall@100   identical
        #     MRR@10                                     +0.00036
        #
        # Recall cannot see tie order and NDCG@10 did not here; MRR keys off the
        # rank of the first relevant document, so it is the metric that moves
        # when near-tied scores reorder. Use this to iterate quickly, and record
        # published numbers single-device -- or accept a ~4e-4 MRR difference
        # against previously recorded runs.
        # Encoded-text cache. A sweep re-encodes the same corpora and the same
        # query sets every time it runs -- roughly 3 million texts across six
        # models -- and almost all of the 155 minutes it takes is exactly that.
        # Nothing about those vectors depends on the code being iterated on, so
        # a second run of the same combination should not pay for them again.
        #
        # The key is the sha256 of everything that changes the output: the model
        # id (variant included), the prefix, the number of devices (which is not
        # bit-identical to one -- see above), and the texts themselves. A cached
        # entry therefore cannot be served to a different model, a different
        # prefix or a different device count.
        #
        # What the key CANNOT see is a change to this file. Bump _CACHE_VERSION
        # when the encoding path changes in a way that moves vectors.
        self._cache_dir = cache_dir
        # Fixed corpus-encoding block size, decoupling the cache key from beir's
        # VRAM-derived chunking. None keeps the historical behaviour, where the
        # two are the same number.
        self.encode_block_size = encode_block_size
        self._model_key = model_path + ("#" + variant if variant else "")
        # Resolved once: both are constant for the life of this object, and
        # walking the model directory per encode() call would cost more than
        # the lookup saves.
        self._environment = _environment_key(devices)
        self._weights = _weights_fingerprint(self.model)

        self._pool = None
        if devices and len(devices) > 1:
            self._pool = self.model.start_multi_process_pool(target_devices=devices)
            self.devices = list(devices)
        else:
            self.devices = [device] if device else []

    def close(self) -> None:
        """Release everything this encoder holds. Safe to call more than once.

        Stopping the worker pool was not enough, and the gap is what kept this
        benchmark off the SLURM cards. A sweep evaluates several models in ONE
        process; each one loads weights onto the GPU, and nothing dropped them
        between evaluations. Python's collector eventually would, but torch's
        caching allocator holds the freed blocks anyway, so the resident
        footprint only ever grew.

        On a 48 GB workstation three models fit and nobody noticed. On an 11 GB
        GTX 1080 Ti — which is what the cluster has — the third model has
        nowhere to go, and the sweep dies partway through with an OOM that looks
        like the last model being too big rather than the first two never having
        left.

        Releasing here is pure memory hygiene: it changes no vector and no
        metric, it only decides whether the run finishes.
        """
        if self._pool is not None:
            self.model.stop_multi_process_pool(self._pool)
            self._pool = None

        model, self.model = getattr(self, "model", None), None
        if model is None:
            return
        del model

        try:
            import gc

            import torch

            # The collector first: empty_cache only returns blocks that nothing
            # references, so doing it the other way round frees nothing.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 — a CPU-only or torch-less run is fine
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return None

    def _cache_path(self, texts: list[str], prefix: str):
        import hashlib
        import os

        h = hashlib.sha256()
        h.update(
            f"{_CACHE_VERSION}\x00{self._model_key}\x00{prefix}\x00"
            f"{len(self.devices) or 1}\x00{self.encode_block_size}\x00"
            f"{self._environment}\x00{self._weights}\x00{len(texts)}\x00".encode()
        )
        for t in texts:
            h.update(t.encode("utf-8"))
            h.update(b"\x00")
        safe = self._model_key.replace("/", "_").replace("#", "-")
        return os.path.join(self._cache_dir, safe, h.hexdigest()[:32] + ".npy")

    def _encode_cached(self, texts: list[str], batch_size: int, prefix: str, **kwargs):
        import os

        import numpy as np

        path = self._cache_path(texts, prefix)
        if os.path.exists(path):
            out = np.load(path)
        else:
            out = np.asarray(self._encode(texts, batch_size,
                                          **{**kwargs, "convert_to_tensor": False}))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Write-then-rename: a sweep interrupted mid-write must not leave a
            # truncated .npy that the next run happily loads as embeddings.
            # Written through a file object, not by name: np.save appends ".npy"
            # to a path that lacks it, so a ".tmp" name would be saved one place
            # and renamed from another.
            tmp = path + f".{os.getpid()}.tmp.npy"
            with open(tmp, "wb") as fh:
                np.save(fh, out)
            os.replace(tmp, path)
        if kwargs.get("convert_to_tensor"):
            import torch

            # On the model's device, not wherever torch.from_numpy leaves it.
            # The uncached path is model.encode(convert_to_tensor=True), which
            # returns a CUDA tensor; from_numpy returns a CPU one, and beir then
            # computes the query x corpus similarity on the CPU instead of the
            # GPU. Same vectors, different accumulation order, and metrics moved
            # in the fourth decimal -- which is exactly the kind of difference a
            # cache is supposed to be incapable of producing.
            return torch.from_numpy(out).to(self.model.device)
        return out

    def _encode(self, texts: list[str], batch_size: int, **kwargs):
        if self._pool is None:
            return self.model.encode(texts, batch_size=batch_size, **kwargs)

        # encode_multi_process takes a narrower kwarg set than encode(): it
        # always returns numpy and has no per-call progress bar, so beir's
        # convert_to_tensor is honoured here instead of being passed through.
        convert_to_tensor = kwargs.pop("convert_to_tensor", False)
        kwargs.pop("show_progress_bar", None)
        kwargs.pop("convert_to_numpy", None)
        embeddings = self.model.encode_multi_process(
            texts, self._pool, batch_size=batch_size, **kwargs
        )
        if convert_to_tensor:
            import torch

            embeddings = torch.from_numpy(embeddings)
        return embeddings

    def encode_queries(self, queries: list[str], batch_size: int = 32, **kwargs):
        texts = [self.query_prefix + q for q in queries]
        if self._cache_dir:
            return self._encode_cached(texts, batch_size, "q", **kwargs)
        return self._encode(texts, batch_size, **kwargs)

    def encode_corpus(self, corpus, batch_size: int = 32, **kwargs):
        # corpus items are dicts with "title" and "text".
        texts = [
            self.doc_prefix + (doc.get("title", "") + self.sep + doc.get("text", "")).strip()
            for doc in corpus
        ]
        if self.encode_block_size:
            return self._encode_in_blocks(texts, batch_size, "d", **kwargs)
        if self._cache_dir:
            return self._encode_cached(texts, batch_size, "d", **kwargs)
        return self._encode(texts, batch_size, **kwargs)

    def _encode_in_blocks(self, texts: list[str], batch_size: int, prefix: str, **kwargs):
        """Encode in fixed-size blocks, whatever size the caller asked for.

        This is the fix for a specific coupling. beir chunks the corpus by a
        size derived from FREE VRAM, and hands each chunk to `encode_corpus` —
        so the chunk is simultaneously the score-matrix budget (which wants to
        be large and machine-specific) and the cache key (which needs to be
        neither). A run that starts with a fuller card chunks differently and
        misses every entry a previous run wrote.

        Blocking here breaks the two apart: encoding always sees the same
        canonical block boundaries, so its cache keys are stable across
        machines, while beir's scoring loop keeps the adaptive chunk size that
        makes it fast. That is what makes an 11 GB SLURM card and a 48 GB
        workstation share a cache — and it is what lets the benchmark run on a
        card that cannot hold a whole corpus chunk at all.

        The vectors this produces are not bit-identical to the unblocked path:
        sentence-transformers length-sorts within each call, so the grouping
        changes the last bits. Measured, that does not move a metric — 18, 5 and
        3 chunks on snomed-de all score nDCG@10 0.8713 — but it is a real
        difference and it is why this is opt-in rather than assumed.
        """
        import numpy as np

        block = self.encode_block_size
        want_tensor = kwargs.get("convert_to_tensor")
        parts = []
        for i in range(0, len(texts), block):
            chunk = texts[i : i + block]
            if self._cache_dir:
                out = self._encode_cached(
                    chunk, batch_size, prefix, **{**kwargs, "convert_to_tensor": False}
                )
            else:
                out = self._encode(
                    chunk, batch_size, **{**kwargs, "convert_to_tensor": False}
                )
            parts.append(np.asarray(out))

        stacked = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        if want_tensor:
            import torch

            # Same device the uncached path returns on — beir scores on
            # whatever it is handed, and a CPU tensor here moves the whole
            # similarity computation off the GPU.
            return torch.from_numpy(stacked).to(self.model.device)
        return stacked
