"""
Orchestrator script that:
1. Calls Java AnyFromPackage to process FHIR packages and generate CSV using JPype
2. Waits for it to finish
3. Reads the generated CSV
4. Embeds the vectors using the Python embedder (parallel across GPUs)
5. Writes the output to the output folder
6. Builds a Lucene index from the embedded CSV files (parallel decode on CPUs)
"""

# CUBLAS determinism flag MUST be set before torch / transformers import CUDA
# state. Importing semsearch_embedding.embedder below triggers that, so we set
# it first. See embedder.py for the full rationale.
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import re
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import jpype
import jpype.imports
from jpype.types import *
import shutil
import tarfile
import json
from datetime import datetime, timezone
from typing import Optional
from semsearch_embedding import EmbedderWrapper
from semsearch_embedding.embedder import DEFAULT_BATCH_SIZE, PRECISIONS

from . import templates


# ---------------------------------------------------------------- instrumentation

_MARK_PATH = os.environ.get("RESMON_EVENTS")


class mark:
    """Timestamp a build phase into $RESMON_EVENTS for the resource plot.

    A no-op when the variable is unset, so an unmonitored run pays nothing and
    nothing here can fail a build. Used both as a context manager (a phase, which
    becomes a shaded band) and as a call (a point event).

        with mark("embed sapbert"):   ...
        mark.point("csv written")

    The file is the one `slurm-monitor start` creates (cluster
    tooling); inside the
    container it is reached through the /tmp/output bind mount.
    """

    def __init__(self, label: str):
        self.label = label

    @staticmethod
    def _emit(label: str, kind: str) -> None:
        if not _MARK_PATH:
            return
        try:
            import time
            with open(_MARK_PATH, "a") as fh:
                fh.write(json.dumps({"t": time.time(), "label": label, "kind": kind}) + "\n")
        except OSError:
            pass  # instrumentation must never break a build

    @staticmethod
    def point(label: str) -> None:
        mark._emit(label, "point")

    def __enter__(self):
        self._emit(self.label, "phase-start")
        return self

    def __exit__(self, *exc):
        self._emit(self.label, "phase-end")
        return False



def _sha256(path: Path) -> str:
    """Streamed sha256 of a file — the FHIR package tarballs are small, but
    streaming keeps this honest if a future input is not."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_cpu_count(explicit: Optional[int]) -> int:
    """Pick CPU count for Lucene parallelism. Priority:
    explicit CLI → SSB_CPU_COUNT env → sched_getaffinity (what srun -c gave us)
    → os.cpu_count()."""
    if explicit is not None and explicit > 0:
        return explicit
    env = os.environ.get("SSB_CPU_COUNT")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _resolve_gpu_count(explicit: Optional[int]) -> int:
    """Pick GPU count: explicit CLI → SSB_GPU_COUNT env → auto-detect, then
    clamped to the number of devices actually visible. Returning 0 forces the CPU
    fallback inside EmbedderWrapper.

    The auto-detect runs in a SUBPROCESS on purpose. ``torch.cuda.device_count()``
    initialises NVML in the calling process, and NVML is not fork-safe --
    EmbedderWrapper deliberately loads the model on CPU and then forks one worker
    per GPU (copy-on-write), and embedder.py's own comment states the precondition:
    the parent must not make *any* CUDA call before that fork.

    Detecting in a subprocess keeps this process free of NVML/CUDA state, which
    is cheap hygiene and worth keeping on its own.

    It is NOT what fixed the multi-GPU deadlock this was first written for.
    That was the theory after pipeline 537343; pipeline 537387 disproved it by
    hanging identically with SSB_GPU_COUNT set, so torch was never touched here
    at all. The real cause was locks inherited through ``fork`` in the embedder,
    fixed in core-lib d5a623b by spawning the workers instead.
    """
    requested: Optional[int] = None
    source = ""
    if explicit is not None and explicit >= 0:
        requested, source = explicit, "--gpu-count"
    else:
        env = os.environ.get("SSB_GPU_COUNT")
        if env and env.isdigit():
            requested, source = int(env), "SSB_GPU_COUNT"

    visible = _detect_visible_gpus()

    # A request is a ceiling, not a promise. Asking for 8 on a 4-GPU node used to
    # be reported as 8 here while the embedder quietly ran 4 -- so the build log
    # disagreed with the build, and a node that came up with fewer GPUs than the
    # CI variable claimed looked like a slow run rather than a smaller one.
    if requested is None:
        return visible
    if visible is not None and requested > visible:
        print(
            f"{source}={requested} but only {visible} GPU(s) visible; using {visible}. "
            "The extra workers would contend for the same devices, not add throughput."
        )
        return visible
    return requested


def _detect_visible_gpus() -> Optional[int]:
    """How many CUDA devices this process can actually see, or None if unknown.

    Runs in a SUBPROCESS on purpose. ``torch.cuda.device_count()`` initialises
    NVML in the calling process, and NVML is not fork-safe -- EmbedderWrapper
    loads the model on CPU and then starts one worker per GPU, and embedder.py's
    own comment states the precondition: the parent must not make *any* CUDA call
    before that. Detecting out-of-process keeps this process free of NVML state.

    None (not 0) when detection fails, so a broken detector cannot silently
    demote an explicit request to CPU.
    """
    import subprocess
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
            capture_output=True, text=True, timeout=180, check=True,
        )
        return int(proc.stdout.strip() or 0)
    except Exception as exc:
        print(f"GPU auto-detect failed ({exc!r}); cannot verify the requested count")
        return None


def _model_max_seq_length(model_path) -> Optional[int]:
    """The token limit a sentence-transformers model loads with, or None if unknown.

    Resolved the way sentence-transformers does: its module config
    (sentence_bert_config.json, or sentence_xlm-roberta_config.json for e5 and
    the like), else the tokenizer's model_max_length. arctic has neither config
    and runs at its tokenizer's 8192.
    """
    path = Path(model_path)
    for config_file in sorted(path.glob("sentence_*config.json")):
        try:
            limit = json.loads(config_file.read_text()).get("max_seq_length")
        except (OSError, ValueError):
            continue
        if limit:
            return int(limit)
    try:
        limit = json.loads((path / "tokenizer_config.json").read_text()).get("model_max_length")
    except (OSError, ValueError):
        return None
    return int(limit) if limit and limit < 10**9 else None


def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


#: Set by main() when --dev-metadata is passed. A local throughput run cannot
#: name the commits a published index must name -- core-lib is an editable
#: checkout there, with no PEP 610 vcs_info to read -- and the build refuses
#: rather than guessing. That refusal is right for anything that could be
#: published and wrong for a build whose only purpose is to be timed, so the
#: escape is explicit, off by default, and recorded IN the artifact as
#: "dev_build": true rather than being papered over.
_DEV_METADATA = False


def _require_core_lib_info() -> dict:
    """Version and commit of the core-lib this build used; fatal when the commit is unset.

    An index that cannot say which core-lib produced it cannot be checked against
    the service that will query it, and that check is the whole point of the
    field. The Dockerfile pins CORE_LIB_COMMIT as a build ARG and re-exports it,
    so this is set in any real build; it is missing only when someone runs the
    builder against a working-tree core-lib, where the answer is genuinely
    unknown rather than merely unstated.
    """
    from semsearch_embedding import core_lib_info

    try:
        info = core_lib_info()
    except RuntimeError:
        if not _DEV_METADATA:
            raise
        return {"version": None, "commit": None, "dev_build": True}
    # An editable checkout names its HEAD, plus a hash of its uncommitted
    # changes ("<HEAD>+dirty.<hex>", semsearch_embedding.core_lib_commit):
    # enough for the local stack to pair this index with a GPU service running
    # the same tree, never a commit an image could be built from.
    if info.get("editable"):
        if not _DEV_METADATA:
            raise SystemExit(
                f"core-lib is an editable checkout here ({info['commit']}), which "
                "nothing published may record. Build from the image, or pass "
                "--dev-metadata for a local index.")
        return {**info, "dev_build": True}
    if not info.get("commit"):
        if _DEV_METADATA:
            return {**info, "commit": None, "dev_build": True}
        raise SystemExit(
            "CORE_LIB_COMMIT is not set, so this build cannot record which core-lib "
            "produced its vectors. search-service compares that against the embed "
            "service and refuses to start without it. Set it to the commit core-lib "
            "was installed from."
        )
    return info


def _terminology_key(csv: Path) -> str:
    """A terminology's name in the dev subset options: its CSV's name without
    the publisher prefix or the version -- bfarm.terminologien.ops-2026.0.0.csv
    is ``ops``, the snapshot's snomed-ct.csv ``snomed-ct``."""
    stem = csv.stem.removeprefix("bfarm.terminologien.")
    return re.sub(r"-\d[\w.]*$", "", stem)


def _require_builder_info() -> dict:
    """Version and commit of this builder; fatal when the commit is unknown.

    The commit is baked into the image by the Dockerfile from CI_COMMIT_SHA, into
    a file rather than an environment variable: the overlay-run path builds the
    runtime environment by parsing the Dockerfile as text, so `ENV X=${Y}` arrives
    as the literal "${Y}". A published index recorded exactly that once.

    Fatal when missing for the same reason core_lib is: an artifact that cannot
    say what produced it cannot be checked later, and "unknown" recorded as a
    value is worse than a build that stops.
    """
    from importlib.metadata import version

    commit_file = Path("/usr/src/app/.builder-commit")
    commit = commit_file.read_text().strip() if commit_file.is_file() else ""
    if not commit:
        if _DEV_METADATA:
            return {"version": version("lucene-index-builder"), "commit": None,
                    "dev_build": True}
        raise SystemExit(
            "This build cannot say which commit of lucene-index-builder produced it. "
            "CI_COMMIT_SHA was not forwarded to the image build -- check "
            "BUILDKIT_BUILD_ARGS in .gitlab-ci.yml -- or the build is running outside "
            "the image, where the answer is genuinely unknown."
        )
    return {"version": version("lucene-index-builder"), "commit": commit}


#: HNSW graph density, and why it is not Lucene's default.
#:
#: Lucene defaults to maxConn 16 and beamWidth 100. Those are not enough for
#: this corpus. Index 2026.09.23-cbbc290a was built at them and failed the e2e
#: ANN gate on ONE field -- BioLORD's templated vectors, recall_vectors 0.9625
#: against a 0.98 floor -- while every other field in the same index measured
#: 1.0. German terminology display texts repeat, so templated vectors come out
#: duplicate-dense (57 of those 72 misses were twins of a hit), and at 16 links
#: per node a duplicate cluster ended up with no path into it from the entry
#: point. That is why no SEARCH beam helped: k of 1000, 4000 and 16000 all
#: returned 0.9625 exactly. A node with no path to it is not reachable at any
#: depth, so the knob had to be build-side.
#:
#: Rebuilt at 32/200 (2026.09.23-6bd693a4) that field measures 1.0000 with two
#: misses, both twins, and every other field 1.0000 bar arctic bare at 0.9975.
#: It cost 2.3 minutes of build time: 45.5 against 43.2.
#:
#: The five-model index passed at the defaults, which is worth knowing: it had
#: margin to spare rather than a better graph, and the margin is what the
#: pruning spent. These are defaults here, not flags in the Dockerfile's CMD,
#: so a build started any other way gets the graph the gate accepts.
HNSW_MAX_CONN = 32
HNSW_BEAM_WIDTH = 200

#: The merge side of the writer: HNSW merge workers on, the forced merge off.
#:
#: Measured 2026-10-21 on one build's CSVs, swept
#: through the services. Merge workers (cpu_count / 2 threads per merged graph,
#: from a scheduler allowed cpu_count threads) do not make the write faster --
#: 300 s on 64 CPUs against 291 s without, 351 s on 32 -- but the graphs they
#: merge are as good as `ordered`'s: recall at a walk of 10 0.954 against 0.937
#: (0.932 for today's 32 CPUs), single ANN calls 42 ms at the median against 47,
#: and every field at the service's walk >= 0.997, where without them one fell
#: to 0.979 (under the e2e gate). No benchmark row moved further than 0.0012.
#:
#: Merging down to ONE segment (FORCE_MERGE_SEGMENTS=1) is a lot faster to
#: search -- 8.2 ms at the median instead of 32.9 for the published index,
#: recall at a walk of 10 0.985 -- and costs 264 s on 64 CPUs (1,338 s without
#: workers). It stays off: snomed-de/synonym/e5_large_bare R@100 fell 0.0074
#: below its exhaustive row, further than two builds of the same CSVs differ
#: (0.0037). SSB_FORCE_MERGE_SEGMENTS=1 turns it on; 0 turns each knob off.
FORCE_MERGE_SEGMENTS = 0


def _resolve_merge_settings(
    cpu_count: int,
    merge_workers: "int | None",
    merge_threads: "int | None",
    force_merge_segments: "int | None",
) -> "tuple[int, int, int]":
    """(HNSW merge workers, merge threads, segments to force-merge to); None takes the
    default derived from the CPUs the build was given, 0 switches the setting off."""
    return (
        max(1, cpu_count // 2) if merge_workers is None else merge_workers,
        cpu_count if merge_threads is None else merge_threads,
        FORCE_MERGE_SEGMENTS if force_merge_segments is None else force_merge_segments,
    )


def _require_index_stats() -> dict:
    """How the index was written: the RAM buffer, the writer mode, the commit interval.

    Produced by IndexBuilder.writeIndexStats beside the index, because all three are
    properties of the writer rather than of the finished index and Java is the side that
    knows them. Fatal when missing for the same reason as core_lib and builder: a build
    that cannot say how it was made cannot be compared to one made differently.
    """
    stats_file = Path("/tmp/lucene-index-stats.json")
    if not stats_file.is_file():
        raise SystemExit(
            "No /tmp/lucene-index-stats.json -- the indexer did not record how it wrote "
            "this index. Expected it from IndexBuilder after the document-count check."
        )
    return json.loads(stats_file.read_text())


def _decode_vector(encoded: str) -> "np.ndarray":
    """base64 -> gzip -> .npy, the same trip Java's VectorHelper makes."""
    import base64
    import gzip
    import io

    import numpy as np

    return np.load(io.BytesIO(gzip.decompress(base64.b64decode(encoded))))


def read_designations(csv_file: "Path", **kwargs) -> "pd.DataFrame":
    """A Java-generated CSV as strings, without the rows that have no display.

    ``conceptDisplay`` is read verbatim: pandas' default NA strings are real
    designations in SNOMED CT's English edition -- "None" (260413007) and "N/A"
    (385432009) -- and ``dropna`` dropped them. Only an empty display is missing.
    Every other column keeps pandas' defaults, so what the indexer reads of
    them is unchanged; no German CSV holds a display those strings match.
    """
    import warnings

    with warnings.catch_warnings():
        # The converter replaces dtype=str for that one column, which is the point.
        warnings.filterwarnings(
            "ignore", "Both a converter and dtype", pd.errors.ParserWarning)
        frame = pd.read_csv(
            csv_file,
            sep="|",
            dtype=str,
            converters={"conceptDisplay": lambda value: value or None},
            **kwargs,
        )
    return frame.dropna(subset=["conceptDisplay"])


#: Terminologies indexed by their titles only: one document per concept and
#: language, the display (the language's preferred term), as every other
#: terminology already is. Since 2026-11-04. The snapshot keeps the synonym rows:
#: they are the SNOMED datasets' synonym queries, and an index that held them
#: let a synonym query be answered by the concept's OTHER synonyms -- the
#: benchmark measures how a retriever closes the gap to the official name.
TITLES_ONLY = frozenset({"snomed-ct-de", "snomed-ct-en"})


def write_titles_only(src: Path, dst: Path) -> tuple[int, int]:
    """Copy a snapshot CSV keeping its ``display`` rows: (kept, dropped).

    Parsed and written back with the snapshot's own dialect (``|``, every field
    quoted, CRLF), which reproduces the snapshot's bytes exactly, so the result
    is the snapshot's lines minus the synonym rows. A file whose rows are not
    all ``display``/``synonym``, or a concept left with other than one title,
    stops the build: a quietly different index is the failure this refuses.
    """
    import csv

    kept = dropped = 0
    titles: dict[str, int] = {}
    with open(src, newline="", encoding="utf-8") as fin, \
            open(dst, "w", newline="", encoding="utf-8") as fout:
        reader = csv.reader(fin, delimiter="|")
        writer = csv.writer(fout, delimiter="|", quoting=csv.QUOTE_ALL,
                            lineterminator="\r\n")
        header = next(reader)
        writer.writerow(header)
        kind, code = header.index("conceptDisplayType"), header.index("conceptCode")
        for row in reader:
            if row[kind] == "display":
                writer.writerow(row)
                titles[row[code]] = titles.get(row[code], 0) + 1
                kept += 1
            elif row[kind] == "synonym":
                dropped += 1
            else:
                raise SystemExit(
                    f"{src.name}: conceptDisplayType {row[kind]!r} for {row[code]} -- "
                    "expected display or synonym; refusing to guess which rows are titles.")
    doubled = [c for c, n in titles.items() if n != 1]
    if doubled:
        raise SystemExit(
            f"{src.name}: {len(doubled)} concepts with more than one display row "
            f"(e.g. {doubled[:3]}) -- one title per concept is the contract.")
    return kept, dropped


def _count_systems(csv_dir: "Path") -> "tuple[int, list[dict]]":
    """One row per CodeSystem in the index, counted from the CSVs that built it.

    WHY THIS IS RECORDED AT ALL. The search-service reports the same list at
    ``GET /api/v1/index`` by counting it from the open Lucene reader, and that is
    the right thing for a running service to do: a stored count can stop being
    true with nothing to catch it. But it makes the list exist ONLY in a running
    service, and the frontend's image is built on a runner with no route into the
    cluster -- so the page that describes the corpus had to fetch it at run time,
    for a fact that cannot change without a new index.

    Recording it here does not make the service's live count redundant; it makes
    the ARTIFACT self-describing, which is the property every other field in this
    file already has. The two are compared: they are the same number arrived at
    two ways, and a disagreement is worth seeing.

    Counted from the same CSVs the indexer consumed, with the same
    ``read_designations`` rule, so the total is the document count rather
    than a row count that happens to be close to it. Two columns are read, not
    the whole frame -- 300k rows of two strings costs about a second.
    """
    import pandas as pd

    counts: dict[tuple[str, str], int] = {}
    by_language: dict[tuple[str, str], dict[str, int]] = {}
    wanted = {"resourceUrl", "resourceVersion", "conceptDisplay", "conceptDisplayLanguage"}
    for csv_file in sorted(csv_dir.glob("*.csv")):
        frame = read_designations(csv_file, usecols=lambda column: column in wanted)
        frame["language"] = (
            frame["conceptDisplayLanguage"].map(_primary_language)
            if "conceptDisplayLanguage" in frame.columns else DEFAULT_LANGUAGE)
        for (url, version, language), n in (
            frame.groupby(["resourceUrl", "resourceVersion", "language"], dropna=False)
            .size()
            .items()
        ):
            key = (str(url), str(version))
            counts[key] = counts.get(key, 0) + int(n)
            per = by_language.setdefault(key, {})
            per[language] = per.get(language, 0) + int(n)

    systems = [
        {
            "system": url,
            "version": version,
            # The form the search filter takes, spelled out rather than left to
            # every consumer to join -- the service publishes it this way too.
            "canonical": f"{url}|{version}",
            "documents": n,
            # Per designation language (since 2026-10-25): SNOMED CT is one code
            # system with German and English documents, searched in separate
            # fields, so "how many documents" depends on which language asks.
            "languages": dict(sorted(by_language[(url, version)].items())),
        }
        for (url, version), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return sum(counts.values()), systems


#: The language a designation is in when its row does not say
#: (core-lib ConceptField.DEFAULT_LANGUAGE).
DEFAULT_LANGUAGE = "de"


_primary_language = templates.primary_language


def _record_dimension(field_info: dict, encoded_column, column: str) -> None:
    """Stamp the dimension and dtype this column actually produced.

    Recorded rather than assumed because the metadata used to describe a field
    only by model and variant, which is not enough to notice that the bytes are
    wrong. intfloat/multilingual-e5-large-instruct ships torch_dtype float16, so
    it emitted float16 vectors that the Java reader took as float32 -- 1024
    values became 512 of reinterpreted bit pairs, indexed as a 512-dimensional
    field of noise while the metadata still read "model: e5-large-instruct,
    variant: templated" and a matching fingerprint. Nothing in the build failed.

    With the dimension written down, search-service can compare it against the
    Lucene field it opens and refuse a retriever whose vectors are not the shape
    the build claims. The first and last rows are checked here so a column that
    changes width partway through cannot pass either.
    """
    if len(encoded_column) == 0:
        return
    first = _decode_vector(encoded_column.iloc[0])
    last = _decode_vector(encoded_column.iloc[-1])
    if first.shape != last.shape:
        raise SystemExit(
            f"column '{column}' is ragged: first vector {first.shape}, "
            f"last {last.shape} -- refusing to index a field of inconsistent width"
        )
    dimensions = int(first.shape[0])
    dtype = str(first.dtype)
    if dtype != "float32":
        raise SystemExit(
            f"column '{column}' is {dtype}, not float32. Lucene reads these as "
            f"float32, so a {dtype} vector would be silently reinterpreted into "
            f"the wrong length. Rebuild with a core-lib that pins the wire "
            f"format (>= c10a093)."
        )
    previous = field_info.get("dimensions")
    if previous is not None and previous != dimensions:
        raise SystemExit(
            f"column '{column}' produced {dimensions} dimensions here but "
            f"{previous} for an earlier CSV -- the same field cannot hold both"
        )
    field_info["dimensions"] = dimensions
    field_info["dtype"] = dtype


class WorkflowOrchestrator:
    def __init__(
        self,
        monorepo_root: Path = None,
        *,
        gpu_count: Optional[int] = None,
        cpu_count: Optional[int] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        sort_by_length: bool = False,
        precision: str = "fp32",
        embed_concurrency: int = 1,
        indexing_mode: str = "parallel",
        commit_interval: int = 1000,
        ram_buffer_mb: float = 16.0,
        max_merged_segment_mb: "float | None" = None,
        hnsw_beam_width: "int | None" = None,
        hnsw_max_conn: "int | None" = None,
        hnsw_merge_workers: "int | None" = None,
        merge_threads: "int | None" = None,
        force_merge_segments: "int | None" = None,
    ):
        """
        Initialize the orchestrator.

        Args:
            monorepo_root: Path to the monorepo root. If None, auto-detect.
            batch_size: Texts per encode call. Left at core-lib's 32, which
                measurement says is right and intuition says is not. On the CI
                hardware with real terminology input, raising it is a LOSS at
                every size, sorted or not:

                    unsorted   bs32 62 t/s   bs64 43   bs128 36   bs256 30
                    sorted     bs32 146      bs64 139  bs128 134  bs256 125

                A bigger batch is a bigger chance of catching a long outlier,
                and the whole batch is padded to it. Sorting narrows the spread
                within a batch but cannot remove it, so the ordering survives.
                The flag is here to re-measure on different hardware, not
                because a larger value is expected to help.
            precision: Arithmetic for the forward pass. fp32 is the default and
                what CI uses, because the CI GPUs have no tensor cores -- fp16
                is measurably SLOWER on a GTX 1080 Ti. On a card that has them it
                is the largest lever available: 2.34x for tf32 and 3.72x for fp16
                at batch 128, measured on an RTX 6000 Ada. Recorded in
                index-metadata.json, because it moves vectors further than
                anything else here (cosine 0.99999 against fp32).
            sort_by_length: Batch texts of similar length together. Worth 1.29x
                on the CI GPUs in combination with embed_many (1.08x without it).
                On the whole five-model build (CI job 1609069 against 1604325) the
                embedding phase went 34:02 -> 29:59, and where it came from is
                worth knowing: SapBERT 8:24 -> 7:15, e5-large-instruct 10:28 ->
                8:37, arctic 8:23 -> 7:17, while BioLORD (3:43) and e5-small
                (3:04) did not move at all. It buys back padding, so it pays only
                where the length spread is wide.
                OFF by default because it does not produce the same vectors: on
                SapBERT, 1 query in 2000 gets a different document in its exact
                top-10, at the tenth position. That is far below what any
                evaluation resolves and it is still not nothing, so it is opt-in
                and recorded in index-metadata.json.
            gpu_count: Number of GPUs to use for embedding. None = auto-detect.
            cpu_count: Number of CPUs to use for Lucene indexing. None = auto.
        """
        if monorepo_root is None:
            # Assume we're running from src/semsearch_embedding, go up to project root
            monorepo_root = Path(__file__).parent.parent.parent

        self.monorepo_root = monorepo_root
        self.java_dir = monorepo_root / "java"
        self.indexer_dir = monorepo_root / "indexer"
        self.java_generated_csv_dir = Path("/tmp/java-generated-csv")
        self.python_embedded_csv_dir = Path("/tmp/python-embedded-csv")
        self.input_dir = monorepo_root / "input"
        self.lucene_index_dir = Path("/tmp/lucene-index")
        self.output_dir = Path("/tmp/output")
        self.embedding_fingerprint: str | None = None
        # snapshot.json when the terminologies came from a published snapshot;
        # None when they were expanded from termzilla during this build.
        self.terminology_snapshot_info: dict | None = None
        # TITLES_ONLY terminologies: their snapshot row count and synonyms left out.
        self.titles_only: dict[str, dict] = {}
        self.snomed_edition: str | None = None
        self.loinc_version: str | None = None
        # The dev subset (--only-terminologies / --skip-terminologies), by
        # _terminology_key. Empty: every terminology, as every published build.
        self.only_terminologies: tuple[str, ...] = ()
        self.skip_terminologies: tuple[str, ...] = ()

        self.gpu_count = _resolve_gpu_count(gpu_count)
        self.cpu_count = _resolve_cpu_count(cpu_count)
        self.batch_size = batch_size
        self.sort_by_length = sort_by_length
        self.embed_concurrency = embed_concurrency
        self.indexing_mode = indexing_mode
        self.commit_interval = commit_interval
        self.ram_buffer_mb = ram_buffer_mb
        self.max_merged_segment_mb = max_merged_segment_mb
        self.hnsw_beam_width = hnsw_beam_width
        self.hnsw_max_conn = hnsw_max_conn
        (self.hnsw_merge_workers, self.merge_threads,
         self.force_merge_segments) = _resolve_merge_settings(
            self.cpu_count, hnsw_merge_workers, merge_threads, force_merge_segments)
        self.precision = precision
        print(
            f"Resolved parallelism: gpu_count={self.gpu_count}, "
            f"cpu_count={self.cpu_count}"
        )

    def _get_classpath(self, module_dir: Path, jar_name: str) -> str:
        """
        Production: returns the fat JAR baked into the Docker image.
        Development: installs semsearch-core into ~/.m2, then resolves the full
        dependency classpath from the module's pom.xml. Maven's incremental
        behaviour makes both steps fast no-ops when nothing changed.
        """
        fat_jar = self.monorepo_root / jar_name
        if fat_jar.exists():
            return str(fat_jar)

        if not (module_dir / "target" / "classes").exists():
            raise RuntimeError(
                f"Neither {jar_name} nor compiled classes found.\n"
                f"Run: mvn -f {module_dir.name}/pom.xml compile"
            )

        import subprocess
        core_lib_pom = self.monorepo_root.parent / "core-lib" / "java-module" / "pom.xml"
        if core_lib_pom.exists():
            subprocess.run(
                ["mvn", "-f", str(core_lib_pom), "install", "-DskipTests", "-q"],
                check=True
            )
        # shared-model (builder-internal CSV interchange classes) must be in ~/.m2
        # before the java/indexer classpaths can resolve it -- same dance as core-lib.
        shared_model_pom = self.monorepo_root / "shared-model" / "pom.xml"
        if shared_model_pom.exists():
            subprocess.run(
                ["mvn", "-f", str(shared_model_pom), "install", "-DskipTests", "-q"],
                check=True
            )
        classpath_file = module_dir / "target" / "dev-classpath.txt"
        # compile too: target/classes is what runs, and a checkout whose classes predate its
        # sources built an index from the old code without a word (2026-11-04: the vector
        # fields kept their @de/@en names after DocumentFieldMapper had dropped them).
        subprocess.run(
            ["mvn", "-f", str(module_dir / "pom.xml"),
             "compile", "dependency:build-classpath",
             f"-Dmdep.outputFile={classpath_file}", "-q"],
            check=True
        )
        return str(module_dir / "target" / "classes") + ":" + classpath_file.read_text().strip()

    def run_java_processor(self) -> int:
        """Run the Java AnyFromPackage processor using JPype."""
        print("Starting Java AnyFromPackage processor via JPype...")
        original_cwd = os.getcwd()
        os.chdir(self.monorepo_root)
        try:
            if not jpype.isJVMStarted():
                jpype.startJVM(
                    f"-Djava.class.path={self._get_classpath(self.java_dir, 'java.jar')}",
                    f"-Dssb.indexing-parallelism={self.cpu_count}",
                    # The indexer's own knobs, forwarded from the environment.
                    #
                    # LuceneIndexer and LuceneConfig document all three as decisions that
                    # need a measurement rather than an opinion -- they move segment layout,
                    # and segment layout moves approximate recall. They were reachable only
                    # by editing Java and rebuilding the image, which is the same as saying
                    # they were not reachable: the measurement costs an hour of eight GPUs
                    # per data point, so nobody was going to take it one image at a time.
                    #
                    # Defaults here are exactly the defaults over there, so an unset
                    # environment builds the index it has always built.
                    f"-Dssb.indexing-mode={self.indexing_mode}",
                    f"-Dssb.commit-interval={self.commit_interval}",
                    f"-Dssb.ram-buffer-mb={self.ram_buffer_mb}",
                    *([f"-Dssb.max-merged-segment-mb={self.max_merged_segment_mb}"]
                      if self.max_merged_segment_mb else []),
                    *([f"-Dssb.hnsw-beam-width={self.hnsw_beam_width}"]
                      if self.hnsw_beam_width else []),
                    *([f"-Dssb.hnsw-max-conn={self.hnsw_max_conn}"]
                      if self.hnsw_max_conn else []),
                    # The merge side (FORCE_MERGE_SEGMENTS); 0 leaves Lucene's behaviour.
                    *([f"-Dssb.hnsw-merge-workers={self.hnsw_merge_workers}"]
                      if self.hnsw_merge_workers > 1 else []),
                    *([f"-Dssb.merge-threads={self.merge_threads}"]
                      if self.merge_threads > 0 else []),
                    *([f"-Dssb.force-merge-segments={self.force_merge_segments}"]
                      if self.force_merge_segments > 0 else []),
                    # Lucene's SIMD path. This JVM builds the HNSW graphs, which is
                    # almost entirely vector distance computation, so the scalar
                    # fallback is paid on every comparison of every insertion.
                    # Without the flag Lucene logs "Java vector incubator module is
                    # not readable" and quietly uses it.
                    "--add-modules=jdk.incubator.vector",
                    "--enable-native-access=ALL-UNNAMED",
                    convertStrings=False
                )
            AnyFromPackage = jpype.JClass(
                "de.conradklaus.semanticsearch.converter.packages.common.AnyFromPackage"
            )
            AnyFromPackage.main(jpype.JArray(jpype.JString)([]))
            print("Java processor completed successfully!")
            return 0
        except Exception as e:
            print(f"Java processor failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
        finally:
            os.chdir(original_cwd)

    def find_all_java_generated_csvs(self) -> list[Path]:
        """
        Find every CSV generated by the Java processor (one per FHIR package)
        in the java-generated-csv directory.

        Returns:
            Sorted list of CSV paths (deterministic order).
        """
        csv_files = sorted(self.java_generated_csv_dir.glob("*.csv"))

        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.java_generated_csv_dir}")

        if self.only_terminologies or self.skip_terminologies:
            known = {_terminology_key(f): f for f in csv_files}
            asked = set(self.only_terminologies) | set(self.skip_terminologies)
            if asked - known.keys():
                raise SystemExit(
                    f"No terminology {sorted(asked - known.keys())} in this build; "
                    f"there are {sorted(known)}.")
            keep = set(self.only_terminologies or known) - set(self.skip_terminologies)
            csv_files = [f for key, f in known.items() if key in keep]
            print(f"DEV SUBSET: indexing {sorted(keep)} only, "
                  f"leaving out {sorted(known.keys() - keep)}")
            # One edition behind both languages' CSVs: it goes only with both.
            if not keep & {"snomed-ct", "snomed-ct-en"}:
                self.snomed_edition = None
            if not keep & {"loinc", "loinc-en"}:
                self.loinc_version = None

        print(f"Found {len(csv_files)} Java-generated CSV(s): {[f.name for f in csv_files]}")
        return csv_files

    def process_all_embeddings(
        self,
        csv_files: list[Path],
        models: list[dict],
        variants: tuple[str, ...] = ("templated",),
    ) -> list[Path]:
        """
        Embed every generated CSV for every (model x variant) combination and write
        one embedded CSV per input into python_embedded_csv_dir. The Lucene indexer
        then builds one combined index over the directory.

        Args:
            csv_files: CSVs produced by the Java processor, one per FHIR package.
            models: ``[{"name", "path", "fingerprint"}, ...]`` — resolved registry
                models. Order is the embedding order and nothing else; no entry
                is privileged.
            variants: which input variants to embed, subset of
                ``templates.LEGACY_VARIANTS`` and ``templates.DOC_TEMPLATES``.
                Must include "templated".

        EVERY combination lands in a column ``embedding.<model>.<variant>``, which
        the indexer turns into an equally named KnnFloatVectorField — several
        models and both text variants in ONE index, selected per query by field
        name, instead of one full index rebuild per model.

        There is no plain ``embedding`` column and no default model. There was:
        the first model's templated column carried that name, which made one
        model the index's own and everything downstream treat it as a default.
        Two docstrings here still described that arrangement long after the code
        stopped producing it, and on 2026-09-23 they were believed.

        Returns:
            Paths of the written embedded CSVs.
        """
        unknown = {v for v in variants if not templates.is_variant(v)}
        if unknown:
            raise SystemExit(f"unknown embedding-input variants: {sorted(unknown)}")
        # A dev build may leave it out: a template experiment indexes the new
        # variants beside an index that already has the templated ones.
        if "templated" not in variants and not _DEV_METADATA:
            raise SystemExit(
                "the 'templated' variant is required: every published index has a "
                "templated field per model, and a search-service reading one "
                "without them offers no templated retriever at all"
            )

        # Ensure output directory exists
        self.python_embedded_csv_dir.mkdir(parents=True, exist_ok=True)

        # Read every CSV once; all combinations write into the same frames.
        frames: dict[Path, pd.DataFrame] = {}
        with mark("read java CSVs"):
            for csv_file in csv_files:
                # Pipe-delimited; drop rows with no conceptDisplay (the notebook's
                # rule, minus pandas reading "None" and "N/A" as missing).
                frames[csv_file] = read_designations(csv_file)

        # Embedding cost, and what is left of it.
        #
        # This loop used to call embedder.embed() once per (model, variant, CSV)
        # -- 8 CSVs x 2 variants x 5 models = 80 calls -- and each call was a
        # complete dispatch-and-drain: every GPU finished, then this process
        # encoded the result single-threaded while all of them waited. Profiled
        # on CI job 1595220 (8 GPUs), 31% of the embedding phase had every GPU at
        # 0%, in stretches of 20-48 s that line up one-for-one with those gaps.
        #
        # Two changes, neither of which touches a vector:
        #   1. core-lib keeps its workers alive across calls (e9afe8b), so a
        #      model is loaded once per model rather than once per call.
        #   2. embed_many() below queues every CSV's batches at once and encodes
        #      each CSV's vectors on a worker thread as soon as that CSV's last
        #      batch lands -- so the encoding overlaps the GPU work instead of
        #      interleaving with it.
        #
        # What is NOT done, deliberately: concatenating the CSVs into one text
        # list. That would re-batch across CSV boundaries, and re-batching is the
        # one thing that can change the vectors, so it would break byte
        # compatibility with published indexes for a scheduling gain embed_many
        # already delivers.
        self.terminologies = self._describe_terminologies(frames)
        print("Terminologies in this build: "
              + json.dumps(self.terminologies, indent=2))

        # The rendered variants' texts, once per (variant, CSV), here on the main
        # thread: every model embeds the same strings, and rendering inside
        # embed_one would redo it per model on the worker threads.
        rendered: "dict[str, dict[str, list[str]]]" = {}
        doc_tags = None
        for variant in variants:
            if templates.variant_input_column(variant) is not None:
                continue
            if doc_tags is None:
                doc_tags = templates.load_tags()
                print(f"Document tags: {len(doc_tags)} "
                      f"({os.environ.get('SSB_DOC_TAGS') or 'none'})")
            with mark(f"render {variant}"):
                rendered[variant] = {
                    csv_file.name: templates.render_rows(
                        df.to_dict("records"), variant, doc_tags)
                    for csv_file, df in frames.items()
                }
            for name, texts in rendered[variant].items():
                if texts:
                    print(f"  {variant}: e.g. {texts[0][:160]!r} ({name})")
                    break

        self.vector_field_info = {}

        def embed_one(model: dict) -> "dict[str, dict[str, list]]":
            """Every (variant) column of ONE model, as {column: {csv name: vectors}}.

            Returns rather than assigns, because with --embed-concurrency this runs on a
            worker thread: two threads writing columns into the same DataFrames is a
            race that pandas will not report, and the vectors would come out attached to
            the wrong rows if it ever lost. The caller assigns, one thread, after.
            """
            print(f"Initializing embedding model {model['name']} on {self.gpu_count} GPU(s)...")
            # EmbedderWrapper still wants a model_id string for its own bookkeeping;
            # the registry identity recorded in the metadata is the structured one.
            model_id = (
                f"{model['identity']['name']}@v{model['identity']['version']}"
                f"|{model['identity']['project']}/-/packages/{model['identity']['package_id']}"
            )
            produced: "dict[str, dict[str, list]]" = {}
            # A template that raises the token limit is embedded by a second
            # embedder with that limit, and only for a model whose own is lower:
            # at or above it, the vectors would be the plain template's again.
            own_limit = _model_max_seq_length(model["path"])
            by_limit: "dict[int | None, list[str]]" = {}
            for variant in variants:
                limit = templates.variant_max_seq_length(variant)
                if limit is not None and own_limit is not None and own_limit >= limit:
                    print(f"  {model['name']}: {variant} skipped, its own token "
                          f"limit {own_limit} is not below {limit}")
                    continue
                by_limit.setdefault(limit, []).append(variant)
            for limit, limit_variants in by_limit.items():
                extra = {} if limit is None else {"max_seq_length": limit}
                label = f"embed: {model['name']}" + (
                    "" if limit is None else f" (max_seq_length {limit})")
                with mark(label), EmbedderWrapper(
                    model["path"], model_id, gpu_count=self.gpu_count,
                    batch_size=self.batch_size, sort_by_length=self.sort_by_length,
                    precision=self.precision, **extra,
                ) as embedder:
                    for variant in limit_variants:
                        # Every vector column is named for what it holds. The first
                        # model's templated column used to be called plain "embedding",
                        # which made one model the index's own: nine fields said which
                        # model produced them and one did not, and the odd one out was
                        # then treated as a default by everything downstream. An index
                        # states what is possible; which model a deployment leads with
                        # is the deployment's business.
                        column = f"embedding.{model['name']}.{variant}"
                        input_column = templates.variant_input_column(variant)
                        # The model that produced this field, as the registry identifies
                        # it. This replaced a single embedding_fingerprint string that
                        # packed four things together -- core-lib version, model name,
                        # model version, package -- and had to be split to read any of
                        # them. The core-lib half moved to the top level, where it is one
                        # fact about the whole build rather than repeated ten times; what
                        # is left is model identity, which is per field and belongs here.
                        self.vector_field_info[column] = {
                            "model": dict(model["identity"]),
                            "variant": variant,
                            "input_column": input_column,
                            # Which named template produced the text in this field --
                            # "bare" when the designation was embedded unmodified, the
                            # template's name when one was applied. Recorded, never
                            # checked: with builder.commit already in this metadata, the
                            # name is what makes an old benchmark number traceable back
                            # to the exact code that wrote the strings. No version field
                            # by design -- a template that changes meaningfully gets a
                            # new name.
                            "template": templates.variant_template(variant, DEFAULT_LANGUAGE),
                        }
                        if input_column is None:
                            # Rendered at this step rather than read from a column.
                            info = self.vector_field_info[column]
                            info["input_column"] = f"rendered:{variant}"
                            info["template_text"] = templates.variant_template_text(variant)
                            if os.environ.get("SSB_DOC_TAGS"):
                                info["tags_sha256"] = _sha256_file(os.environ["SSB_DOC_TAGS"])
                        if limit is not None:
                            self.vector_field_info[column]["max_seq_length"] = limit
                        # One dispatch for every CSV, not one per CSV. The batches are
                        # cut per CSV exactly as before, so each text keeps its
                        # batchmates and the vectors are byte-identical (core-lib's
                        # test_embed_many_matches_embed_per_group); what changes is
                        # that the GPUs are not left idle between CSVs while this
                        # process encodes the previous result. That gap was 20-48 s
                        # at a time and 31% of the embedding phase.
                        groups = rendered[variant] if input_column is None else {
                            csv_file.name: df[input_column].tolist()
                            for csv_file, df in frames.items()
                        }
                        for name, texts in groups.items():
                            print(f"  {name}: {len(texts)} texts "
                                  f"from '{input_column}' -> column '{column}'")
                        with mark(f"embed {model['name']}/{variant}"):
                            produced[column] = embedder.embed_many(groups)
            return produced

        # Models one at a time, or several at once.
        #
        # Sequential is what this has always done and it leaves the cards half idle.
        # The build's profile, per model: SapBERT 8:24 at 77% GPU, BioLORD 3:43 at 44%,
        # e5-small 3:04 at 21%, e5-large-instruct 10:28 at 81%, arctic 8:23 at 77%. The
        # small models do not fill eight cards -- their batches finish faster than this
        # process can prepare the next ones -- so 6:47 of the 34:02 embedding phase is
        # spent underusing the hardware, and no amount of tuning a single model recovers
        # it. Another model running beside them does.
        #
        # It changes no vector, which is the reason to prefer it to length-sorted
        # batching: each EmbedderWrapper keeps its own workers, its own batches and its
        # own device list, so every text has exactly the batchmates it had before. Two
        # models merely share the cards.
        #
        # Off by default because the sharing is of VRAM as well as of time, and the
        # ceiling on these 11 GB cards is TWO. Measured:
        #
        #   1 (sequential)   embed 34:02, GPU 21-81% per model, peak RSS 24.5 G
        #   2                embed 30:11, GPU 84% for the phase, peak RSS 35.2 G
        #   3                CUDA out of memory on cuda:6, 17 minutes in
        #
        # The third one fails loudly and takes the build with it rather than leaving a
        # column of Nones for the indexer to drop, which is what future.result() on the
        # main thread is for. Raise it above 2 only on cards with more memory, and
        # measure there first.
        def absorb(produced: "dict[str, dict[str, list]]") -> None:
            """Move one model's columns into the frames and let go of the copy.

            Held rather than absorbed, five models of two variants each are about
            15 GB of base64 that the frames are also holding -- on top of a phase
            that already peaked at 26.4 GB. Absorbing as each model finishes keeps
            the second copy down to one model's worth.
            """
            while produced:
                column, by_csv = produced.popitem()
                for csv_file, df in frames.items():
                    df[column] = by_csv[csv_file.name]
                _record_dimension(
                    self.vector_field_info[column],
                    next(iter(frames.values()))[column],
                    column,
                )

        concurrency = max(1, min(self.embed_concurrency, len(models)))
        languages = sorted({
            _primary_language(tag)
            for df in frames.values()
            for tag in (df["conceptDisplayLanguage"].unique()
                        if "conceptDisplayLanguage" in df.columns else [None])
        })
        if concurrency == 1:
            for model in models:
                absorb(embed_one(model))
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            print(f"Embedding {concurrency} models at a time on {self.gpu_count} GPU(s)")
            with mark(f"embed: {len(models)} models, {concurrency} at a time"), \
                    ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(embed_one, model) for model in models]
                # result() re-raises on the main thread, so a model that OOMs stops
                # the build rather than leaving a column of Nones for the indexer's
                # row filter to drop silently.
                for future in as_completed(futures):
                    absorb(future.result())

        # One CSV column, one Lucene field for every language (core-lib, since 2026-11-04): German and
        # English vectors share embedding.<model>.<variant>, one HNSW graph, and a search in
        # one language filters on lang. The top level describes the field as German (the
        # template the retriever ids are named by); "languages" says which languages'
        # documents it holds and the template each was embedded with.
        for info in self.vector_field_info.values():
            info.pop("language", None)
            info["languages"] = {}
            for language in languages:
                entry = {"template": templates.variant_template(info["variant"], language)}
                if "template_text" in info:
                    entry["template_text"] = templates.variant_template_text(
                        info["variant"], language)
                info["languages"][language] = entry

        output_files: list[Path] = []
        with mark("write embedded CSVs"):
            # Arrow writes these, not pandas.to_csv.
            #
            # This phase was 3:38 at 1.2 of 32 cores -- twelve gigabytes of base64
            # through a formatter that spends its time in Python. Arrow's writer is the
            # same job in C: measured on eight frames of this shape, 42.8 s against
            # 7.0 s, and threading pandas made it WORSE (49.2 s) because the GIL is the
            # thing in the way. In CI on the real build (job 1609069 against 1604325)
            # the phase went 3:38 -> 0:39, and peak RSS went 26.4 G -> 32.2 G, which is
            # Table.from_pandas holding a second copy of one frame while it writes.
            #
            # The bytes are not identical -- quoting_style="needed" quotes every string
            # field where pandas quoted only the ones that had to be -- and that is
            # allowed to be true here, because this file is an interchange format between
            # two stages of one build and never leaves it. What must be identical is what
            # the indexer reads back, and it is: opencsv parses both spellings to the same
            # rows, and re-indexing 2,000 real documents from each produced the same
            # document count, the same segment count and a byte-identical index directory.
            #
            # popitem, not iteration: each frame holds ten columns of ~5 KB base64
            # strings, and holding all eight while writing them peaked at 59 GB of RSS in
            # CI. Dropping each one after it is on disk keeps the peak at roughly what the
            # largest frame costs, which is what stops this scaling into the node's memory
            # as models are added. That is also why these are not written concurrently.
            import pyarrow as pa
            import pyarrow.csv as pacsv

            write_options = pacsv.WriteOptions(delimiter="|", quoting_style="needed")
            while frames:
                csv_file, df = next(iter(frames.items()))
                output_file = self.python_embedded_csv_dir / csv_file.name
                pacsv.write_csv(
                    pa.Table.from_pandas(df, preserve_index=False),
                    output_file,
                    write_options,
                )
                output_files.append(output_file)
                print(f"  -> {output_file}")
                del frames[csv_file], df

        return output_files


    def _describe_terminologies(self, frames: dict) -> dict:
        """Every terminology in the index, keyed by package name.

        Each CSV row carries the package it came from, so the distinct
        (packageName, packageVersion) pairs across all frames ARE the contents
        of the index. Recorded in index-metadata.json so the artifact answers
        "what is in here?" by itself, instead of forcing a cross-reference
        against the CI config of the commit that built it.

        Every terminology is pinned by ``csv_sha256`` — the digest of the CSV it
        contributed, i.e. of the exact text that got embedded and indexed. That
        is the one guarantee available for all of them: termzilla exposes no
        content digest and no release date for SNOMED/LOINC (its
        ``expansion.identifier`` is a fresh UUID per call), so hashing what we
        materialised is what makes a server-sourced terminology reproducible at
        all.

        A terminology that came from a FHIR package additionally names the
        upstream tarball and its digest. The package version alone is a label
        the publisher controls and can re-cut under the same name; the digest
        pins the bytes. The absence of ``input_file`` is what says a
        terminology was pulled from the terminology server rather than a file.

        A frame missing the columns is simply not described: metadata
        enrichment must never be the reason an otherwise good build fails.
        """
        described: dict[str, dict] = {}
        for csv_file, df in frames.items():
            if not {"packageName", "packageVersion"}.issubset(df.columns):
                continue
            csv_digest = _sha256(csv_file) if csv_file.is_file() else None
            pairs = df[["packageName", "packageVersion"]].drop_duplicates()
            for name, version in pairs.itertuples(index=False, name=None):
                name, version = str(name), str(version)
                entry: dict = {"version": version, "rows": int(len(df))}
                if csv_digest:
                    entry["csv_sha256"] = csv_digest
                tgz = self.input_dir / f"{name}-{version}.tgz"
                if tgz.is_file():
                    entry["input_file"] = tgz.name
                    entry["input_sha256"] = _sha256(tgz)
                    entry["input_bytes"] = tgz.stat().st_size
                # SNOMED and LOINC have no .tgz -- their input is the published
                # snapshot. Recording it here is the point of the snapshot: it
                # gives them the same "these exact bytes went in" statement the
                # packaged terminologies have always had.
                # getattr, not attribute access: this method's contract is that
                # metadata enrichment never fails an otherwise good build.
                snapshot = getattr(self, "terminology_snapshot_info", None) or {}
                snap = snapshot.get("terminologies", {})
                if name in snap:
                    entry["input_file"] = snap[name]["file"]
                    entry["input_sha256"] = snap[name]["sha256"]
                    entry["input_bytes"] = snap[name]["bytes"]
                    entry["input_snapshot"] = snapshot.get("version")
                # Titles only (TITLES_ONLY): rows is what was indexed, and the
                # snapshot's count and the synonyms left out say why it is less.
                titles = (getattr(self, "titles_only", None) or {}).get(name)
                if titles:
                    entry["designations"] = "titles"
                    entry.update(titles)
                described[name] = entry
        return described

    def _install_terminology_snapshot(self, snapshot_dir: Path) -> dict:
        """Copy a published snapshot's CSVs into the interchange directory.

        The snapshot holds exactly the files generate_snomed_csv and
        generate_loinc_csv would have written, so this replaces the fetch and
        nothing downstream changes. Returns snapshot.json, which carries the
        editions and per-file hashes that then reach index-metadata.json.

        Every failure here is fatal. A snapshot that is missing, truncated or
        does not match its own hashes must stop the build: continuing would
        produce a quietly smaller index, which is the failure mode the SNOMED
        fetch was already written to refuse.
        """
        snapshot_dir = Path(snapshot_dir)
        manifest_path = snapshot_dir / "snapshot.json"
        if not manifest_path.is_file():
            raise SystemExit(
                f"--terminology-snapshot {snapshot_dir} has no snapshot.json. "
                "Point it at an extracted terminology-snapshot archive.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.java_generated_csv_dir.mkdir(parents=True, exist_ok=True)
        for name, info in manifest.get("terminologies", {}).items():
            src = snapshot_dir / info["file"]
            if not src.is_file():
                raise SystemExit(
                    f"snapshot.json names {info['file']} for {name}, "
                    f"but it is not in {snapshot_dir}")
            digest = _sha256(src)
            if digest != info["sha256"]:
                raise SystemExit(
                    f"{info['file']} in the snapshot hashes {digest}, "
                    f"but snapshot.json says {info['sha256']} -- refusing to build "
                    "an index from terminology data that does not match its manifest.")
            if name in TITLES_ONLY:
                kept, dropped = write_titles_only(
                    src, self.java_generated_csv_dir / src.name)
                if kept + dropped != info["rows"]:
                    raise SystemExit(
                        f"{src.name}: read {kept + dropped} rows, "
                        f"snapshot.json says {info['rows']}")
                self.titles_only[name] = {"snapshot_rows": info["rows"],
                                          "synonyms_dropped": dropped}
                print(f"[snapshot] {name}: {kept} titles of {info['rows']} rows "
                      f"({dropped} synonyms left out), "
                      f"version {info['version']} <- {src.name}")
                continue
            shutil.copy2(src, self.java_generated_csv_dir / src.name)
            print(f"[snapshot] {name}: {info['rows']} rows, "
                  f"version {info['version']} <- {src.name}")

        snomed = manifest.get("terminologies", {}).get("snomed-ct-de", {})
        loinc = manifest.get("terminologies", {}).get("loinc-de", {})
        self.snomed_edition = snomed.get("edition") or snomed.get("version")
        self.loinc_version = loinc.get("version")
        notice = snapshot_dir / manifest.get("notice", "NOTICE.txt")
        print(f"[snapshot] {manifest.get('version')} from {manifest.get('source')} "
              f"created {manifest.get('created_utc')}"
              + (f"; licence notices in {notice.name}" if notice.is_file() else ""))
        return manifest

    def build_lucene_index(self) -> int:
        """
        Build the Lucene index from CSV files with embeddings using JPype.
        Assumes JVM is already running from previous Java call.

        Returns:
            Exit code (0 for success, 1 for failure)
        """
        print("=" * 80)
        print("Building Lucene index from CSV files with embeddings...")
        print("=" * 80)

        # Change to monorepo root so relative paths work
        original_cwd = os.getcwd()
        os.chdir(self.monorepo_root)

        try:
            # Check if JVM is running
            if not jpype.isJVMStarted():
                print("ERROR: JVM is not running. IndexBuilder requires the JVM to be started.")
                return 1

            indexer_classpath = self._get_classpath(self.indexer_dir, "indexer.jar")

            # Add the indexer classes to the JVM classpath
            # We need to use URLClassLoader to load classes from the indexer module
            print("Adding indexer classes to JVM classpath...")

            # Split classpath into individual paths
            classpath_entries = indexer_classpath.split(':')

            # Create URL array for URLClassLoader
            # Import Java classes needed for dynamic class loading
            File = jpype.JClass("java.io.File")
            URL = jpype.JClass("java.net.URL")
            URLClassLoader = jpype.JClass("java.net.URLClassLoader")

            # Convert classpath entries to URLs
            urls = []
            for entry in classpath_entries:
                file = File(entry)
                urls.append(file.toURI().toURL())

            # Create URL array
            url_array = jpype.JArray(URL)(urls)

            # Get the current context class loader
            current_thread = jpype.JClass("java.lang.Thread").currentThread()
            parent_loader = current_thread.getContextClassLoader()

            # Create a new URLClassLoader with the indexer classpath
            indexer_loader = URLClassLoader(url_array, parent_loader)

            # Set it as the context class loader
            current_thread.setContextClassLoader(indexer_loader)

            # Import the Java class using the new class loader
            print("Loading IndexBuilder class...")
            IndexBuilder = indexer_loader.loadClass(
                "de.conradklaus.semanticsearch.IndexBuilder"
            )

            # Get the static method
            build_method = IndexBuilder.getMethod(
                "buildLuceneIndexIfNeeded",
                jpype.JClass("java.lang.String"),
                jpype.JClass("java.lang.String")
            )

            # Call the buildLuceneIndexIfNeeded method with our directories
            print("Executing IndexBuilder.buildLuceneIndexIfNeeded()...")
            build_method.invoke(
                None,  # null for static method
                str(self.lucene_index_dir),
                str(self.python_embedded_csv_dir)
            )

            print("Lucene index built successfully!")

            # Restore the original class loader
            current_thread.setContextClassLoader(parent_loader)

            return 0

        except Exception as e:
            print(f"IndexBuilder failed with error: {e}")
            import traceback
            traceback.print_exc()
            return 1
        finally:
            # Restore original working directory
            os.chdir(original_cwd)

    def tar_lucene_index(self) -> Path:
        """
        Create a tar.gz archive of the Lucene index directory and save it to the output directory.

        Returns:
            Path to the created tar file
        """
        print("\n")
        print("=" * 80)
        print("Creating tar archive of Lucene index...")
        print("=" * 80)

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        metadata, metadata_path = self.write_index_metadata()

        # Canonical filename — no timestamp. The package version already
        # identifies the build, and a fixed filename is what lets downstream
        # consumers construct the URL without listing the package.
        #
        # Note it does NOT make re-uploads idempotent, as this comment used to
        # claim: GitLab keeps every upload as a separate package_file under the
        # same name and serves the newest on download. Ten versions in the
        # registry carry 2-3 files each because of that (a953d11a holds two
        # lucene-index.tar.gz two seconds apart, different sha256). Harmless
        # for consumers, pure waste in storage — the project's package cleanup
        # policy is what bounds it, not this filename.
        tar_filename = "lucene-index.tar.gz"
        tar_path = self.output_dir / tar_filename

        print(f"Source directory: {self.lucene_index_dir}")
        print(f"Target archive: {tar_path}")

        # Compression is the whole cost of this step, and it is single-threaded in
        # Python: measured 31 MB/s on data as compressible as this index's vectors
        # (0.93), which at 8.3 GB is about four and a half minutes with 31 other
        # cores idle. The level is not the problem -- level 1 is 37 MB/s for
        # ratio 0.930 against 0.928 -- the single thread is.
        #
        # pigz splits the input across cores and emits an ordinary gzip stream, so
        # the artifact is byte-for-byte the same KIND of file and every consumer
        # (tar, tarfile, the Helm init container) reads it unchanged. It is in the
        # image for this; when it is missing -- someone running the builder
        # outside the container -- Python's gzip still does the job, slower.
        def _write_tar(fileobj=None, mode="w:gz"):
            with tarfile.open(tar_path if fileobj is None else None, mode,
                              fileobj=fileobj) as tar:
                tar.add(self.lucene_index_dir / "index", arcname="lucene-index/index")
                tar.add(metadata_path, arcname="lucene-index/index-metadata.json")
                print(f"Added index-metadata.json: {json.dumps(metadata)}")

        pigz = shutil.which("pigz")
        if pigz:
            import subprocess
            with open(tar_path, "wb") as out:
                proc = subprocess.Popen([pigz, "-p", str(self.cpu_count)],
                                        stdin=subprocess.PIPE, stdout=out)
                try:
                    _write_tar(fileobj=proc.stdin, mode="w|")
                finally:
                    proc.stdin.close()
                rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"pigz failed with exit code {rc}")
        else:
            print("pigz not found; compressing with Python's gzip (single-threaded)")
            _write_tar()

        # Get file size
        file_size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"Archive created successfully! Size: {file_size_mb:.2f} MB")
        print("=" * 80)

        return tar_path

    def write_index_metadata(self) -> tuple[dict, Path]:
        """index-metadata.json, written into the index directory beside index/.

        The tarball carries the two of them as they are; --no-archive (a local
        index, served from its directory) stops here.
        """
        if not self.lucene_index_dir.exists():
            raise FileNotFoundError(f"Lucene index directory not found: {self.lucene_index_dir}")

        # Counted before the metadata is assembled, from the CSVs the indexer
        # read. A failure here must not cost a built index: the fields are
        # omitted and every consumer already handles their absence, because
        # every index published before this change has no such fields.
        try:
            documents, systems = _count_systems(self.python_embedded_csv_dir)
            print(f"Corpus: {documents} documents across {len(systems)} code systems")
        except Exception as exc:  # noqa: BLE001 - see above
            print(f"WARNING: could not count the corpus ({exc}); publishing without it")
            documents, systems = None, []

        # Create tar.gz archive
        # Structure: lucene-index/index-metadata.json + lucene-index/index/<lucene files>
        metadata = {
            # No top-level embedding_fingerprint. It named one model as the index's
            # own, which is the same privileged default the field naming used to
            # imply; vector_fields below carries a fingerprint per field, which is
            # the whole truth and does not single one out.
            "build_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            # Which core-lib produced these vectors: {"version", "commit"}.
            #
            # commit is what actually distinguishes two builds. The per-field
            # fingerprints cannot: they carry core-lib@<version>, and that version
            # has read 0.1.0 across every change the library has had -- including
            # the float16 wire-format fix, so a broken index and a fixed one are
            # indistinguishable by fingerprint. search-service compares the commit
            # against what the embed service reports and refuses to start on a
            # mismatch, because query vectors and document vectors have to come out
            # of the same code.
            #
            # version rides along because it is the number that SHOULD carry that
            # meaning, and recording it means the history already says which builds
            # had which version.
            "core_lib": _require_core_lib_info(),
            # Which code assembled this index, as opposed to which code embedded it.
            # Never compared against anything -- core_lib is the contract with the
            # embed service, this is provenance -- but worth stating outright rather
            # than leaving it to be parsed out of the published version string.
            "builder": _require_builder_info(),
            # How the index was WRITTEN, which the finished index cannot tell you:
            # ram_buffer_mb decides how many HNSW graphs get built and how large
            # each is, worth ~3.3 points of ANN recall@10 between the 16 MB default
            # and 1024 MB, and it exists only in the code that wrote it. Without it,
            # raising the buffer and rebuilding moves every ANN number in the
            # benchmark by far more than rebuild noise, with neither index saying
            # why. indexing_mode and commit_interval are here for the same reason:
            # both move segment layout, and layout is what approximate recall is a
            # property of.
            #
            # Deliberately NOT the segment count it produced. That is derived data:
            # recomputable from the index at any time, so a stored copy is a claim
            # that can stop being true with nothing to catch it. search-service
            # counts it live on /api/v1/index.
            "lucene": _require_index_stats(),
            # How the vectors were BATCHED. Same reason as the RAM buffer above:
            # it is a property of the run that the finished index cannot tell you,
            # and it moves the numbers. Length-sorted batching groups similar
            # lengths so one long outlier stops setting the padding for its whole
            # batch -- 1.7x on the CI hardware -- at the cost of vectors that
            # differ from input-order batching in the last bits (<= 8e-6
            # absolute, cosine 1.0 to six decimals). Small enough to be invisible
            # to retrieval, large enough that two indexes built either way are
            # not byte-identical, so the index says which it was.
            "embedding_batching": {
                "batch_size": self.batch_size,
                "sort_by_length": self.sort_by_length,
                "precision": self.precision,
            },
            # The corpus, as the artifact's own account of it: how many
            # documents and which CodeSystems they belong to. See
            # _count_systems for why an artifact states this rather than
            # leaving it to whoever opens it.
            "documents": documents,
            "systems": systems,
            # One entry per vector field in the index: which model, which
            # fingerprint, which input variant/column. This is what lets a
            # benchmark record say exactly what a number was measured against.
            "vector_fields": getattr(self, "vector_field_info", {}),
            # core-lib's render profiles this index can serve, per model: a
            # profile's document template is a field, so only an index built
            # with it offers it (templates.profiles).
            "profiles": templates.profiles(getattr(self, "vector_field_info", {})),
            # Every terminology in the index: its release, plus the exact
            # file and sha256 for the ones built from a FHIR package. Drop a
            # terminology or bump one and this says so directly.
            "terminologies": getattr(self, "terminologies", {}),
            # exact SNOMED release the index was built from (None = SNOMED skipped)
            "snomed_edition": self.snomed_edition,
            # exact LOINC release the index was built from (None = LOINC skipped)
            "loinc_version": self.loinc_version,
        }
        if self.only_terminologies or self.skip_terminologies:
            # A dev build of part of the corpus (--dev-metadata only). BM25
            # scores depend on the whole index's term statistics, so its
            # lexical numbers are not the full index's even on the
            # terminologies it has.
            metadata["dev_subset"] = {
                "only_terminologies": list(self.only_terminologies),
                "skip_terminologies": list(self.skip_terminologies),
            }

        # Write index-metadata.json to disk so the index directory is self-contained
        metadata_path = self.lucene_index_dir / "index-metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))
        print(f"Written index-metadata.json to disk: {metadata_path}")

        return metadata, metadata_path

    def run(
        self,
        models: list[dict],
        variants: tuple[str, ...] = ("templated",),
        terminology_snapshot: Path | None = None,
        archive: bool = True,
    ):
        """
        Run the complete workflow.

        Args:
            models: resolved registry models ``[{"name", "path", "fingerprint"}, ...]``.
                No entry is privileged -- see ``process_all_embeddings``. Paths are
                local (already resolved by ``main()``); fingerprints are ModelRef
                fingerprints, NOT cache paths (those differ across hosts).
            variants: embedding-input variants to index, see
                ``templates.LEGACY_VARIANTS`` and ``templates.DOC_TEMPLATES``.
                Default keeps the historical single-variant
                behaviour.
        """
        print("=" * 80)
        print("Starting Semantic Search Embedding Workflow")
        print("=" * 80)

        # Checked before any work, not where the CSVs get used: the Java stage
        # ahead of it takes minutes, and a build that is going to fail on its
        # inputs should say so while the operator is still watching.
        if terminology_snapshot is None:
            raise SystemExit(
                "No terminology snapshot. SNOMED and LOINC come from a published "
                "snapshot, not from a terminology server: pass --terminology-snapshot "
                "<dir> or set SSB_TERMINOLOGY_SNAPSHOT. Mint one with "
                "the snapshot publishing step.")
        # Asked now, not when the metadata is written: an editable core-lib
        # answers from its working tree, and the tree that counts is the one
        # the embedders are about to import, not whatever it is 40 min later.
        _require_core_lib_info()

        # From empty, every time. The indexer reads every CSV in the embedded
        # directory and KEEPS an index it finds at the target ("IfNeeded"), so
        # a second build on one machine -- the local loop -- indexed the last
        # build's leftovers or served its index outright. In the image these
        # are always empty already.
        for work in (self.java_generated_csv_dir, self.python_embedded_csv_dir,
                     self.lucene_index_dir):
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)

        try:
            # Step 1: Run Java processor
            with mark("java: FHIR packages -> CSV"):
                exit_code = self.run_java_processor()

            # NOTE: Don't shutdown JVM yet - we need it for IndexBuilder later

            if exit_code != 0:
                print("Warning: Java processor returned non-zero exit code")
                print("Attempting to continue with existing CSV files if available...")

            # Step 1b: SNOMED CT and LOINC, from the published snapshot.
            #
            # A build reads artifacts and contacts nothing. There is no fetch
            # path here any more: expanding from termzilla lives in
            # the snapshot publishing step, which someone runs deliberately to
            # mint a new snapshot, and a build consumes what that produced --
            # exactly the relationship the six BfArM packages already have with
            # input/.
            #
            # Required, not optional -- validated at the top of run(). Making it
            # optional would leave a build that silently produces an index
            # without SNOMED and LOINC whenever the snapshot is missing, and
            # "quietly smaller index" is the failure the old fetch path was
            # already written to refuse.
            with mark("install terminology snapshot"):
                self.terminology_snapshot_info = self._install_terminology_snapshot(
                    terminology_snapshot)

            # Step 2: Find all generated CSVs (one per FHIR package)
            try:
                csv_files = self.find_all_java_generated_csvs()
            except FileNotFoundError as e:
                print(f"Error: {e}")
                print("Please ensure FHIR package files (.tgz) are placed in the input/ directory")
                print("Or use existing CSV files in the java-generated-csv/ directory for testing")
                sys.exit(1)

            # Step 3: Embed every CSV, every (model x variant) combination
            output_files = self.process_all_embeddings(csv_files, models, variants)

            # Step 4: Build Lucene index from the output CSV
            print("\n")
            with mark("lucene: build index"):
                index_exit_code = self.build_lucene_index()

            if index_exit_code != 0:
                # Hard failure on purpose: continuing here once shipped a 699-byte
                # tar of an EMPTY index as a green CI artifact. A build whose
                # indexer failed must fail, not warn.
                sys.exit("IndexBuilder failed -- refusing to archive an empty index")

            # Step 5: Create tar archive of the Lucene index
            if archive:
                with mark("tar + gzip the index"):
                    tar_path = self.tar_lucene_index()
            else:
                _, tar_path = self.write_index_metadata()

            # Step 6: Shutdown JVM after all Java work is complete
            if jpype.isJVMStarted():
                print("Shutting down JVM...")
                jpype.shutdownJVM()
                print("JVM shutdown complete")

            print("=" * 80)
            print(f"Workflow completed successfully!")
            print(f"Embedded CSVs: {[str(f) for f in output_files]}")
            print(f"Lucene index: {self.lucene_index_dir}")
            print(f"{'Tar archive' if archive else 'Metadata (no archive)'}: {tar_path}")
            print("=" * 80)

        finally:
            # Ensure JVM is shutdown even if there's an error
            if jpype.isJVMStarted():
                print("Shutting down JVM (cleanup)...")
                jpype.shutdownJVM()


def main():
    """Main entry point for the orchestrator."""
    print("lucene-index-builder starting")
    # Load .env (GITLAB_TOKEN for the model registry)
    # and for resolving the embedding model from the registry.
    from dotenv import load_dotenv
    load_dotenv()

    import argparse

    from gitlab_registry import GitLabConfig

    parser = argparse.ArgumentParser(description="Semantic Search Embedding Workflow Orchestrator")
    parser.add_argument(
        "--model",
        default="FremyCompany-BioLORD-2023-M",
        help="Registered model name in GitLab Model Registry. This is models[0], "
             "which is first in the embedding order and nothing more -- every "
             "model gets its own named fields (default: BioLORD)."
    )
    parser.add_argument(
        "--model-version",
        default="1.0.0",
        help="Pinned model version (matches the version on the registry, "
             "e.g. \"1.0.0\"). Required for the direct-URL fetch path "
             "used in CI."
    )
    parser.add_argument(
        "--model-project",
        default="semantic-search/deployment/model-registry-manifest",
        help="Project hosting the model registry."
    )
    parser.add_argument(
        "--extra-models",
        nargs="*",
        default=[],
        metavar="NAME[@VERSION]",
        help="Additional registry models to embed and index as extra vector fields "
             "(embedding.<name>.<variant>). Version defaults to --model-version. "
             "Several models share ONE index instead of one rebuild each."
    )
    parser.add_argument(
        "--terminology-snapshot",
        type=Path,
        # Defaulted from the environment so the Dockerfile can switch this on
        # without a conditional CMD: exec-form CMD cannot add an argument only
        # sometimes, but an ENV that expands to empty is simply absent.
        default=os.environ.get("SSB_TERMINOLOGY_SNAPSHOT") or None,
        help="Directory of an extracted terminology-snapshot archive (snapshot.json "
             "plus the CSVs). When given, SNOMED and LOINC are read from it and "
             "termzilla is not contacted -- the same relationship the BfArM packages "
             "already have with input/. Publish one with the snapshot publishing step."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["templated"],
        choices=sorted([*templates.LEGACY_VARIANTS, *templates.DOC_TEMPLATES]),
        help="Embedding-input variants to index: 'templated' is the enriched "
             "CommonEmbeddingTextEnricher sentence (the legacy behaviour, required "
             "but in a --dev-metadata build), 'bare' the plain concept display; "
             "any other is a document template of templates.DOC_TEMPLATES, "
             "rendered at this step (tags from SSB_DOC_TAGS)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Path to monorepo root (default: auto-detect)"
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="GPUs to use for embedding. Default: SSB_GPU_COUNT env or torch.cuda.device_count()."
    )
    parser.add_argument(
        "--precision",
        default=os.environ.get("SSB_PRECISION", "fp32"),
        choices=list(PRECISIONS),
        help="Arithmetic for the forward pass. fp32 (default) is what CI uses and "
             "what every published index was built with; the CI GPUs have no tensor "
             "cores, so fp16 is slower there, not faster. On a newer card tf32 is "
             "2.3x and fp16 at batch 128 is 3.7x, for vectors that differ from fp32 "
             "by cosine 1e-5. Recorded in index-metadata.json."
    )
    parser.add_argument(
        "--dev-metadata",
        action="store_true",
        help="Record commit provenance as null instead of refusing when this build "
             "cannot determine it (an editable core-lib checkout, or running outside "
             "the image). For local throughput runs only: the index it produces is "
             "stamped \"dev_build\": true and must not be published."
    )
    parser.add_argument(
        "--only-terminologies",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Dev builds only (--dev-metadata): index just these terminologies, by "
             "CSV name without version -- icd10gm icd10who icdo3 icf ops orphacodes "
             "snomed-ct loinc. Recorded as dev_subset in index-metadata.json."
    )
    parser.add_argument(
        "--skip-terminologies",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Dev builds only (--dev-metadata): leave these out, e.g. snomed-ct "
             "(65%% of the corpus). Names as for --only-terminologies."
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Write index-metadata.json beside the index and stop: no tarball "
             "(7.5 min of a local build without pigz). For an index served from "
             "its directory; CI publishes the tarball."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("SSB_BATCH_SIZE", DEFAULT_BATCH_SIZE)),
        help=f"Texts per encode call (default: {DEFAULT_BATCH_SIZE}). Raising it "
             "measured slower on both the CI GPUs and a dev card -- see "
             "WorkflowOrchestrator.__init__."
    )
    parser.add_argument(
        "--sort-by-length",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("SSB_SORT_BY_LENGTH", "").lower() in ("1", "true", "yes"),
        help="Group texts of similar length into the same batch. 1.29x on the CI "
             "GPUs together with the batched dispatch, against 1.08x without it. "
             "Off by default because it does not reproduce the same vectors: "
             "measured on SapBERT, 1 query in 2000 gets a different document at "
             "the tenth position of its exact top-10."
    )
    # The image's CMD is fixed and both jobs that build it share it, so an option that
    # exists only as a command-line flag cannot be varied by a pipeline. These four can be
    # set as CI variables the way SSB_GPU_COUNT and SSB_CPU_COUNT already are -- which is
    # what makes a measurement run possible without editing the Dockerfile and rebuilding.
    parser.add_argument(
        "--embed-concurrency",
        type=int,
        default=int(os.environ.get("SSB_EMBED_CONCURRENCY", "1")),
        help="How many models embed at once, sharing the same GPUs. 1 (default) is "
             "one after another, which leaves the cards idle whenever the model is "
             "small enough that this process cannot feed them: measured per model, "
             "e5-small ran at 21%% GPU and BioLORD at 44%%, against 77-81%% for the "
             "large ones. Overlapping changes no vector -- each model keeps its own "
             "workers and its own batches -- but it does share VRAM, and these are "
             "11 GB cards. SSB_EMBED_CONCURRENCY."
    )
    parser.add_argument(
        "--indexing-mode",
        default=os.environ.get("SSB_INDEXING_MODE", "parallel"),
        choices=["ordered", "parallel"],
        help="How documents reach the IndexWriter. 'parallel' (default since "
             "2026-10-21) lets every indexing thread call the writer: 336-371 s at "
             "9-10 cores against 776-783 s at 3.7 for 'ordered', which feeds it in "
             "encounter order from one thread. Document ids then follow completion "
             "order, and the benchmark cannot tell the two apart: over the full sweep "
             "parallel moved no row further than a second ordered build of the same "
             "CSVs did (measured 2026-10-21) -- ordered was never "
             "reproducible either. Recorded in index-metadata.json. SSB_INDEXING_MODE."
    )
    parser.add_argument(
        "--commit-interval",
        type=int,
        default=int(os.environ.get("SSB_COMMIT_INTERVAL", "1000")),
        help="Documents between IndexWriter.commit() calls, 0 for one commit at the end "
             "of each CSV. A commit flushes every buffer and fsyncs the directory, so "
             "the 1,000 this has always used both pays hundreds of fsyncs and takes "
             "segment sizing away from the RAM buffer. SSB_COMMIT_INTERVAL."
    )
    parser.add_argument(
        "--ram-buffer-mb",
        type=float,
        default=float(os.environ.get("SSB_RAM_BUFFER_MB", "16.0")),
        help="IndexWriter RAM buffer. LuceneConfig measured 16 MB as ~4x faster to build "
             "and ~3.3 points of ANN recall@10 worse than 1024 MB; 16 is the published "
             "default. SSB_RAM_BUFFER_MB."
    )
    parser.add_argument(
        "--max-merged-segment-mb",
        type=float,
        default=(float(os.environ["SSB_MAX_MERGED_SEGMENT_MB"])
                 if os.environ.get("SSB_MAX_MERGED_SEGMENT_MB") else None),
        help="Cap on the size of a segment a merge may produce. Unset leaves Lucene's "
             "default of 5 GB, which on a ten-gigabyte index means merging continues "
             "almost to the end: close(), which waits for pending merges, was 614 s of "
             "the 1,308 s indexing phase. Capping it trades merge time for more, smaller "
             "HNSW graphs, and more graphs measured both FASTER to search and MORE "
             "accurate here. Recorded in index-metadata.json. SSB_MAX_MERGED_SEGMENT_MB."
    )
    parser.add_argument(
        "--hnsw-beam-width",
        type=int,
        default=(int(os.environ["SSB_HNSW_BEAM_WIDTH"])
                 if os.environ.get("SSB_HNSW_BEAM_WIDTH") else HNSW_BEAM_WIDTH),
        help=f"Candidates the builder considers when linking each new vector into the "
             f"HNSW graph. Lucene's default is 100; this builds at "
             f"{HNSW_BEAM_WIDTH} (see HNSW_BEAM_WIDTH for the measurement that "
             f"decided it). SSB_HNSW_BEAM_WIDTH."
    )
    parser.add_argument(
        "--hnsw-max-conn",
        type=int,
        default=(int(os.environ["SSB_HNSW_MAX_CONN"])
                 if os.environ.get("SSB_HNSW_MAX_CONN") else HNSW_MAX_CONN),
        help=f"Links per node in the HNSW graph. Lucene's default is 16, which "
             f"left a duplicate-dense field unreachable; this builds at "
             f"{HNSW_MAX_CONN} (see HNSW_MAX_CONN). SSB_HNSW_MAX_CONN."
    )
    def env_int(name: str) -> "int | None":
        return int(os.environ[name]) if os.environ.get(name) else None

    parser.add_argument(
        "--force-merge-segments",
        type=int,
        default=env_int("SSB_FORCE_MERGE_SEGMENTS"),
        help=f"Merge the finished index down to this many segments, i.e. HNSW graphs "
             f"per field ({FORCE_MERGE_SEGMENTS} = leave the writer's layout). One "
             f"graph searches ~4x faster and walks better at small k, but moved one "
             f"benchmark row; see FORCE_MERGE_SEGMENTS. Recorded in "
             f"index-metadata.json. SSB_FORCE_MERGE_SEGMENTS."
    )
    parser.add_argument(
        "--hnsw-merge-workers",
        type=int,
        default=env_int("SSB_HNSW_MERGE_WORKERS"),
        help="Threads one merge may use to build a field's HNSW graph (cpus / 2; 0 or "
             "1 = the merge thread alone, as before 2026-10-21). Better graphs, not a "
             "faster write; see FORCE_MERGE_SEGMENTS. SSB_HNSW_MERGE_WORKERS."
    )
    parser.add_argument(
        "--merge-threads",
        type=int,
        default=env_int("SSB_MERGE_THREADS"),
        help="ConcurrentMergeScheduler threads, the budget the merge workers come out "
             "of (cpus; 0 = Lucene's cores / 2). SSB_MERGE_THREADS."
    )
    parser.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="CPUs to use for Lucene indexing parallelism. Default: SSB_CPU_COUNT env or "
             "os.sched_getaffinity() (what srun -c gave us)."
    )

    args = parser.parse_args()

    global _DEV_METADATA
    _DEV_METADATA = args.dev_metadata
    if (args.only_terminologies or args.skip_terminologies) and not args.dev_metadata:
        parser.error("--only-terminologies / --skip-terminologies make a dev build: "
                     "pass --dev-metadata")

    cfg = GitLabConfig.from_env()
    from gitlab_registry import load_model_from_gitlab_with_ref

    def resolve(spec: str) -> dict:
        name, _, version = spec.partition("@")
        version = version or args.model_version
        print(f"Resolving model {name!r} v{version} from {args.model_project} ...")
        model_path, ref = load_model_from_gitlab_with_ref(
            model_name=name,
            version=version,
            project=args.model_project,
            config=cfg,
        )
        print(f"  ready at {model_path} (package {ref.project}/-/packages/{ref.package_id}, "
              f"sha256 {(ref.sha256 or 'none')[:12]})")
        # The registry's identity for this model, carried through structurally rather
        # than flattened into a string. package_id is the part that matters: it pins
        # the exact upload, so two indexes built from "the same" name and version but
        # different uploads are distinguishable.
        return {
            "name": name,
            "path": str(model_path),
            "identity": {
                "name": ref.name,
                "version": str(ref.version),
                "project": str(ref.project),
                "package_id": ref.package_id,
                # One sha256 over every file of the upload (gitlab-registry-lib
                # files_digest), which the download was checked against: what
                # /system holds the index's model to, beside the package id.
                "sha256": ref.sha256,
            },
        }

    models = [resolve(args.model)] + [resolve(spec) for spec in args.extra_models]

    orchestrator = WorkflowOrchestrator(
        monorepo_root=args.root,
        gpu_count=args.gpus,
        cpu_count=args.cpus,
        batch_size=args.batch_size,
        sort_by_length=args.sort_by_length,
        precision=args.precision,
        embed_concurrency=args.embed_concurrency,
        indexing_mode=args.indexing_mode,
        commit_interval=args.commit_interval,
        ram_buffer_mb=args.ram_buffer_mb,
        max_merged_segment_mb=args.max_merged_segment_mb,
        hnsw_beam_width=args.hnsw_beam_width,
        hnsw_max_conn=args.hnsw_max_conn,
        hnsw_merge_workers=args.hnsw_merge_workers,
        merge_threads=args.merge_threads,
        force_merge_segments=args.force_merge_segments,
    )
    orchestrator.only_terminologies = tuple(args.only_terminologies)
    orchestrator.skip_terminologies = tuple(args.skip_terminologies)
    orchestrator.run(
        models=models,
        variants=tuple(args.variants),
        terminology_snapshot=args.terminology_snapshot,
        archive=not args.no_archive,
    )


if __name__ == "__main__":
    main()
