"""Per-query lexical overlap, measured the way the deployed lexical retrievers see text.

The builder's `overlap` (concept.overlap) is Ngo et al.'s word overlap: lowercased
`\\w+` tokens. That was defined on English, where a compound is two words. In German
it is one: "Rückenschmerz" and "Rückenschmerzen" share no whole word, so the pair
lands in the zero bin whatever the deployed lexical search makes of it.

This module measures overlap with the analyzers the index is built and searched
with instead:

    overlap = |A(query) ∩ A(title)| / |A(query)|

where A is the token set of a text after the analyzer of one lexical field:

    axis           retriever      field           analyzer (core-lib LuceneConfig)
    bm25_word      bm25_word      text_word       LexicalChainAnalyzer(WORD)
    bm25_3gram_wb  bm25_3gram_wb  text_gram3_wb   LexicalChainAnalyzer(GRAM3_WB)

With several relevant documents the maximum over their titles is taken, so an
overlap of 0 means the query shares no analysed token with ANY of its targets'
titles. Both retrievers match any token, so on an index whose lexical
fields hold exactly those titles, 0 means the retriever cannot return a target at
all -- see "Where 0 does not yet mean unreachable" in the README for the
terminologies where the index holds more text per concept than the title.

WHERE THE TOKENS COME FROM. Not from a Python reimplementation: Hunspell stemming
and ICU tokenization only behave identically inside Lucene. core-lib's AnalyzeCli
runs `LuceneConfig.getAnalyzer()` -- the per-field wrapper the lucene-index-builder
writes documents with and the search-service parses queries with. It is compiled
against core-lib checked out at the commit the INDEX was built with, so the
analyzers are that commit's code, not an equivalent of it. The CLI's own source is
read from ANALYZE_CLI_COMMIT; it uses only LuceneConfig and ConceptField, which
every commit has.

WHERE THE RESULT GOES. A sidecar per dataset and core-lib commit:

    datasets/<name>/lexical-overlap/<core-lib commit>.jsonl   one line per query
    datasets/<name>/lexical-overlap/<core-lib commit>.json    how it was made

Not into queries.jsonl or stats.json: those define the dataset's identity
(datasets.DATASET_FILES), and the overlap is a fact about an ANALYZER, not about
the terminology. Rebuilding it for a new core-lib must not make a new dataset.

THE GUARD. `load()` is the only way a sweep reads it, and it refuses when
  - no sidecar exists for the index's own core-lib commit,
  - the dataset changed after the sidecar was made (content_sha256),
  - the sidecar's data file was edited after it was made (sha256).
A refusal costs the analyzer-overlap stratification of that dataset, never a
retrieval number, and the sweep records the reason in its manifest.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .datasets import content_digest, read_metadata

SCHEMA = 1

#: Where core-lib is cloned from. Override with RB_CORE_LIB_REPO (a URL or a local
#: clone), e.g. on a machine that already has one.
CORE_LIB_REPO = os.environ.get(
    "RB_CORE_LIB_REPO",
    "https://gitlab.example.org/semantic-search/deployment/core-lib.git",
)

#: A command prefix for maven, javac and java, e.g. ``singularity exec <maven.sif>``
#: on a node without a JDK 21 and Maven (the SLURM nodes: CI sets it from
#: docker.io/maven:3.9-eclipse-temurin-21, the image search-service is built with).
#: git stays on the host. Empty: the tools on PATH.
JVM_EXEC = shlex.split(os.environ.get("RB_JVM_EXEC", ""))

#: The core-lib commit the AnalyzeCli SOURCE is read from. Independent of the commit
#: the analyzers come from (the index's), which is the point.
ANALYZE_CLI_COMMIT = "f1cd671"
ANALYZE_CLI_PATH = (
    "java-module/src/main/java/de/conradklaus/semanticsearch/tools/AnalyzeCli.java"
)
ANALYZE_CLI_CLASS = "de.conradklaus.semanticsearch.tools.AnalyzeCli"

#: axis -> (retriever id, index field the retriever searches, analyzer on that field).
#: An annotation covers the axes whose field the core-lib commit actually indexes
#: (AnalyzeCli reports them): both from core-lib 0.2.6 on.
AXES = {
    "bm25_word": ("bm25_word", "text_word", "LexicalChainAnalyzer(WORD)"),
    "bm25_3gram_wb": ("bm25_3gram_wb", "text_gram3_wb", "LexicalChainAnalyzer(GRAM3_WB)"),
}

#: Suffix of the IDF-weighted variant of every axis.
WEIGHTED = "_w"

SIDECAR_DIR = "lexical-overlap"

FORMULA = "overlap = |A(query) ∩ A(title)| / |A(query)|, A = analysed token set"
FORMULA_WEIGHTED = (
    "overlap_w = sum idf(t) over A(query) ∩ A(title) / sum idf(t) over A(query), "
    "idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)) -- BM25's idf, with N and df "
    "counted over the dataset's own corpus titles, per field")
TARGET_RULE = "maximum over the titles of all relevant documents of the query"

_REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("RB_CORE_LIB_CACHE", _REPO_ROOT / "vendor" / "core-lib"))

#: The same bins and labels the builder writes into stats.json.
BUCKETS = ["0.0 (no lexical overlap)", "(0,0.5)", "[0.5,1)", "1.0 (full overlap)"]
_US = "\x1f"
_BREAKS = re.compile(r"[\t\r\n]+")


def bucket(ov: float) -> str:
    if ov == 0.0:
        return BUCKETS[0]
    if ov < 0.5:
        return BUCKETS[1]
    if ov < 1.0:
        return BUCKETS[2]
    return BUCKETS[3]


class LexicalOverlapUnavailable(Exception):
    """The analyzer overlap of a dataset cannot be used against this index."""


# --------------------------------------------------------------------------- toolchain

@dataclass(frozen=True)
class Toolchain:
    """core-lib at one commit, built, with AnalyzeCli compiled against it."""

    core_lib_commit: str
    core_lib_version: str
    analyze_cli_commit: str
    classpath: str
    describe: dict = field(default_factory=dict)


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
        raise RuntimeError(f"{' '.join(cmd[:3])} ... failed ({proc.returncode}):\n{tail}")
    return proc.stdout


def _public(url: str) -> str:
    """The URL without credentials (a CI job token), for the mirror's config."""
    return re.sub(r"^(https?://)[^/@]+@", r"\1", url)


def _mirror() -> Path:
    mirror = CACHE / "core-lib.git"
    if not mirror.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--quiet", "--bare", CORE_LIB_REPO, str(mirror)])
        # A cached mirror outlives the job token it was cloned with: keep none.
        _run(["git", "--git-dir", str(mirror), "remote", "set-url", "origin",
              _public(CORE_LIB_REPO)])
    return mirror


def _resolve(commit: str) -> str:
    mirror = _mirror()
    for attempt in (0, 1):
        proc = subprocess.run(
            ["git", "--git-dir", str(mirror), "rev-parse", "--verify", "--quiet",
             f"{commit}^{{commit}}"],
            capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout.strip()
        if attempt == 0:
            # By URL, not "origin": this job's credentials, not a stored one.
            _run(["git", "--git-dir", str(mirror), "fetch", "--quiet", CORE_LIB_REPO,
                  "+refs/heads/*:refs/heads/*"])
    raise LexicalOverlapUnavailable(f"core-lib commit {commit} not found in {CORE_LIB_REPO}")


def toolchain(core_lib_commit: str) -> Toolchain:
    """core-lib at `core_lib_commit`, built once and cached under vendor/core-lib/."""
    full = _resolve(core_lib_commit)
    cli_full = _resolve(ANALYZE_CLI_COMMIT)
    root = CACHE / full
    src = root / "src"
    module = src / "java-module"
    classes = root / "analyze-cli-classes"
    ready = root / f"READY-{cli_full}"
    if not ready.exists():
        shutil.rmtree(root, ignore_errors=True)
        src.mkdir(parents=True)
        archive = _mirror_archive(full)
        _run(["tar", "-x", "-f", str(archive), "-C", str(src)])
        archive.unlink()
        _run([*JVM_EXEC, "mvn", "-q", "-f", str(module / "pom.xml"), "-DskipTests",
              "package", "dependency:copy-dependencies",
              "-DoutputDirectory=target/deps", "-DincludeScope=runtime"])
        cli_src = root / "analyze-cli-src" / "AnalyzeCli.java"
        cli_src.parent.mkdir(parents=True)
        cli_src.write_text(
            _run(["git", "--git-dir", str(_mirror()), "show",
                  f"{cli_full}:{ANALYZE_CLI_PATH}"]), encoding="utf-8")
        _run([*JVM_EXEC, "javac", "-encoding", "UTF-8", "-nowarn",
              "-cp", f"{module}/target/classes:{module}/target/deps/*",
              "-d", str(classes), str(cli_src)])
        ready.write_text(f"core-lib {full}\nanalyze-cli {cli_full}\n")
    classpath = f"{classes}:{module}/target/classes:{module}/target/deps/*"
    tc = Toolchain(
        core_lib_commit=full,
        core_lib_version=_pom_version(module / "pom.xml"),
        analyze_cli_commit=cli_full,
        classpath=classpath,
    )
    return Toolchain(**{**tc.__dict__, "describe": _describe(tc)})


def _mirror_archive(commit: str) -> Path:
    fd, name = tempfile.mkstemp(suffix=".tar")
    os.close(fd)
    _run(["git", "--git-dir", str(_mirror()), "archive", "--format=tar",
          f"--output={name}", commit, "java-module"])
    return Path(name)


def _pom_version(pom: Path) -> str:
    text = pom.read_text(encoding="utf-8")
    m = re.search(r"<artifactId>semsearch-core</artifactId>\s*<version>([^<]+)</version>", text)
    return m.group(1).strip() if m else "unknown"


def _java(tc: Toolchain, *args: str) -> None:
    _run([*JVM_EXEC, "java", "--enable-native-access=ALL-UNNAMED", "-cp", tc.classpath,
          ANALYZE_CLI_CLASS, *args])


def _describe(tc: Toolchain) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "describe.tsv"
        _java(tc, "--describe", "--out", str(out))
        described: dict = {"fields": {}}
        for line in out.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if parts[0] == "field":
                described["fields"][parts[1]] = parts[2]
            else:
                described[parts[0]] = parts[1]
    return described


def analyze(tc: Toolchain, texts: dict[str, str]) -> dict[str, dict[str, frozenset[str]]]:
    """id -> {field: token set}, for both lexical fields."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.tsv"
        out = Path(tmp) / "out.tsv"
        with src.open("w", encoding="utf-8") as fh:
            for key, text in texts.items():
                if "\t" in key or "\n" in key:
                    raise ValueError(f"id not writable as TSV: {key!r}")
                # A tab or newline inside a text would break the line format; every
                # analyzer here splits on them exactly as on a space.
                clean = _BREAKS.sub(" ", text)
                fh.write(f"{key}\t{clean}\n")
        _java(tc, "--in", str(src), "--out", str(out))
        result: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
        for line in out.read_text(encoding="utf-8").splitlines():
            key, fld, toks = line.split("\t", 2)
            result[key][fld] = frozenset(t for t in toks.split(_US) if t)
    missing = set(texts) - set(result)
    if missing:
        raise RuntimeError(f"AnalyzeCli returned no tokens for {len(missing)} ids")
    return dict(result)


# --------------------------------------------------------------------------- overlap

def overlap_ratio(query: frozenset[str], titles: list[frozenset[str]]) -> float:
    """max over titles of |Q ∩ T| / |Q|; 0.0 when the analyzer leaves no query token."""
    if not query or not titles:
        return 0.0
    return round(max(len(query & t) / len(query) for t in titles), 4)


def _read_dataset(dataset_dir: Path):
    queries: dict[str, tuple[str, str]] = {}
    with (dataset_dir / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            queries[q["_id"]] = (q["text"], q.get("metadata", {}).get("split", ""))
    titles: dict[str, str] = {}
    with (dataset_dir / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            titles[d["_id"]] = d.get("title") or d.get("text") or ""
    targets: dict[str, set[str]] = defaultdict(set)
    for split in ("lookup", "synonym"):
        path = dataset_dir / "qrels" / f"{split}.tsv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            next(fh, None)
            for line in fh:
                qid, doc, score = line.rstrip("\n").split("\t")
                if float(score) > 0:
                    targets[qid].add(doc)
    return queries, titles, targets


def idf(df: int, n: int) -> float:
    """BM25's idf: ln(1 + (N - df + 0.5) / (df + 0.5))."""
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def weighted_ratio(query: frozenset[str], titles: list[frozenset[str]], weight) -> float:
    """max over titles of idf-mass(Q ∩ T) / idf-mass(Q); 0.0 without query tokens."""
    total = sum(weight(t) for t in query)
    if not query or not titles or total <= 0:
        return 0.0
    return round(max(sum(weight(t) for t in query & tt) / total for tt in titles), 4)


def compute(dataset_dir: Path, analyze_fn, axes: dict | None = None) -> tuple[list[dict], dict]:
    """Per-query overlaps and the summary, given an `analyze_fn(texts) -> tokens`.

    Every axis twice: the plain token share, and the IDF-weighted share (suffix
    WEIGHTED), with document frequencies counted over all of the dataset's corpus
    titles. Split from `annotate` so the arithmetic is testable without a JVM.
    """
    axes = AXES if axes is None else axes
    queries, titles, targets = _read_dataset(Path(dataset_dir))
    texts = {f"q:{qid}": text for qid, (text, _) in queries.items()}
    texts.update({f"d:{doc}": title for doc, title in titles.items()})
    tokens = analyze_fn(texts)

    n_titles = len(titles)
    weights = {}
    for axis, (_, fld, _) in axes.items():
        df: dict[str, int] = defaultdict(int)
        for doc in titles:
            for tok in tokens.get(f"d:{doc}", {}).get(fld, frozenset()):
                df[tok] += 1
        weights[axis] = (lambda d: (lambda t: idf(d.get(t, 0), n_titles)))(df)

    names = [a for axis in axes for a in (axis, axis + WEIGHTED)]
    rows: list[dict] = []
    hist = {name: defaultdict(lambda: defaultdict(int)) for name in names}
    empty = {axis: 0 for axis in axes}
    for qid in sorted(queries):
        text, split = queries[qid]
        if qid not in targets:
            continue
        row = {"_id": qid, "split": split}
        for axis, (_, fld, _) in axes.items():
            q = tokens[f"q:{qid}"].get(fld, frozenset())
            ts = [tokens[f"d:{d}"].get(fld, frozenset())
                  for d in sorted(targets[qid]) if f"d:{d}" in tokens]
            if not q:
                empty[axis] += 1
            for name, ov in ((axis, overlap_ratio(q, ts)),
                             (axis + WEIGHTED, weighted_ratio(q, ts, weights[axis]))):
                row[name] = ov
                hist[name][split][bucket(ov)] += 1
        rows.append(row)
    summary = {
        "queries": len(rows),
        "query_without_tokens": empty,
        "hist": {name: {s: {b: h[s].get(b, 0) for b in BUCKETS} for s in sorted(h)}
                 for name, h in hist.items()},
    }
    return rows, summary


def annotate(dataset_dir: Path, tc: Toolchain) -> dict:
    """Write the sidecar for `dataset_dir` at the toolchain's core-lib commit."""
    dataset_dir = Path(dataset_dir)
    indexed = set(tc.describe.get("fields", {}))
    axes = {a: v for a, v in AXES.items() if v[1] in indexed} if indexed else AXES
    rows, summary = compute(dataset_dir, lambda texts: analyze(tc, texts), axes)

    outdir = dataset_dir / SIDECAR_DIR
    outdir.mkdir(exist_ok=True)
    data = outdir / f"{tc.core_lib_commit}.jsonl"
    with data.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = read_metadata(dataset_dir) or {}
    provenance = {
        "schema": SCHEMA,
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "formula": FORMULA,
        "formula_weighted": FORMULA_WEIGHTED,
        "target_rule": TARGET_RULE,
        "axes": {
            axis: {
                "retriever": retriever,
                "field": fld,
                "analyzer": analyzer,
                "fingerprint": tc.describe.get("fields", {}).get(fld),
            }
            for axis, (retriever, fld, analyzer) in axes.items()
        },
        "core_lib": {
            "commit": tc.core_lib_commit,
            "version": tc.core_lib_version,
            "lucene_version": tc.describe.get("lucene_version"),
            "java_version": tc.describe.get("java_version"),
            "resources_sha256": tc.describe.get("resources_sha256"),
        },
        "analyze_cli_commit": tc.analyze_cli_commit,
        "dataset": {
            "name": dataset_dir.name,
            "version": meta.get("version"),
            "content_sha256": content_digest(dataset_dir),
        },
        "file": {"name": data.name, "sha256": _sha256(data)},
        **summary,
    }
    (outdir / f"{tc.core_lib_commit}.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return provenance


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- the guard

def load(dataset_dir: Path, core_lib_commit: str | None) -> tuple[dict[str, dict[str, float]], dict]:
    """{axis: {query id: overlap}} and the provenance, for the index's core-lib commit.

    Raises LexicalOverlapUnavailable with the reason instead of returning numbers
    made with another analyzer, for another dataset, or edited by hand.
    """
    dataset_dir = Path(dataset_dir)
    if not core_lib_commit:
        raise LexicalOverlapUnavailable(
            "the index does not state its core-lib commit, so no analyzer can be matched")
    outdir = dataset_dir / SIDECAR_DIR
    candidates = sorted(outdir.glob("*.json")) if outdir.is_dir() else []
    chosen = None
    for path in candidates:
        commit = path.stem
        if commit.startswith(core_lib_commit) or core_lib_commit.startswith(commit):
            chosen = path
            break
    if chosen is None:
        have = ", ".join(p.stem[:8] for p in candidates) or "none"
        raise LexicalOverlapUnavailable(
            f"no analyzer overlap for core-lib {core_lib_commit[:8]} (have: {have}); run "
            f"`retrieval-benchmark lexical-overlap --core-lib {core_lib_commit[:8]} "
            f"--dataset {dataset_dir}`")

    provenance = json.loads(chosen.read_text(encoding="utf-8"))
    if provenance.get("schema") != SCHEMA:
        raise LexicalOverlapUnavailable(f"{chosen.name}: schema {provenance.get('schema')}")
    digest = content_digest(dataset_dir)
    if provenance.get("dataset", {}).get("content_sha256") != digest:
        raise LexicalOverlapUnavailable(
            f"{chosen.name} was made for another build of {dataset_dir.name} "
            "(content_sha256 differs); recompute it")
    data = outdir / provenance["file"]["name"]
    if not data.exists() or _sha256(data) != provenance["file"]["sha256"]:
        raise LexicalOverlapUnavailable(f"{data.name} is missing or was edited after it was made")

    by_axis: dict[str, dict[str, float]] = defaultdict(dict)
    with data.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for name, value in row.items():
                if name not in ("_id", "split"):
                    by_axis[name][row["_id"]] = value
    return dict(by_axis), provenance



def distribution(dataset_dir: Path, core_lib_commit: str | None) -> dict[str, dict[str, list[float]]]:
    """{split: {axis: sorted overlaps}} of every query of the dataset, for the
    index's core-lib commit -- what a density of the overlap is drawn from.

    Through load(), so it is refused for exactly the reasons the bins are; the
    split of each query is read from the same (verified) data file, since
    load() keeps only the values.
    """
    by_axis, provenance = load(dataset_dir, core_lib_commit)
    splits: dict[str, str] = {}
    with (Path(dataset_dir) / SIDECAR_DIR / provenance["file"]["name"]).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            splits[row["_id"]] = row.get("split", "")
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for axis, values in by_axis.items():
        for qid, value in values.items():
            out[splits.get(qid, "")][axis].append(value)
    return {split: {axis: sorted(v) for axis, v in axes.items()}
            for split, axes in sorted(out.items())}

def manifest_record(provenance: dict) -> dict:
    """What a sweep manifest records about the overlap it stratified by."""
    return {
        "state": "ok",
        "formula": provenance["formula"],
        "formula_weighted": provenance.get("formula_weighted"),
        "target_rule": provenance["target_rule"],
        "axes": provenance["axes"],
        "core_lib": provenance["core_lib"],
        "analyze_cli_commit": provenance["analyze_cli_commit"],
        "file": provenance["file"],
        "dataset_content_sha256": provenance["dataset"]["content_sha256"],
    }
