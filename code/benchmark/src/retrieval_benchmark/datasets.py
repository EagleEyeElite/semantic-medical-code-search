"""BEIR datasets as versioned artifacts.

A dataset is a measuring instrument: the corpus, the queries and the qrels
decide what every metric means. Rebuild it from a newer terminology and the
same model scores differently — not because retrieval changed, but because the
question did.

Today a dataset is whatever `datasets/<name>/` happens to contain, built by
whoever ran the builder last. That is fine for iterating and useless for
comparing: two results a month apart cannot be told apart from two results
against different instruments.

So a dataset gets published like the index does — one package version, a
manifest, and metadata naming the terminology it was built from. A benchmark
then records WHICH dataset version it measured, and the compatibility check
(see eval/compatibility.py) can compare that against the index the search
service actually loaded.

The version scheme is the index's, deliberately: `<date>-<commit>`, so a
listing sorts chronologically and still pins an exact build.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

#: Which CodeSystem each dataset grades against. The same mapping the runner
#: uses to scope a service-backed search — kept here too because a published
#: dataset must state its own system without importing the evaluation code.
DATASET_CODE_SYSTEMS = {
    "snomed-de": "http://snomed.info/sct",
    "icd10gm-de": "http://fhir.de/CodeSystem/bfarm/icd-10-gm",
    "icd10who-de": "http://hl7.org/fhir/sid/icd-10",
    "ops-de": "http://fhir.de/CodeSystem/bfarm/ops",
    "icdo3-de": "http://terminology.hl7.org/CodeSystem/icd-o-3",
    "icf-de": "http://hl7.org/fhir/sid/icf",
    "orpha-de": "http://www.orpha.net",
    "loinc-de": "http://loinc.org",
    "snomed-en": "http://snomed.info/sct",
    "snomed-de2en": "http://snomed.info/sct",
    "snomed-en2de": "http://snomed.info/sct",
    "loinc-en": "http://loinc.org",
    "loinc-de2en": "http://loinc.org",
    "loinc-en2de": "http://loinc.org",
    "orpha-en": "http://www.orpha.net",
    "orpha-de2en": "http://www.orpha.net",
    "orpha-en2de": "http://www.orpha.net",
}

#: The designation languages a dataset's corpus is in -- what a service-backed run
#: asks for (search-service ``languages``, 0.2.8). A dataset not named here is
#: German, which is also what a request naming no languages searches.
DATASET_LANGUAGES = {
    "snomed-en": ["en"],
    "snomed-de2en": ["en"],
    "snomed-en2de": ["de"],
    "loinc-en": ["en"],
    "loinc-de2en": ["en"],
    "loinc-en2de": ["de"],
    "orpha-en": ["en"],
    "orpha-de2en": ["en"],
    "orpha-en2de": ["de"],
}

#: Datasets whose queries are in another language than their corpus. Their
#: queries are not designations of the language searched, so there is no own
#: document to leave out -- and a document whose text equals the query is an
#: identical cognate ("Diabetes mellitus"), a legitimate find, not a leak.
CROSS_LINGUAL = frozenset({
    "snomed-de2en", "snomed-en2de", "loinc-de2en", "loinc-en2de", "orpha-de2en", "orpha-en2de",
})


def dataset_languages(name: str) -> list[str]:
    """The languages ``name``'s corpus is searched in; German by default."""
    return list(DATASET_LANGUAGES.get(name, ["de"]))

#: The files that define a dataset. Anything else in the folder (caches, notes)
#: is not part of what is published, and not part of its identity.
DATASET_FILES = ("corpus.jsonl", "queries.jsonl", "stats.json")

METADATA_NAME = "dataset-metadata.json"


@dataclass(frozen=True)
class DatasetIdentity:
    """What a dataset IS, independent of where it happens to sit on disk."""

    name: str
    code_system: str | None
    terminology_version: str | None
    corpus_documents: int
    #: sha256 over the defining files, in a fixed order. Two datasets with the
    #: same digest are the same instrument.
    content_sha256: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "code_system": self.code_system,
            "terminology_version": self.terminology_version,
            "corpus_documents": self.corpus_documents,
            "content_sha256": self.content_sha256,
        }


def content_digest(dataset_dir: Path) -> str:
    """A digest over the files that define the dataset.

    Ordered by name and length-prefixed, so a rename or a truncation changes
    the digest rather than colliding with another arrangement of the same
    bytes. qrels are included per split, sorted, for the same reason.
    """
    h = hashlib.sha256()
    dataset_dir = Path(dataset_dir)

    parts: list[Path] = [
        dataset_dir / f for f in DATASET_FILES if (dataset_dir / f).exists()
    ]
    qrels = dataset_dir / "qrels"
    if qrels.is_dir():
        parts.extend(sorted(qrels.glob("*.tsv")))

    for path in parts:
        rel = path.relative_to(dataset_dir).as_posix()
        h.update(f"{rel}\x00{path.stat().st_size}\x00".encode())
        with path.open("rb") as fh:
            for block in iter(lambda fh=fh: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def record_terminology_version(dataset_dir: Path, version: str | None) -> None:
    """Stamp a freshly built dataset with the terminology version it came from.

    Written into stats.json, beside the counts the builder already records,
    because it is a fact about the BUILD. `identify` picks it up from there, so
    publishing carries the real version without anyone restating it — which is
    the whole point: every dataset in this repository was published with
    `terminology_version: null` precisely because that restatement was optional
    and got skipped, and a null there means no run against them can prove it
    measured the same terminology the index holds.
    """
    if not version:
        return
    stats = Path(dataset_dir) / "stats.json"
    current = {}
    if stats.exists():
        try:
            current = json.loads(stats.read_text())
        except (OSError, ValueError):
            current = {}
    current["terminology_version"] = version
    stats.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")


def _built_terminology_version(dataset_dir: Path) -> str | None:
    """What the builder recorded, if anything."""
    stats = Path(dataset_dir) / "stats.json"
    if not stats.exists():
        return None
    try:
        return json.loads(stats.read_text()).get("terminology_version")
    except (OSError, ValueError):
        return None


def identify(dataset_dir: Path, *, terminology_version: str | None = None) -> DatasetIdentity:
    """Read a built dataset's identity off disk."""
    dataset_dir = Path(dataset_dir)
    name = dataset_dir.name

    corpus_documents = 0
    stats = dataset_dir / "stats.json"
    if stats.exists():
        try:
            corpus_documents = int(json.loads(stats.read_text()).get("corpus", 0))
        except (OSError, ValueError, TypeError):
            corpus_documents = 0

    # A previously published dataset already states its terminology; prefer
    # that over an argument, so re-publishing cannot silently relabel one.
    existing = dataset_dir / METADATA_NAME
    if terminology_version is None and existing.exists():
        try:
            terminology_version = json.loads(existing.read_text()).get(
                "terminology_version"
            )
        except (OSError, ValueError):
            pass

    # Last: what the builder read out of the source terminology. Lowest
    # precedence so an explicit argument and an already-published identity both
    # win, but present so that a dataset built by this code is never published
    # without stating what it was built from.
    if terminology_version is None:
        terminology_version = _built_terminology_version(dataset_dir)

    return DatasetIdentity(
        name=name,
        code_system=DATASET_CODE_SYSTEMS.get(name),
        terminology_version=terminology_version,
        corpus_documents=corpus_documents,
        content_sha256=content_digest(dataset_dir),
    )


def write_metadata(
    dataset_dir: Path,
    *,
    version: str,
    terminology_version: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Stamp a dataset with the identity it will be published under.

    Written INTO the dataset folder so it travels with the data: a dataset
    unpacked somewhere else still says what it is. `provenance.dataset_provenance`
    reads exactly this file, which is how a benchmark run ends up naming the
    dataset version it measured.
    """
    dataset_dir = Path(dataset_dir)
    identity = identify(dataset_dir, terminology_version=terminology_version)

    metadata = {
        "schema": 1,
        "version": version,
        **identity.as_dict(),
    }
    if extra:
        metadata.update(extra)

    (dataset_dir / METADATA_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def pinned_datasets_version(repo_root: Path | None = None) -> str:
    """The first non-comment line of datasets.version: what this commit measures."""
    path = Path(repo_root or Path(__file__).resolve().parents[2]) / "datasets.version"
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            return line.strip()
    raise ValueError(f"{path}: no version line")


def published_problems(dataset_dir: Path, expected_version: str,
                       digest: str | None = None) -> list[str]:
    """Why a dataset is not the published one the run is pinned to; [] if it is.

    The loinc-de that ran in a local sweep on 2026-10-26 was a copy built a
    month earlier: other synonym queries under the same ids, its own
    dataset-metadata.json saying so, and nothing reading it. Every number on
    that split was another instrument's. A dataset without metadata is a
    local build, not a stale one -- it is reported, and its digest recorded,
    by the caller.
    """
    meta = read_metadata(dataset_dir)
    if meta is None:
        return []
    problems = []
    if meta.get("version") != expected_version:
        problems.append(f"published at {meta.get('version')}, the pin is {expected_version}")
    digest = digest or content_digest(dataset_dir)
    if meta.get("content_sha256") and meta["content_sha256"] != digest:
        problems.append("its files are not the published bytes (content_sha256 differs)")
    return problems


def read_metadata(dataset_dir: Path) -> dict | None:
    """The published identity of a dataset, or None if it was built locally."""
    path = Path(dataset_dir) / METADATA_NAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def terminology_version_of(dataset_dir: Path) -> str | None:
    """What the compatibility check compares against the index.

    Resolved the same way `identify` resolves it, and for the same reason: the
    published identity first, then what the builder recorded at build time. It
    used to read only `dataset-metadata.json`, which meant a dataset that stated
    its version perfectly well — because the builder had read it out of the
    source terminology — still failed the compatibility check until someone
    published it. Two resolution orders for one fact is one too many.

    None means the dataset does not state it anywhere. Reported as unverifiable
    rather than as a pass, because "we could not check" and "it matched" are
    different facts and only one of them justifies publishing a number.
    """
    meta = read_metadata(dataset_dir)
    if meta and meta.get("terminology_version"):
        return meta["terminology_version"]
    return _built_terminology_version(dataset_dir)
