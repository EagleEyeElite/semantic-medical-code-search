#!/usr/bin/env python3
"""Prove which terminology release a built dataset came from, and stamp it.

WHY THIS EXISTS. A dataset that does not state its terminology version cannot be
shown to describe the terminology the deployed index holds, so the compatibility
check refuses to start and the publish gate refuses the result — correctly. Every
dataset in this repository was published with `terminology_version: null`,
because stating it was an optional hand-typed flag at publish time.

The builder now reads the version out of the ClaML file it builds from, which
fixes the future. It does not fix datasets that are already built and whose
ClaML sources are no longer on the machine. The obvious shortcut — copy the
version off the deployed index and stamp it — is exactly the fraud the gate
exists to prevent: it asserts the match the gate is asking you to prove.

So prove it instead. BfArM publishes each release as a FHIR CodeSystem in the
package registry (the same artifacts the lucene index is built from, pinned by
version and digest). A dataset built from release X contains X's codes and X's
German titles. If every code in the corpus is present in that release and every
title matches it exactly, the dataset was built from that release — that is
evidence, not assumption, and it is recorded so the next person can re-check it.

WHITESPACE IS NORMALISED, and nothing else. The ClaML export and the FHIR
rendering differ on non-breaking spaces ("Lipödem, Stadium\\u00a0I" against
"Lipödem, Stadium I") for 178 of ICD-10-GM's 16,905 titles. That is a rendering
difference between two encodings of one release, not a content difference. Any
other difference is treated as a failure to prove.

WHAT THIS CANNOT PROVE. Some releases publish a CodeSystem with no `display` at
all — ICF 2005 carries codes and hierarchy only, so there are no titles to
compare and the answer is "unproven", which is honest and is not the same as a
mismatch. Those datasets keep their null and stay unpublishable until someone
rebuilds them from source.

    scripts/verify-terminology.py --dataset datasets/icd10gm-de \\
        --package bfarm.terminologien.icd10gm --version 2026.0.0 --stamp
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tarfile
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrieval_benchmark.datasets import record_terminology_version  # noqa: E402

#: Where the BfArM FHIR packages live. The same registry and project the lucene
#: index is published to, because they are the same artifacts the index is built
#: from — proving a dataset against anything else would prove the wrong thing.
DEFAULT_REGISTRY = (
    "https://gitlab.example.org/api/v4/projects/12618/packages/generic"
)


def normalise(text: str) -> str:
    """NFC, non-breaking spaces folded, runs of whitespace collapsed."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").replace("\xa0", " ")).strip()


def concepts_of(code_system: dict) -> dict[str, str]:
    """`{code: German label}` for the whole hierarchy, flattened.

    The label is not always `display`. BfArM ships the international
    classification and its German rendering as two CodeSystems in one package —
    `CodeSystem-icdo-3-2.json` (lang=en, display only) beside
    `CodeSystem-icdo-translation-3-2.json` (lang=de, the German in
    `designation`). ICF goes further and publishes the base system with no
    display at all.

    Reading only `display` therefore made ICF look like "this release publishes
    no labels" and ICD-O-3 like "every title differs", when in both cases the
    German was sitting in the translation beside it. Prefer a designation, fall
    back to display.
    """

    def walk(nodes):
        for node in nodes:
            yield node
            yield from walk(node.get("concept", []))

    catalogue = {}
    for concept in walk(code_system.get("concept", [])):
        designations = [d.get("value") for d in concept.get("designation", []) if d.get("value")]
        label = designations[0] if designations else concept.get("display", "")
        catalogue[concept["code"]] = label
    return catalogue


def fetch_package(package: str, version: str, registry: str, token: str | None) -> bytes:
    """The published archive, whichever extension it was uploaded under.

    The BfArM packages are `<name>-<version>.tgz`; the SNOMED/LOINC snapshot is
    `<name>-<version>.tar.gz`. Both are gzipped tars and the difference is only
    what the publisher happened to name them, so try both rather than making the
    caller know.
    """
    errors = []
    for extension in (".tgz", ".tar.gz"):
        url = f"{registry.rstrip('/')}/{package}/{version}/{package}-{version}{extension}"
        request = urllib.request.Request(url)
        if token:
            request.add_header("PRIVATE-TOKEN", token)
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.read()
        except Exception as cause:
            errors.append(f"{url}: {cause}")
    raise SystemExit("could not fetch the package:\n  " + "\n  ".join(errors))


def snapshot_catalogue(tgz: bytes, member: str) -> tuple[str, str, dict[str, str]]:
    """`{code: display}` from the SNOMED/LOINC terminology snapshot.

    SNOMED and LOINC are not BfArM FHIR packages — they are expanded out of
    termzilla and published as one pinned snapshot of CSVs, because a live
    terminology server as a build-time dependency is not a pin. The columns are
    pipe-separated: conceptCode, conceptDisplay, conceptDisplayType.

    Same proof, different container: a dataset built from this snapshot contains
    its codes and its displays -- German ones, or for ``snomed-ct-en.csv``
    (2026-10-25) the en-US ones of the same edition.
    """
    import csv
    import io as _io

    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as archive:
        names = [m.name for m in archive.getmembers() if m.isfile()]
        target = next((n for n in names if os.path.basename(n) == member), None)
        if target is None:
            raise SystemExit(f"{member} is not in this snapshot (it has: {names})")
        text = archive.extractfile(target).read().decode("utf-8")
        meta = next((n for n in names if os.path.basename(n) == "snapshot.json"), None)
        version = ""
        if meta:
            with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as again:
                version = str(json.load(again.extractfile(meta)).get("version", ""))

    catalogue: dict[str, str] = {}
    resource_version = ""
    for row in csv.DictReader(_io.StringIO(text), delimiter="|", quotechar='"'):
        code = row.get("conceptCode")
        if not code or row.get("conceptDisplayType") != "display":
            continue
        resource_version = resource_version or row.get("resourceVersion", "")
        catalogue.setdefault(code, row.get("conceptDisplay", ""))
    return target, (resource_version or version), catalogue


def code_system_from(tgz: bytes, wanted: str | None) -> tuple[str, dict]:
    """The package's primary CodeSystem.

    A BfArM package holds the classification plus its attribute systems
    (agehigh, sexcode, …). The primary one is the shortest name, which is the
    classification itself rather than one of its qualifiers.
    """
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as archive:
        names = [
            m.name for m in archive.getmembers()
            if m.isfile() and os.path.basename(m.name).startswith("CodeSystem-")
        ]
        if not names:
            raise SystemExit("this package contains no CodeSystem")
        # Prefer the German translation when the package ships one: it is the
        # CodeSystem whose labels the datasets were built from.
        translations = [n for n in names if "translation" in os.path.basename(n)]
        pool = translations or names
        chosen = wanted if wanted in names else min(pool, key=lambda n: len(os.path.basename(n)))
        return chosen, json.load(archive.extractfile(chosen))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--package", required=True,
                    help="e.g. bfarm.terminologien.icd10gm")
    ap.add_argument("--version", required=True, help="package version, e.g. 2026.0.0")
    ap.add_argument("--registry", default=os.environ.get("PACKAGE_API", DEFAULT_REGISTRY))
    ap.add_argument("--token", default=os.environ.get("GITLAB_TOKEN"))
    ap.add_argument("--code-system", default=None,
                    help="Override which CodeSystem file in the package to compare against.")
    ap.add_argument("--snapshot-member", default=None, metavar="FILE",
                    help="Compare against a CSV inside the terminology snapshot "
                         "(snomed-ct.csv, snomed-ct-en.csv or loinc.csv) instead of a "
                         "FHIR CodeSystem. "
                         "SNOMED and LOINC are published that way.")
    ap.add_argument("--archive", type=Path, default=None, metavar="TGZ",
                    help="Read the package from this local file instead of the registry: "
                         "the same bytes, proven before they are uploaded (a new snapshot "
                         "and the datasets built from it move in one release).")
    ap.add_argument("--stamp", action="store_true",
                    help="On proof, record the version into the dataset. Without this "
                         "the check reports and changes nothing.")
    args = ap.parse_args()

    corpus_path = args.dataset / "corpus.jsonl"
    if not corpus_path.exists():
        raise SystemExit(f"{corpus_path} does not exist")

    tgz = (args.archive.read_bytes() if args.archive
           else fetch_package(args.package, args.version, args.registry, args.token))
    if args.snapshot_member:
        name, release, catalogue = snapshot_catalogue(tgz, args.snapshot_member)
        source = f"{args.package}/{args.version}"
    else:
        name, code_system = code_system_from(tgz, args.code_system)
        catalogue = concepts_of(code_system)
        release = str(code_system.get("version") or args.version)
        source = code_system.get("url")

    print(f"comparing {args.dataset} against {name}")
    print(f"  {source} version {release} — {len(catalogue)} concepts")

    if not any(catalogue.values()):
        print("\nUNPROVEN: this release publishes no displays, so there are no titles to\n"
              "compare. That is not a mismatch — it is an absence of evidence. The dataset\n"
              "keeps its null and stays unpublishable until it is rebuilt from source.",
              file=sys.stderr)
        return 2

    corpus = [json.loads(line) for line in corpus_path.open(encoding="utf-8") if line.strip()]
    absent = [d["_id"] for d in corpus if d["_id"] not in catalogue]
    differing = [
        (d["_id"], d.get("title", ""), catalogue[d["_id"]])
        for d in corpus
        if d["_id"] in catalogue and normalise(d.get("title", "")) != normalise(catalogue[d["_id"]])
    ]

    print(f"  corpus {len(corpus)} documents — {len(absent)} absent, {len(differing)} titles differ")

    if absent or differing:
        print("\nUNPROVEN: this dataset was not built from that release.", file=sys.stderr)
        for code in absent[:5]:
            print(f"  absent from the release: {code}", file=sys.stderr)
        for code, ours, theirs in differing[:5]:
            print(f"  {code}: dataset {ours!r} != release {theirs!r}", file=sys.stderr)
        return 1

    print(f"\nPROVEN: every one of {len(corpus)} codes is in {release}, and every title\n"
          f"matches it. This dataset was built from that release.")

    if args.stamp:
        record_terminology_version(args.dataset, release)
        # The evidence, beside the claim. A stamp that cannot be re-checked is
        # just the hand-typed flag again, with extra steps.
        stats = args.dataset / "stats.json"
        current = json.loads(stats.read_text()) if stats.exists() else {}
        current["terminology_version_evidence"] = {
            "method": "every corpus code and title matched the published release",
            "package": f"{args.package}/{args.version}",
            "code_system": source,
            "release_version": release,
            "concepts_in_release": len(catalogue),
            "corpus_documents": len(corpus),
            "normalisation": "NFC, non-breaking spaces folded, whitespace runs collapsed",
        }
        stats.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
        print(f"stamped {args.dataset}: terminology_version = {release}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
