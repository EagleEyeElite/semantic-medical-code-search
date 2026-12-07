#!/usr/bin/env python3
"""A run is named after everything it measured.

    check-run-version.py <manifest.json> <version>   # may the run be published under this name?
    check-run-version.py --name <manifest.json>      # the name it must be published under

The name is

    i<index>-b<benchmark>-s<search-service>-r<rerank-service>
    i66d7c6b4-b5acf3cae-s8900a238-r2b166996

-- the index the rows were measured against (its version: the first eight
characters of the published tarball's sha256), this repository's commit that
measured them, and the two services the queries went through, each as the
first eight characters of the commit the manifest records. Every part carries
its label, so a name reads without knowing which position is which. All four decide the
rows, so all four are in the name: two runs share a name only when they
measured the same system with the same code, and a re-measurement of that is
the same thing measured again.

WHY ALL FOUR. A run used to be ``<date>-<commit>``, which is not unique per
run: four sweeps on 2026-09-23 published to the same version and replaced each
other, so a pinned run could change under a deployment that had baked it. It
became ``<index version>-<commit>``, which left the services out: a release
that changed only the rerank-service (or the search-service) measured a new
system under the name of a run that already existed, and the deployment's
pin-release.py rightly refused it -- so every such release needed a commit to
this repository that changed nothing but the name (5acf3cae, 2026-10-20). With
the services in the name that commit is never needed, and the deployment
reads from a run's name which system it describes before fetching anything.

The index part was ``<date>-<builder commit>`` until 2026-10-20, which named
the code that built an index and not the index: a rebuild of one commit
(the HNSW graph is not deterministic) was different bytes under one name. The
index version is the content's hash now, and the builder commit is in the
index's metadata, where it always was. A manifest whose index version is not
eight hex characters is from before that and has no name.

The name is computed from the MANIFEST, not from the job's variables, so it
states what these rows actually measured.
"""

from __future__ import annotations

import json
import re
import sys

_COMMIT = re.compile(r"[0-9a-f]{8}")


def _commit(value: object) -> str | None:
    text = str(value or "")[:8]
    return text if _COMMIT.fullmatch(text) else None


def run_name(manifest: dict) -> tuple[str | None, str | None]:
    """(the name this manifest is published under, None) or (None, why it has none)."""
    index = (manifest.get("index") or {}).get("version")
    if not index:
        return None, (
            "the manifest does not say which index version it measured "
            "(index.version) -- set INDEX_VERSION for the sweep"
        )
    if not _COMMIT.fullmatch(str(index)):
        return None, (
            f"the manifest's index version {index!r} is not an index version: it is the "
            "first eight hex characters of the published tarball's sha256 (e.g. 66d7c6b4)"
        )
    parts = {
        "this repository": (manifest.get("benchmark") or {}).get("commit"),
        "the search-service": (manifest.get("service") or {}).get("commit"),
        "the rerank-service": (manifest.get("embed_service") or {}).get("commit"),
    }
    missing = [what for what, value in parts.items() if not _commit(value)]
    if missing:
        return None, (
            "the manifest does not record the commit of " + " and ".join(missing)
            + "; a run is named after everything it measured, so it cannot be published without"
        )
    bench, search, rerank = (_commit(v) for v in parts.values())
    return f"i{index}-b{bench}-s{search}-r{rerank}", None


def check(manifest: dict, version: str) -> str | None:
    """The reason ``version`` is not a name for this manifest; None if it is."""
    name, why = run_name(manifest)
    if name is None:
        return why
    if version != name:
        return (
            f"publishing as {version!r}, but these rows measured {name!r} "
            "(i<index>-b<benchmark>-s<search-service>-r<rerank-service>, from the manifest)"
        )
    return None


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--name":
        name, why = run_name(json.load(open(sys.argv[2], encoding="utf-8")))
        if name is None:
            print(f"ERROR: {why}", file=sys.stderr)
            return 1
        print(name)
        return 0
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    manifest = json.load(open(sys.argv[1], encoding="utf-8"))
    why = check(manifest, sys.argv[2])
    if why:
        print(f"ERROR: {why}", file=sys.stderr)
        return 1
    print(f"publishing {sys.argv[2]} -- what these rows measured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
