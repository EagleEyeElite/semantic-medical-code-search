"""Refuse a run whose ANN control is outside the tolerance -- before it is published.

    uv run python scripts/check-ann-control.py results/results.jsonl \\
        [--manifest results/manifest.json] [--tolerance 0.01]

Reads the rows a sweep wrote and compares every ANN retriever that was measured
beside its ``_exact`` twin (retrieval_benchmark.eval.ann_control). Exit 0 when
every pair is within the tolerance; 1 when one is not, or when a pair the sweep
was asked for (the manifest's ``run.ann_control``) is missing.

Runs twice in CI: at the end of benchmark-slurm, so a failed control fails the
job that measured it, and at the start of publish, so nothing the sweep did
not vouch for reaches the package registry. The check is pure and takes a
second; running it twice costs nothing and means the publish job cannot be
talked into uploading a run by re-running it alone.

The tolerance defaults to the module's; ``--tolerance`` overrides it, and the
manifest's own record (``ann_control.tolerance``, what the sweep was run with)
is used when a manifest is given and no override is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retrieval_benchmark.eval import ann_control


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results.jsonl from sweep.py")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="manifest.json from the same sweep: names the pairs the run was "
                         "asked for, so a control that did not run is a failure and not "
                         "an absence.")
    ap.add_argument("--tolerance", type=float, default=None,
                    help=f"Largest |ann - exact| allowed on any metric "
                         f"(default: the manifest's, else {ann_control.DEFAULT_TOLERANCE}).")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()
            if line.strip()]

    expected = None
    tolerance = args.tolerance
    if args.manifest and args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        asked = (manifest.get("run") or {}).get("ann_control") or {}
        if asked.get("retrievers"):
            expected = {r: list(asked.get("datasets") or []) for r in asked["retrievers"]}
        recorded = (manifest.get("ann_control") or {}).get("tolerance")
        if tolerance is None and recorded is not None:
            tolerance = float(recorded)
    if tolerance is None:
        tolerance = ann_control.DEFAULT_TOLERANCE

    record = ann_control.check(rows, tolerance=tolerance, expected=expected)
    print(ann_control.explain(record), flush=True)
    if not record["ok"]:
        print("\nThe graph is not answering what the exhaustive scan answers on the control "
              "pair, so this run does not describe a working ANN retriever and must not be "
              "published as one. Look at the search-service's beam (ssb.ann-min-k, "
              "ssb.ann-beam-factor), at the index's HNSW parameters, and at "
              "SearchService.effectiveMode before re-running.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
