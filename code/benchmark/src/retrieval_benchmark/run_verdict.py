"""Whether a run is fit to be published -- decided once, here, and recorded.

    python -m retrieval_benchmark.run_verdict <manifest.json> [--write <out.json>] [--anyway]

A published run is something the next person compares against, so a run that
does not describe retrieval is refused before it is published
(the publish step). The verdict is also WRITTEN INTO the published
manifest, as `verdict`:

    {"ok": true|false, "problems": [...], "published_anyway": bool,
     "checked_by": "retrieval-benchmark run_verdict"}

so whoever reads a run (the deployment's preflight and resolve-run) reads this
verdict instead of deriving it again from the manifest's fields.

What makes a run unfit, each a reason of its own:

  - measured from a dirty tree: not reproducible from any commit
  - measured through an OpenShift route (--allow-ingress): the numbers
    describe the route's 120 s timeout and a one-CPU pod, not retrieval
  - an index-compatibility check overridden, or failed, for a dataset
  - a service-backed run whose ANN control failed, or that records none
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CHECKED_BY = "retrieval-benchmark run_verdict"


def problems(m: dict) -> list[str]:
    out: list[str] = []
    bench = m.get("benchmark") or {}
    if bench.get("dirty"):
        out.append("the benchmark tree was dirty: " + ", ".join(bench.get("dirty_files") or ["?"]))
    if (m.get("run") or {}).get("through_ingress"):
        out.append(
            "measured through an OpenShift route (--allow-ingress): the numbers "
            "describe the route's 120 s timeout and a one-CPU pod, not retrieval"
        )
    for name, compat in sorted((m.get("compatibility") or {}).items()):
        if compat.get("overridden"):
            out.append(f"{name}: index compatibility was overridden")
        elif not compat.get("compatible", True):
            out.append(f"{name}: incompatible with the index it was measured against")
    # The graph measured beside the scan on the control pair
    # (retrieval_benchmark.eval.ann_control). A service-backed run that says
    # the graph is not answering what the scan answers is not a description
    # of the deployment, and one without a verdict was swept before the
    # control existed.
    control = m.get("ann_control")
    if m.get("execution") == "search-service":
        if control is None:
            out.append("no ANN control recorded (sweep.py before 2026-09-22?)")
        elif not control.get("ok"):
            failed = [f"{p['dataset']}/{p['split']} {p['ann']}" for p in control.get("pairs") or []
                      if p.get("control", True) and not p.get("ok")]
            missing = [f"{x['dataset']} {x['ann']}" for x in control.get("missing") or []]
            out.append(
                "the ANN control failed (tolerance " + str(control.get("tolerance")) + "): "
                + "; ".join(["outside: " + ", ".join(failed)] * bool(failed)
                            + ["not measured: " + ", ".join(missing)] * bool(missing))
            )
    return out


def verdict(m: dict, *, published_anyway: bool = False) -> dict:
    found = problems(m)
    return {
        "ok": not found,
        "problems": found,
        "published_anyway": bool(published_anyway and found),
        "checked_by": CHECKED_BY,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--write", type=Path, help="write the manifest with its verdict here")
    ap.add_argument("--anyway", action="store_true", help="record that it is published despite problems")
    a = ap.parse_args(argv)

    m = json.loads(a.manifest.read_text())
    v = verdict(m, published_anyway=a.anyway)
    if a.write:
        a.write.write_text(json.dumps({**m, "verdict": v}, indent=2) + "\n")
    if v["problems"]:
        print("not fit to publish:", file=sys.stderr)
        for p in v["problems"]:
            print("  -", p, file=sys.stderr)
        if not a.anyway:
            print("\nA published run is something the next person compares against. "
                  "Set PUBLISH_ANYWAY=1 to override (it is recorded in the run).", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
