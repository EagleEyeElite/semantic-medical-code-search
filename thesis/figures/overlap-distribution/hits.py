"""Hits@10 per overlap bin for the reported run -> data/hits-by-overlap.json.

Joins the run's per-query.jsonl (first relevant rank per query and retriever; null =
not in the top 100) with the per-query overlap the benchmark wrote next to each
dataset (`<dataset>/lexical-overlap/<core-lib commit>.jsonl`), on the thesis axis
bm25_3gram_wb_w, binned exactly like fine.py (exactly 0, exactly 1, 20 bins of 0.05).
A hit is a first relevant rank <= 10. It records the run id, the sha256 of the
per-query.jsonl and of every sidecar; plot_hits.py checks the sidecar sha256s against
data/overlap-fine.json, so both figures rest on the same overlap files.

Reported run (Ch. 5/6): idbbaef96-b39b15768-sc23592c6-r6301c102 (v0.2.11 pins, on prod since
2026-11-18), generic package of semantic-search/model-quality/retrieval-benchmark (project 13207);
sidecars of datasets 2026.11.04-fb2b29a1 for core-lib ace26cc9 (byte-identical to a7f3b7ec's, the
index's, and to 72bcd8bd's). Dense systems = the console's pipelines (e5 label + instruction, Arctic bare + query:). Pure standard library, so
it runs on the dev machine where the sidecars are (2026-11-05):

    # per-query.jsonl = the run's per-query file (published with the run, not in this repository)
    python3 overlap-distribution/hits.py <datasets dir> <per-query.jsonl> <run> \
        > overlap-distribution/data/hits-by-overlap.json
"""

import hashlib
import json
import math
import sys
from pathlib import Path

AXIS = "bm25_3gram_wb_w"
# The index of the reported run has core-lib a7f3b7ec; its sidecars are byte-identical to
# ace26cc9's (cmp on the dev machine, 2026-11-21, all 16 datasets), and plot.py's committed overlap data
# is ace26cc9's, so the join reads those.
CORE_LIB = "ace26cc9e4fd3233827fa9d16006a1234ff95faa"
BINS = 20
SYSTEMS = ["bm25_word", "bm25_3gram_wb", "biolord_bare_exact", "arctic_bare_exact~arctic_query",
           "e5_large_label_exact~e5_instruct"]


def bin_key(v):
    if v == 0:
        return "zero"
    if v == 1:
        return "one"
    return str(min(int(math.floor(round(v * BINS, 9))), BINS - 1))


def main(root, per_query, run):
    pq = Path(per_query).read_bytes()
    out = {"run": run, "per_query_sha256": hashlib.sha256(pq).hexdigest(), "axis": AXIS,
           "core_lib": CORE_LIB, "bins": BINS, "sidecar_sha256": {}, "hits": {}}
    overlap = {}
    for f in sorted(Path(root).glob(f"*/lexical-overlap/{CORE_LIB}.jsonl")):
        raw = f.read_bytes()
        name = f.parts[-3]
        out["sidecar_sha256"][name] = hashlib.sha256(raw).hexdigest()
        for line in raw.decode().splitlines():
            r = json.loads(line)
            overlap[name, r["_id"]] = r[AXIS]
    for line in pq.decode().splitlines():
        r = json.loads(line)
        if r["system"] not in SYSTEMS:
            continue
        acc = {}
        for qid, rank in r["ranks"].items():
            n_h = acc.setdefault(bin_key(overlap[r["dataset"], qid]), [0, 0])
            n_h[0] += 1
            n_h[1] += rank is not None and rank <= 10
        out["hits"].setdefault(f"{r['dataset']}/{r['split']}", {})[r["system"]] = acc
    assert len(out["hits"]) == 20 and all(len(v) == len(SYSTEMS) for v in out["hits"].values())
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
