"""Level-independent comparison, from per-query.jsonl (measure.py): relative nDCG@10 drop
(shared/filtered - 1) and the share of queries whose code was in the filtered top 10 but
drops out of it shared; BioLORD minus each control, 95 % paired bootstrap CI (1,000
resamples of the query ids, seed 0, the same resamples for every retriever).

    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/conditional.py   (from retrieval-benchmark; writes conditional.json, appends to results.md)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = ["bm25_word", "bm25_3gram_wb", "e5_large_bare_exact", "arctic_bare_exact", "biolord_bare_exact"]
LABEL = dict(zip(R, ["BM25 words", "BM25 3-grams", "e5-large-instruct", "Arctic Embed L v2.0", "BioLORD-2023-M"]))
CONTROLS = ["arctic_bare_exact", "e5_large_bare_exact", "bm25_3gram_wb"]
rows = [json.loads(l) for l in open(HERE / "per-query.jsonl")]
out, md = {}, ["\n## Level-independent comparison (conditional.py)\n",
               "BioLORD starts far higher, so it has more to lose in absolute terms. These two measures do not "
               "depend on the starting level: the relative nDCG@10 drop (shared / filtered - 1) and, of the "
               "queries whose code is in the filtered top 10, the share that drops out of it in the shared "
               "search. 95 % paired bootstrap CI (1,000 resamples, seed 0).\n"]
for split in sorted({(r["dataset"], r["split"]) for r in rows}):
    sub = [r for r in rows if (r["dataset"], r["split"]) == split]
    qids = sorted({r["qid"] for r in sub})
    pos = {q: i for i, q in enumerate(qids)}
    n = len(qids)
    get = {}
    for r in sub:
        get.setdefault((r["retriever"], r["mode"]), [None] * n)[pos[r["qid"]]] = r
    idx = np.random.default_rng(0).integers(0, n, size=(1000, n))
    rel, drop = {}, {}
    for ret in R:
        f = np.array([x["ndcg@10"] for x in get[(ret, "filtered")]])
        s = np.array([x["ndcg@10"] for x in get[(ret, "shared")]])
        rel[ret] = (s[idx].mean(1) / f[idx].mean(1) - 1, s.mean() / f.mean() - 1)
        inside = np.array([x["rank"] is not None and x["rank"] <= 10 for x in get[(ret, "filtered")]])
        out_ = np.array([y["rank"] is None or y["rank"] > 10 for y in get[(ret, "shared")]]) & inside
        drop[ret] = (out_[idx].sum(1) / inside[idx].sum(1), out_.sum() / inside.sum())
    ci = lambda b, p: [float(p), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    key = f"{split[0]}/{split[1]}"
    out[key] = {"relative_ndcg10_drop": {r: ci(*rel[r]) for r in R},
                "share_dropped_out_of_top10": {r: ci(*drop[r]) for r in R},
                "biolord_minus_control": {c: {
                    "relative_ndcg10_drop": ci(rel["biolord_bare_exact"][0] - rel[c][0],
                                               rel["biolord_bare_exact"][1] - rel[c][1]),
                    "share_dropped_out_of_top10": ci(drop["biolord_bare_exact"][0] - drop[c][0],
                                                     drop["biolord_bare_exact"][1] - drop[c][1])}
                    for c in CONTROLS}}
    p = lambda v: f"{v[0]:+.1%} [{v[1]:+.1%}, {v[2]:+.1%}]"
    md += [f"\n### {key}\n", "| retriever | relative nDCG@10 drop | dropped out of the top 10 |", "|---|---|---|"]
    md += [f"| {LABEL[r]} | {p(out[key]['relative_ndcg10_drop'][r])} | "
           f"{p(out[key]['share_dropped_out_of_top10'][r])} |" for r in R]
    md += ["", "BioLORD minus control (negative relative drop / positive drop-out share = BioLORD loses more):", "",
           "| control | relative nDCG@10 drop | dropped out of the top 10 |", "|---|---|---|"]
    md += [f"| {LABEL[c]} | {p(v['relative_ndcg10_drop'])} | {p(v['share_dropped_out_of_top10'])} |"
           for c, v in out[key]["biolord_minus_control"].items()]
(HERE / "conditional.json").write_text(json.dumps(out, indent=1))
text = (HERE / "results.md").read_text().split("\n## Level-independent comparison")[0]
(HERE / "results.md").write_text(text + "\n".join(md) + "\n")
print("\n".join(md))
