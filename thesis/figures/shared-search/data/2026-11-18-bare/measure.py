"""Does BioLORD prefer SNOMED CT concepts in a shared ICD-10-GM + SNOMED CT search?

One-off measurement (thesis Ch. 6, sec. "One Model across Coding Systems", RQ3).
Two modes against the same local search-service, everything else as the benchmark
sends it (retrieval-benchmark eval/runner.py evaluate_search_service_many):

  filtered  systems = the dataset's own system (what the benchmark does)
  shared    systems = [ICD-10-GM, SNOMED CT] for every query

Queries: the benchmark's own 5,000 seeded queries per split (runner._load_beir,
random.Random(0)). Request: limit 100, languages de (not sent, as the benchmark),
vector_mode named, leave_one_out exactly as the runner builds it. Relevance: the
dataset's own-system qrels, unchanged. Metrics per query by pytrec_eval, as
BEIR's EvaluateRetrieval computes them.

Run from the retrieval-benchmark checkout (its environment has beir and pytrec_eval):

    cd code/benchmark
    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/measure.py

Writes per-query.jsonl, summary.json, results.md and examples.md beside itself.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pytrec_eval
import requests

from retrieval_benchmark.eval.runner import DATASET_CODE_SYSTEMS, _load_beir

HERE = Path(__file__).resolve().parent
ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"
SCT = "http://snomed.info/sct"
SPLITS = [("icd10gm-de", "lookup"), ("snomed-de", "synonym")]
RETRIEVERS = ["bm25_word", "bm25_3gram_wb", "e5_large_bare_exact", "arctic_bare_exact",
              "biolord_bare_exact"]
CONTROLS = ["arctic_bare_exact", "e5_large_bare_exact", "bm25_3gram_wb"]
MODES = {"filtered": None, "shared": [ICD, SCT]}
SAMPLE, LIMIT, BATCH = 5000, 100, 256
BOOTSTRAP, SEED = 1000, 0
SHORT = {ICD: "ICD-10-GM", SCT: "SNOMED CT"}


def own_codes(queries, qrels, corpus, qid):
    """runner.own_codes: the relevant codes whose title is not the query itself."""
    text = queries[qid].strip().lower()
    return sorted(code for code, rel in (qrels.get(qid) or {}).items()
                  if rel > 0 and ((corpus.get(code) or {}).get("title") or "").strip().lower() != text)


def search(base, queries, qrels, corpus, qids, systems):
    """{retriever: {qid: [(code, system, score, display), ...]}} in the service's order."""
    out = {r: {} for r in RETRIEVERS}
    s = requests.Session()
    for i in range(0, len(qids), BATCH):
        chunk = qids[i:i + BATCH]
        body = {"queries": [queries[q] for q in chunk], "retrievers": RETRIEVERS, "limit": LIMIT,
                "vector_mode": "named", "systems": systems,
                "leave_one_out": [own_codes(queries, qrels, corpus, q) for q in chunk]}
        resp = s.post(f"{base}/api/v1/search", json=body, timeout=1800)
        resp.raise_for_status()
        entries = resp.json()["results"]
        assert len(entries) == len(chunk)
        for qid, entry in zip(chunk, entries):
            assert not entry.get("error"), entry["error"]
            for r in entry["retrievers"]:
                assert not r.get("error"), (r["id"], r["error"])
                out[r["id"]][qid] = [(m["code"], m["system"], float(m["score"]), m.get("display") or "")
                                     for m in r.get("matches") or [] if m.get("code")]
    return out


def ranked(matches):
    """The runner's results dict (code -> best score), ranked as first_relevant_ranks ranks it."""
    best, system, display = {}, {}, {}
    for code, sysurl, score, disp in matches:
        if score > best.get(code, float("-inf")):
            best[code], system[code], display[code] = score, sysurl, disp
    order = sorted(best.items(), key=lambda x: x[1], reverse=True)  # stable: service order on ties
    return best, [(c, system[c], display[c]) for c, _ in order]


def per_query_rows(split_key, mode, raw, qrels):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "recall.100"})
    rows = []
    for retriever in RETRIEVERS:
        results, orders = {}, {}
        for qid, matches in raw[retriever].items():
            results[qid], orders[qid] = ranked(matches)
        scores = evaluator.evaluate(results)
        for qid in sorted(qrels):
            gold = {d for d, r in qrels[qid].items() if r > 0}
            order = orders.get(qid, [])
            rank = next((i + 1 for i, (c, _, _) in enumerate(order) if c in gold), None)
            m = scores.get(qid, {})
            rows.append({"dataset": split_key[0], "split": split_key[1], "qid": qid,
                         "retriever": retriever, "mode": mode, "rank": rank,
                         "ndcg@10": m.get("ndcg_cut_10", 0.0), "recall@10": m.get("recall_10", 0.0),
                         "recall@100": m.get("recall_100", 0.0),
                         "hits@10": 1.0 if rank is not None and rank <= 10 else 0.0,
                         "top10_systems": [SHORT.get(s, s) for _, s, _ in order[:10]],
                         "top10": [[c, SHORT.get(s, s), d] for c, s, d in order[:10]]})
    return rows


def sanity(split_key, rows):
    """The filtered mode against this morning's local run (same stack, same machine)."""
    local = HERE.parent / "local" / "results"
    ref_ranks = {r["system"]: r["ranks"] for r in map(json.loads, open(local / "per-query.jsonl"))
                 if (r["dataset"], r["split"]) == split_key}
    ref_rows = {r["system"]: r for r in map(json.loads, open(local / "results.jsonl"))
                if (r["dataset"], r["split"]) == split_key}
    out = {}
    for retriever in RETRIEVERS:
        mine = {r["qid"]: r["rank"] for r in rows if r["retriever"] == retriever}
        ref = ref_ranks[retriever]
        same_ids = set(mine) == set(ref)
        differ = [q for q in mine if mine[q] != ref.get(q)]
        nd = statistics.fmean(r["ndcg@10"] for r in rows if r["retriever"] == retriever)
        r100 = statistics.fmean(r["recall@100"] for r in rows if r["retriever"] == retriever)
        out[retriever] = {"same_query_ids": same_ids, "ranks_differ": len(differ),
                          "ndcg@10": round(nd, 4), "ndcg@10_local": ref_rows[retriever]["ndcg@10"],
                          "recall@100": round(r100, 4), "recall@100_local": ref_rows[retriever]["recall@100"]}
    return out


def analyse(split_key, rows):
    own = SHORT[DATASET_CODE_SYSTEMS[split_key[0]]]
    by = {(r["retriever"], r["mode"]): {x["qid"]: x for x in rows
                                         if x["retriever"] == r["retriever"] and x["mode"] == r["mode"]}
          for r in rows}
    qids = sorted(by[(RETRIEVERS[0], "filtered")])
    n = len(qids)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP, n))  # one set of resamples for every comparison
    metrics = ["ndcg@10", "recall@10", "recall@100", "hits@10"]

    def ci(v):  # v: per-query values (paired differences)
        boot = v[idx].mean(axis=1)
        return [float(v.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    deltas, table = {}, {}
    for r in RETRIEVERS:
        f, s = by[(r, "filtered")], by[(r, "shared")]
        table[r] = {}
        for m in metrics:
            fv = np.array([f[q][m] for q in qids])
            sv = np.array([s[q][m] for q in qids])
            deltas[(r, m)] = sv - fv
            table[r][m] = {"filtered": float(fv.mean()), "shared": float(sv.mean()), "delta": ci(sv - fv)}
        # intrusion: share of the shared top-10 slots taken by the other system
        table[r]["intrusion@10"] = statistics.fmean(
            sum(1 for x in s[q]["top10_systems"] if x != own) / 10 for q in qids)
        # rank shift: queries whose code is in the filtered top 10
        inside = [q for q in qids if f[q]["rank"] is not None and f[q]["rank"] <= 10]
        out = [q for q in inside if s[q]["rank"] is None or s[q]["rank"] > 10]
        table[r]["rank_shift"] = {
            "in_filtered_top10": len(inside),
            "dropped_out_of_top10": len(out),
            "share_dropped": len(out) / len(inside) if inside else 0.0,
            # not found within 100 counts as rank 101
            "median_rank_change": statistics.median(((s[q]["rank"] or 101) - f[q]["rank"]) for q in inside),
            "mean_rank_change": statistics.fmean(((s[q]["rank"] or 101) - f[q]["rank"]) for q in inside),
        }
    dod = {c: {m: ci(deltas[("biolord_bare_exact", m)] - deltas[(c, m)]) for m in metrics}
           for c in CONTROLS}
    return {"own_system": own, "queries": n, "table": table, "biolord_minus_control": dod}


def examples(rows, corpus, queries, qrels, k=8):
    """ICD-10-GM queries where shared mode pushed BioLORD's correct code out of the top 10."""
    f = {r["qid"]: r for r in rows if r["retriever"] == "biolord_bare_exact" and r["mode"] == "filtered"
         and r["dataset"] == "icd10gm-de"}
    s = {r["qid"]: r for r in rows if r["retriever"] == "biolord_bare_exact" and r["mode"] == "shared"
         and r["dataset"] == "icd10gm-de"}
    picked = [q for q in sorted(f) if f[q]["rank"] is not None and f[q]["rank"] <= 3
              and (s[q]["rank"] is None or s[q]["rank"] > 10)]
    out = []
    for q in picked[:k]:
        gold = [d for d, r in qrels[q].items() if r > 0]
        out.append({"qid": q, "query": queries[q],
                    "gold": [[g, (corpus.get(g) or {}).get("title", "")] for g in gold],
                    "filtered_rank": f[q]["rank"], "shared_rank": s[q]["rank"],
                    "shared_top10": s[q]["top10"]})
    return out, len(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--datasets-dir", default=str(Path.home() / "dev-stack/datasets/2026.11.04-fb2b29a1"))
    a = ap.parse_args()

    index = requests.get(f"{a.base_url}/api/v1/index", timeout=30).json()
    sizes = {SHORT[s["system"]]: s["languages"].get("de") for s in index["systems"] if s["system"] in SHORT}
    rows, summary, ex_all = [], {"index": {k: index.get(k) for k in ("core_lib", "builder", "build_timestamp")},
                                 "german_documents": sizes, "splits": {}}, {}
    for split_key in SPLITS:
        name, split = split_key
        corpus, queries, qrels = _load_beir(f"{a.datasets_dir}/{name}", split, SAMPLE)
        qids = sorted(queries)
        split_rows = []
        for mode, systems in MODES.items():
            t = time.time()
            raw = search(a.base_url, queries, qrels, corpus, qids, systems or [DATASET_CODE_SYSTEMS[name]])
            split_rows += per_query_rows(split_key, mode, raw, qrels)
            print(f"{name}/{split} {mode}: {len(qids)} queries x {len(RETRIEVERS)} retrievers, "
                  f"{time.time() - t:.0f} s", flush=True)
        key = f"{name}/{split}"
        summary["splits"][key] = {
            "sanity": sanity(split_key, [r for r in split_rows if r["mode"] == "filtered"]),
            **analyse(split_key, split_rows)}
        if name == "icd10gm-de":
            ex_all["examples"], ex_all["count"] = examples(split_rows, corpus, queries, qrels)
        rows += split_rows
    with open(HERE / "per-query.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["examples"] = ex_all
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("wrote per-query.jsonl, summary.json")


if __name__ == "__main__":
    main()
