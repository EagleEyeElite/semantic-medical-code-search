#!/usr/bin/env python3
"""Approximate-search recall of a built index, against exhaustive truth.

Two settings in this build move segment layout, and segment layout is what
decides how good approximate search is: the writer's RAM buffer (LuceneConfig
puts it at ~3.3 points of recall@10 between 16 MB and 1024 MB) and whether
documents may reach the writer concurrently (ssb.indexing-mode). Both are
therefore retrieval-quality decisions, and neither can be settled by a build-time
number. This is the measurement that settles them.

    scripts/ann-recall.py --index /tmp/lucene-index/index \\
        --csv-dir /tmp/python-embedded-csv --field embedding.<model>.<variant> \\
        --queries 2000

Truth is an exhaustive scan of the same vectors, in numpy -- so this measures the
index's approximation error against itself, not against a different index. Two
indexes are comparable only when built from the same CSVs.
"""
import argparse, base64, gzip, io, json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def decode(s):
    return np.load(io.BytesIO(gzip.decompress(base64.b64decode(s))))


def load_vectors(csv_dir, field, limit=None):
    """Every vector of one field, in the order the indexer added the documents.

    Read straight from the embedded CSVs rather than out of the index: those are
    the input both indexes were built from, so the same array is truth for both.
    """
    from lucene_index_builder.main import read_designations

    mats, ids = [], []
    for csv in sorted(Path(csv_dir).glob("*.csv")):
        df = read_designations(csv)
        if field not in df.columns:
            raise SystemExit(f"{csv.name} has no column {field!r}; "
                             f"available: {[c for c in df.columns if c.startswith('embedding')]}")
        df = df.dropna(subset=[field])
        with ThreadPoolExecutor(max_workers=8) as ex:
            mats.append(np.stack(list(ex.map(decode, df[field].tolist()))))
        # The key has to include the display string. There is one document per
        # DESIGNATION, so a concept with several of them contributes several
        # documents that share a url and a code -- 25.8% of rows on the real
        # corpus. Keying on (url, code) alone collapses them, and then a correct
        # hit maps to the wrong row and reads as a miss: it put recall@1 at 0.58
        # for queries that were themselves indexed documents. With the display
        # included the key is unique for every row.
        # Index side: ConceptField.URL / CODE / TEXT_RAW; CSV side: resourceUrl,
        # conceptCode, conceptDisplay.
        ids.extend(f"{a}\x00{b}\x00{c}" for a, b, c
                   in zip(df["resourceUrl"], df["conceptCode"], df["conceptDisplay"]))
        print(f"  {csv.name}: {len(df)} vectors", flush=True)
        if limit and sum(m.shape[0] for m in mats) >= limit:
            break
    return np.concatenate(mats, axis=0).astype(np.float32), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--csv-dir", default="/tmp/python-embedded-csv")
    ap.add_argument("--field", required=True)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=None)
    a = ap.parse_args()

    print("loading vectors ...", flush=True)
    vecs, ids = load_vectors(a.csv_dir, a.field)
    n, dim = vecs.shape
    print(f"{n} vectors, {dim} dimensions", flush=True)

    rng = random.Random(a.seed)
    qidx = rng.sample(range(n), min(a.queries, n))
    q = vecs[qidx]

    # Exhaustive truth. Cosine, matching how the index scores this field.
    print("exhaustive scan ...", flush=True)
    t = time.time()
    unit = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
    uq = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    # Tie-tolerant truth: every document within TIE of the k-th best score, not
    # just an arbitrary k of them. Terminology corpora are full of near-identical
    # strings -- "Akutes Ulcus duodeni ohne Blutung und ohne Perforation" against
    # "... ohne Blutung, ohne Perforation und ohne Obstruktion" -- and in float32
    # which of two 0.99999 neighbours comes first is noise. Scoring against one
    # arbitrary winner charges the index for picking the other: it read as
    # recall@1 = 0.74 for queries that were themselves indexed documents and
    # that the index returned at score 1.000000.
    TIE = 1e-5
    truth = []
    for i in range(0, len(uq), 256):
        sims = uq[i:i + 256] @ unit.T
        part = np.argpartition(-sims, a.k, axis=1)[:, :a.k]
        kth = np.take_along_axis(sims, part, axis=1).min(axis=1)
        for r in range(sims.shape[0]):
            truth.append(set(np.flatnonzero(sims[r] >= kth[r] - TIE).tolist()))
    print(f"  {time.time() - t:.1f}s", flush=True)

    root = Path(a.root) if a.root else Path(__file__).resolve().parent.parent
    import jpype, jpype.imports
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_lucene_cp import classpath          # noqa: E402  (sibling helper)

    if not jpype.isJVMStarted():
        jpype.startJVM(f"-Djava.class.path={classpath(root / 'indexer')}",
                       "--add-modules=jdk.incubator.vector",
                       "--enable-native-access=ALL-UNNAMED", convertStrings=False)
    FSDirectory = jpype.JClass("org.apache.lucene.store.FSDirectory")
    DirectoryReader = jpype.JClass("org.apache.lucene.index.DirectoryReader")
    IndexSearcher = jpype.JClass("org.apache.lucene.search.IndexSearcher")
    KnnQuery = jpype.JClass("org.apache.lucene.search.KnnFloatVectorQuery")
    Paths = jpype.JClass("java.nio.file.Paths")

    reader = DirectoryReader.open(FSDirectory.open(Paths.get(str(a.index))))
    searcher = IndexSearcher(reader)
    print(f"index: {reader.numDocs()} documents, {reader.leaves().size()} segments", flush=True)

    # Map lucene docid -> our row, via the stored key, so the comparison does not
    # assume the index kept input order (which is exactly what parallel writes
    # change).
    key_to_row = {k: i for i, k in enumerate(ids)}
    if len(key_to_row) != len(ids):
        raise SystemExit(
            f"{len(ids) - len(key_to_row)} duplicate keys: the mapping would "
            "collapse distinct documents and every recall number would be wrong")
    hits_total = 0
    unmapped = 0
    t = time.time()
    for row, want in zip(qidx, truth):
        vec = jpype.JArray(jpype.JFloat)(vecs[row].tolist())
        td = searcher.search(KnnQuery(a.field, vec, a.k), a.k)
        got = set()
        for sd in td.scoreDocs:
            d = searcher.storedFields().document(sd.doc)
            key = f"{d.get('url')}\x00{d.get('code')}\x00{d.get('text_raw')}"
            hit = key_to_row.get(key)
            if hit is None:
                unmapped += 1          # a document the CSVs no longer describe
            else:
                got.add(hit)
        # Capped at k: a query with 30 tied documents cannot score 3.0.
        hits_total += min(a.k, len(got & want))
    recall = hits_total / (len(qidx) * a.k)
    print(json.dumps({
        "index": str(a.index), "field": a.field, "documents": int(reader.numDocs()),
        "segments": int(reader.leaves().size()), "queries": len(qidx), "k": a.k,
        f"recall@{a.k}": round(recall, 4),
        # A returned document the CSVs do not describe. Non-zero means the index
        # and the vectors being compared against it are not the same population,
        # and the recall number above is measuring that rather than the graph.
        "unmapped_hits": unmapped,
        "query_ms_mean": round((time.time() - t) * 1000 / len(qidx), 3),
    }, indent=2))


if __name__ == "__main__":
    main()
