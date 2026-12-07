#!/usr/bin/env python3
"""Time the Lucene phase on its own, against CSVs a previous build left behind.

The index phase is the second-largest block in a CI build -- profiled at 19
minutes of an 88 minute job, at 1.1 cores of the 32 allocated -- and every knob
that could speed it up also moves the segment layout, which LuceneConfig
documents as worth ~3.3 points of approximate recall. So it needs to be
measurable without paying an hour of embedding first.

    scripts/bench-lucene.py --csv-dir /tmp/python-embedded-csv \\
        --commit-interval 1000 --parallelism 32

Reports wall time, the number of segments the writer left, and the index size,
which is what a change to the buffer or the commit interval actually moves.
Recall is NOT measured here: that needs the retrieval benchmark against a
served index, and a build-time number on its own must not be read as a verdict.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="/tmp/python-embedded-csv")
    ap.add_argument("--index-dir", default="/tmp/bench-lucene-index")
    ap.add_argument("--commit-interval", type=int, default=1000)
    ap.add_argument("--parallelism", type=int, default=None)
    ap.add_argument("--ram-buffer-mb", type=float, default=None)
    ap.add_argument("--indexing-mode", choices=("ordered", "parallel"), default=None,
                    help="ordered (default) feeds the writer in encounter order; parallel "
                         "lets documents reach it concurrently. See "
                         "LuceneIndexer.parallelWrites() -- it changes document ids and "
                         "therefore segment layout, so pair it with ann-recall.py.")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()

    root = Path(a.root or __file__).resolve()
    root = root if root.is_dir() else root.parent.parent
    csv_dir = Path(a.csv_dir)
    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"no CSVs in {csv_dir}; run a build first (it leaves them there)")
    rows = sum(1 for _ in open(csvs[0])) - 1
    print(f"{len(csvs)} CSVs, {sum(f.stat().st_size for f in csvs)/2**30:.1f} GB")

    # A fresh directory every time: IndexBuilder skips a directory that already
    # holds documents, so reusing one silently measures nothing.
    index_dir = Path(a.index_dir)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)

    import jpype
    import jpype.imports

    parallelism = a.parallelism or len(os.sched_getaffinity(0))
    opts = [f"-Dssb.indexing-parallelism={parallelism}",
            f"-Dssb.commit-interval={a.commit_interval}",
            "--add-modules=jdk.incubator.vector",
            "--enable-native-access=ALL-UNNAMED"]
    if a.ram_buffer_mb:
        opts.append(f"-Dssb.ram-buffer-mb={a.ram_buffer_mb}")
    if a.indexing_mode:
        opts.append(f"-Dssb.indexing-mode={a.indexing_mode}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_lucene_cp import classpath as _cp
    classpath = _cp(root / "indexer")
    jpype.startJVM(f"-Djava.class.path={classpath}", *opts, convertStrings=False)
    IndexBuilder = jpype.JClass("de.conradklaus.semanticsearch.IndexBuilder")

    t = time.time()
    IndexBuilder.buildLuceneIndexIfNeeded(str(index_dir), str(csv_dir))
    dt = time.time() - t

    files = list((index_dir / "index").glob("*"))
    segs = len([f for f in files if f.suffix in (".si", ".cfs")])
    size = sum(f.stat().st_size for f in files) / 2**30
    print(json.dumps({
        "seconds": round(dt, 1), "minutes": round(dt / 60, 2),
        "commit_interval": a.commit_interval, "parallelism": parallelism,
        "indexing_mode": a.indexing_mode or "ordered",
        "ram_buffer_mb": a.ram_buffer_mb,
        "segments": segs, "index_gb": round(size, 2), "files": len(files),
    }, indent=2))


if __name__ == "__main__":
    main()
