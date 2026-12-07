"""Bin the per-query lexical overlap into 0.05-wide bins -> data/overlap-fine.json.

The benchmark writes one overlap value per query next to each dataset
(`<dataset>/lexical-overlap/<core-lib commit>.jsonl`, about 150 MB for all of them).
That is too big to commit here, so this script reduces it to counts: per dataset and
split, the queries at exactly 0, at exactly 1, and in 20 bins of 0.05 in between,
on the axis the thesis uses (bm25_3gram_wb_w) and, for the words-vs-3-grams figure of
Ch. 5, on the IDF-weighted whole-word axis (bm25_word_w). It records the sha256 of every file it
read; plot.py refuses the counts unless that sha256 is the one in the dataset's
`data/<name>.lexical-overlap.json` and they add up to its coarse histogram.

Pure standard library, so it runs wherever the built datasets are (made 2026-11-05):

    python3 overlap-distribution/fine.py <built datasets dir> > overlap-distribution/data/overlap-fine.json
"""

import hashlib
import json
import math
import sys
from pathlib import Path

AXES = ["bm25_3gram_wb_w", "bm25_word_w"]
CORE_LIB = "ace26cc9e4fd3233827fa9d16006a1234ff95faa"
BINS = 20  # width 0.05


def bin_of(v):
    # v is stored rounded to 4 decimals; round before flooring so that e.g. 0.15 lands in
    # [0.15, 0.20) and not in [0.10, 0.15) through 0.15 * 20 = 2.9999...
    return min(int(math.floor(round(v * BINS, 9))), BINS - 1)


def main(root):
    out = {"axes": AXES, "core_lib": CORE_LIB, "bins": BINS, "datasets": {}}
    for f in sorted(Path(root).glob(f"*/lexical-overlap/{CORE_LIB}.jsonl")):
        raw = f.read_bytes()
        axes = {axis: {} for axis in AXES}
        for line in raw.decode().splitlines():
            r = json.loads(line)
            for axis, splits in axes.items():
                s = splits.setdefault(r["split"], {"n": 0, "zero": 0, "one": 0, "bins": [0] * BINS})
                v = r[axis]
                s["n"] += 1
                if v == 0:
                    s["zero"] += 1
                elif v == 1:
                    s["one"] += 1
                else:
                    s["bins"][bin_of(v)] += 1
        out["datasets"][f.parts[-3]] = {"file_sha256": hashlib.sha256(raw).hexdigest(),
                                        "axes": axes}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
