"""Dot plot: the five retrievers per measured split (Ch. 6, the zero-shot comparison).

The thesis version of the website chart "German medical terminology retrieval -- 5
retrievers, 7 terminologies", with all 20 measured splits in one figure (German,
English and cross-lingual), grouped by terminology in the order of tab:datasets.
Per split one row: a thin bar from the worst to the best retriever and one marker per
retriever; the best score is written at the right end of the row.

Drawn by our own SVG renderer (src/svg_figure: thesis font as real text), then
converted to PDF (src/svg_to_pdf). Reads only the committed ../results/results.jsonl of the
reported run and refuses it unless its sha256 is the one in data/SOURCE.json.

Run (in the thesis dev shell, for the font):
    direnv exec <thesis repo> uv run python model-comparison/plot.py [variant ...]
"""

import hashlib
import json
import sys
from pathlib import Path

from retrievers import RETRIEVERS
from svg_figure import TEXTWIDTH_PT, Svg, text_width

HERE = Path(__file__).parent
DATA = HERE.parent / "results"
from thesis_style import BAND, GRID, INK, MUTED, RULE

RANGE = RULE  # the min-max bar behind the dots
# Order, colours and markers: src/retrievers (the same in every figure).
SYSTEMS = [(r.id, r.label, r.colour, r.marker) for r in RETRIEVERS]
LANG = {"de": "de", "en": "en", "de2en": "de→en", "en2de": "en→de"}
GROUPS = [  # terminology, [(dataset, split)] in table order
    ("ICD-10-GM", [("icd10gm-de", "lookup"), ("icd10gm-de", "synonym")]),
    ("OPS", [("ops-de", "lookup"), ("ops-de", "synonym")]),
    ("ICD-O-3", [("icdo3-de", "synonym")]),
    ("ICF", [("icf-de", "synonym")]),
    ("Orphanet", [("orpha-de", "lookup"), ("orpha-de", "synonym"), ("orpha-en", "synonym"),
                  ("orpha-de2en", "lookup"), ("orpha-de2en", "synonym"), ("orpha-en2de", "synonym")]),
    ("SNOMED CT", [(f"snomed-{d}", "synonym") for d in ("de", "en", "de2en", "en2de")]),
    ("LOINC", [(f"loinc-{d}", "synonym") for d in ("de", "en", "de2en", "en2de")]),
]
METRICS = {"ndcg@10": "nDCG@10", "recall@100": "Recall@100", "recall@10": "Recall@10"}


def load():
    raw = (DATA / "results.jsonl").read_bytes()
    src = json.loads((DATA / "SOURCE.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == src["sha256"]["results.jsonl"], "results.jsonl changed"
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    out = {(r["dataset"], r["split"], r["system"]): r for r in rows}
    keys = [k for _, members in GROUPS for k in members]
    assert len(keys) == 20
    for ds, split in keys:
        for sysid, *_ in SYSTEMS:
            assert (ds, split, sysid) in out, (ds, split, sysid)
    return out


MARKER = 4.6  # pt
OVERLAP = 0.75  # centres closer than this many marker sizes: the upper marker is see-through
TOP_OPACITY = 0.85
LABEL_GAP = 4.5  # pt between the rightmost marker's centre and its value label


def best_label(v):
    """.534; four decimals where three would round to a false 1.000 (0.9998)."""
    t = f"{v:.3f}" if v == 1 or f"{v:.3f}" != "1.000" else f"{v:.4f}"
    return t.removeprefix("0")


def figure(res, metrics, out_stem, row_h=11.0, group_gap=5.0, value_labels=True):
    W = TEXTWIDTH_PT
    fs, fs_small = 7.5, 6.5
    col_term = max(text_width(g, fs, "bold") for g, _ in GROUPS) + 4
    col_row = max(text_width(f"{LANG[ds.rsplit('-', 1)[1]]}, {sp}", fs) for _, m in GROUPS for ds, sp in m) + 8
    left = col_term + col_row
    # room right of each panel: the widest best-score label, placed LABEL_GAP right of a
    # marker at 1.0 (measured from the real labels, so none is ever cut at the edge)
    labels = [best_label(max(res[ds, sp, sysid][m] for sysid, *_ in SYSTEMS))
              for m in metrics for _, members in GROUPS for ds, sp in members]
    right_pad = (LABEL_GAP + max(text_width(t, fs_small) for t in labels)) if value_labels else 4
    panel_gap = 14
    n_p = len(metrics)
    pw = (W - left - right_pad * n_p - panel_gap * (n_p - 1)) / n_p
    top = 26 if n_p == 1 else 36  # legend (+ panel titles)
    n_rows = sum(len(m) for _, m in GROUPS)
    body = n_rows * row_h + (len(GROUPS) - 1) * group_gap
    H = top + body + 26
    s = Svg(W, H)

    # legend, centred, on one line
    items = [(lab, c, m) for _, lab, c, m in SYSTEMS]
    widths = [12 + text_width(lab, fs) for lab, _, _ in items]
    gap = 12
    x = (W - sum(widths) - gap * (len(items) - 1)) / 2
    for (lab, c, m), w in zip(items, widths):
        s.marker(m, x + 3.5, 7.5, 4.6, c)
        s.text(lab, x + 10, 10, size=fs, fill=INK)
        x += w + gap

    px = [left + i * (pw + right_pad + panel_gap) for i in range(n_p)]
    if n_p > 1:
        for i, m in enumerate(metrics):
            s.text(METRICS[m], px[i], top - 8, size=fs, fill=INK, weight="bold")

    # rows: group bands, labels, grid
    y = top
    row_y = {}
    for gi, (term, members) in enumerate(GROUPS):
        gh = len(members) * row_h
        if gi % 2 == 0:
            s.rect(0, y - 1.5, W, gh + 3, fill=BAND[0])
        s.text(term, 0, y + row_h / 2 + 2.6, size=fs, fill=INK, weight="bold")
        for k, (ds, sp) in enumerate(members):
            cy = y + k * row_h + row_h / 2
            row_y[ds, sp] = cy
            s.text(f"{LANG[ds.rsplit('-', 1)[1]]}, {sp}", col_term, cy + 2.6, size=fs, fill=INK)
        y += gh + group_gap
    y_end = y - group_gap

    for i, m in enumerate(metrics):
        x0 = px[i]
        X = lambda v: x0 + v * pw
        for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
            # the 0 line is the panel's axis, in ink; the others are the grid
            s.line(X(t), top - 2, X(t), y_end + 2, stroke=INK if t == 0 else GRID,
                   width=0.6 if t == 0 else 0.5)
            s.text(f"{t:.1f}".replace("0.", ".") if t not in (0, 1) else str(int(t)),
                   X(t), y_end + 11, size=fs_small, fill=INK, anchor="middle")
        if n_p == 1:
            s.text(f"{METRICS[m]} (zero-shot, higher is better)", x0 + pw / 2, y_end + 22,
                   size=fs, fill=INK, anchor="middle")
        for (ds, sp), cy in row_y.items():
            vals = [(res[ds, sp, sysid][m], sysid, c, mk) for sysid, _, c, mk in SYSTEMS]
            lo, hi = min(v for v, *_ in vals), max(v for v, *_ in vals)
            s.line(X(lo), cy, X(hi), cy, stroke=RANGE, width=0.9, cap="round")
            drawn = []
            for v, sysid, c, mk in vals:  # in RETRIEVERS order: lexical first, dense on top
                # a marker that (almost) covers one drawn before it is see-through, so the
                # one below stays visible
                covers = any(abs(X(v) - x) < OVERLAP * MARKER for x in drawn)
                s.marker(mk, X(v), cy, MARKER, c, opacity=TOP_OPACITY if covers else None)
                drawn.append(X(v))
            if value_labels:
                s.text(best_label(hi), X(hi) + LABEL_GAP, cy + 2.2,
                       size=fs_small, fill=MUTED)
    if n_p > 1:
        s.text("zero-shot, higher is better", W / 2, y_end + 22, size=fs, fill=INK, anchor="middle")
    s.save(HERE / f"{out_stem}.svg")
    pdf = s.save_pdf(HERE / f"{out_stem}.pdf")
    print(f"wrote {pdf}")


VARIANTS = {
    # B is the thesis figure (fig:model-comparison, Ch. 6, chosen 2026-11-05); A is kept as
    # the nDCG@10-only alternative.
    "A": lambda r: figure(r, ["ndcg@10"], "model-comparison-ndcg"),
    "B": lambda r: figure(r, ["recall@100", "ndcg@10"], "model-comparison", value_labels=True),
}

if __name__ == "__main__":
    res = load()
    for v in sys.argv[1:] or VARIANTS:
        VARIANTS[v](res)
