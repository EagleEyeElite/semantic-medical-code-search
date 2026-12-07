"""Hits@10 against the lexical overlap, per retriever (Ch. 6, sec:lexical-overlap).

Reads data/hits-by-overlap.json (made by hits.py from the reported run's
per-query.jsonl and the benchmark's overlap sidecars) and data/overlap-fine.json
(fine.py), and writes:

  hits-by-overlap.pdf       ICD-10-GM lookup + SNOMED CT synonym (1 x 2); under each panel
                            a strip with the share of the split's queries per bin
                            (fig:hits-by-overlap, Ch. 6 subsec:semantic-gap)
  hits-by-overlap-ops-loinc.pdf
                            OPS lookup + LOINC synonym, same layout
                            (fig:hits-by-overlap-ops-loinc, Ch. 6 subsec:overlap-prediction)
  hits-by-overlap-crosslingual.pdf
                            ORPHA de->en synonym + SNOMED CT en->de synonym, same layout
                            (fig:hits-by-overlap-crosslingual, Ch. 6 subsec:language-gap)
  hits-by-overlap-all.pdf   all 20 measured splits, 5 x 4, no strip (fig:hits-by-overlap-all)

x: the thesis axis bm25_3gram_wb_w in %, exactly 0 and exactly 100 drawn apart from
the 20 bins of 5 points. y: Hits@10 = share of the bin's queries whose concept is in
the retriever's top 10. A bin with fewer than MIN_N sampled queries is not drawn.
The dense retrievers are the published `_bare_exact` rows (designation as written,
exhaustive scan). Refuses to plot unless both data files rest on the same sidecars.

Run:
    uv run python overlap-distribution/plot_hits.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from retrievers import RETRIEVERS
from thesis_style import TEXTWIDTH_IN, use_thesis_font

from plot import AXIS, BAR_W, X_ONE, X_ZERO, broken_x, DATA, FINE_TERMS, FINE_LANGS, FINE_ENDS, INDEX_CORE_LIB, INK, MUTED, load_fine

HERE = Path(__file__).parent
OUT_MAIN = HERE / "hits-by-overlap.pdf"
OUT_OPS_LOINC = HERE / "hits-by-overlap-ops-loinc.pdf"
OUT_CROSS = HERE / "hits-by-overlap-crosslingual.pdf"
OUT_ALL = HERE / "hits-by-overlap-all.pdf"
RUN = "idbbaef96-b39b15768-sc23592c6-r6301c102"  # the reported run (Ch. 5/6)
PER_QUERY_SHA256 = "1023ccb92968d179d49c89b047a1b0347ab2db5a5562fe3021e2d97475afd652"
MIN_N = 30
STRIP_CAP = 0.2  # y-scale of the query strips under fig:hits-by-overlap
X0, X1 = X_ZERO, X_ONE
# Order, colours, markers and line styles: src/retrievers (the same in every figure).
SYSTEMS = [(r.id, r.label, r.colour, r.linestyle, None if r.lexical else r.marker) for r in RETRIEVERS]
MAIN = ["icd10gm-de/lookup", "snomed-de/synonym"]
OPS_LOINC = ["ops-de/lookup", "loinc-de/synonym"]
# one split without documented BioLORD pair exposure, one with (SNOMED translation pairs)
CROSS = ["orpha-de2en/synonym", "snomed-en2de/synonym"]
ALL = (["icd10gm-de/lookup", "icd10gm-de/synonym", "ops-de/lookup", "ops-de/synonym",
        "icdo3-de/synonym", "icf-de/synonym", "orpha-de/lookup", "orpha-de/synonym",
        "snomed-de/synonym", "loinc-de/synonym",
        "orpha-en/synonym", "orpha-de2en/lookup", "orpha-de2en/synonym", "orpha-en2de/synonym"]
       + [f"{t}-{d}/synonym" for t in ("snomed", "loinc") for d in ("en", "de2en", "en2de")])
XLABEL = "IDF-weighted 3-gram overlap of the query with the title of its concept (%)"


def load_hits():
    d = json.loads((DATA / "hits-by-overlap.json").read_text())
    assert d["run"] == RUN and d["per_query_sha256"] == PER_QUERY_SHA256
    assert d["axis"] == AXIS and d["core_lib"] == INDEX_CORE_LIB and d["bins"] == 20
    fine = json.loads((DATA / "overlap-fine.json").read_text())
    for name, sha in d["sidecar_sha256"].items():
        assert fine["datasets"][name]["file_sha256"] == sha, f"{name}: other sidecar than the histograms"
    assert len(ALL) == 20 and set(ALL) == set(d["hits"])
    return d["hits"]


def title(key, two_lines=False):
    name, split = key.split("/")
    term, lang = name.rsplit("-", 1)
    return f"{FINE_TERMS[term]} {FINE_LANGS[lang]}" + ("\n" if two_lines else ", ") + split


def hits_panel(ax, acc, key, show_y, strip_ax=None, fine=None, two_lines=False):
    # the grey axis at the panel's bottom edge (below 0, so a Hits@10 of 0 stays visible)
    broken_x(ax, grid=(0.25, 0.5, 0.75, 1.0), baseline=-0.03)
    for sysid, _, color, ls, marker in SYSTEMS:
        a = acc[sysid]
        xs = [i * 5 + 2.5 for i in range(20)]
        ys = [h / n if n >= MIN_N else np.nan for n, h in (a.get(str(i), [0, 0]) for i in range(20))]
        lw = 1.6 if sysid.startswith("bm25") else 1.3
        ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker=marker, ms=2.6, markeredgewidth=0, zorder=3)
        for k, x in (("zero", X0), ("one", X1)):
            n, h = a.get(k, [0, 0])
            if n >= MIN_N:
                ax.plot([x], [h / n], color=color, marker=marker or "s", ms=3.6 if marker else 3.4,
                        markeredgewidth=0, zorder=4)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"] if show_y else [])
    ax.set_title(title(key, two_lines), fontsize=8, color=INK, loc="left", pad=3)
    if strip_ax is not None:  # share of ALL the split's queries per bin, same x
        name, split = key.split("/")
        c = fine[name, split]
        # same bins as fig:overlap-distribution; a bar above STRIP_CAP is cut, notched
        # and labelled with its value (OPS lookup: 36 % in the last bin)
        bars = ([(X0, c["zero"] / c["n"])] + [(i * 5 + 2.5, v / c["n"]) for i, v in enumerate(c["bins"])]
                + [(X1, c["one"] / c["n"])])
        for x, share in bars:
            strip_ax.bar(x, min(share, STRIP_CAP), width=BAR_W, color=FINE_ENDS, lw=0)
            if share > STRIP_CAP:
                strip_ax.plot([x - 2.2, x + 2.2], [STRIP_CAP * 0.82, STRIP_CAP * 0.70], color="white", lw=1.1)
                strip_ax.text(x - 3, STRIP_CAP * 0.95, f"{share:.0%}", fontsize=6, color=INK,
                              ha="right", va="top", zorder=6)
        strip_ax.set_ylim(0, STRIP_CAP)
        strip_ax.set_yticks([])
        broken_x(strip_ax)
        # the strip shares the panel's x-axis, and with it the tick labels: only the
        # strip, the lower of the two, may show them
        ax.tick_params(axis="x", labelbottom=False)


def legend(fig):
    handles = [Line2D([], [], color=c, ls=ls, lw=1.5, marker=m, ms=3.5, markeredgewidth=0)
               for _, _, c, ls, m in SYSTEMS]
    # "outside": constrained layout reserves the legend's room above the panels
    fig.legend(handles, [s[1] for s in SYSTEMS], loc="outside upper center", ncols=5,
               frameon=False, fontsize=7, handlelength=2.0, columnspacing=0.9)


def plot_pair(hits, fine, keys, out):
    # one row of two (panel, strip) pairs; constrained layout computes every margin
    # from the real text extents
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.0, wspace=0.03)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.22])
    for c, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, c])
        strip = fig.add_subplot(gs[1, c], sharex=ax)
        hits_panel(ax, hits[key], key, show_y=c == 0, strip_ax=strip, fine=fine)
        if c == 0:
            ax.set_ylabel("Hits@10", fontsize=7.5, color=INK)
            strip.set_ylabel("queries", fontsize=6.5, color=MUTED, rotation=0, ha="right", va="center")
    fig.supxlabel(XLABEL, fontsize=7.5, color=INK)
    legend(fig)
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"wrote {out}")


def plot_all(hits):
    fig, axs = plt.subplots(5, 4, figsize=(TEXTWIDTH_IN, 8.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.03, hspace=0.02, wspace=0.05)  # wspace: room between one panel's "=100" and the next one's "=0"
    for k, key in enumerate(ALL):
        ax = axs[k // 4][k % 4]
        hits_panel(ax, hits[key], key, show_y=k % 4 == 0, two_lines=True)
        ax.title.set_fontsize(7)
    fig.supxlabel(XLABEL, fontsize=7.5, color=INK)
    legend(fig)
    fig.savefig(OUT_ALL, format="pdf")
    plt.close(fig)
    print(f"wrote {OUT_ALL}")


if __name__ == "__main__":
    use_thesis_font(9)
    hits, fine = load_hits(), load_fine()
    plot_pair(hits, fine, MAIN, OUT_MAIN)
    plot_pair(hits, fine, OPS_LOINC, OUT_OPS_LOINC)
    plot_pair(hits, fine, CROSS, OUT_CROSS)
    plot_all(hits)
