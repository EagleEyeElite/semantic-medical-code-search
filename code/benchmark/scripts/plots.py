"""Publication plots from a sweep's results.jsonl (+ bridging records when present).

Outputs SVG. The figures are published beside the run and rendered in the
frontend, where a raster of a chart is a chart nobody can read at whatever size
their screen happens to be — and every label on these is text, so it should
stay text. Forms follow the dataviz method: dot plot for
system-per-dataset comparison, paired bars for the pooling delta, lines for the
overlap stratification, grouped bars for in-process vs through-the-service.
Palette validated (6 slots, CVD-safe); value labels provide the contrast relief
the validator warns about for aqua/yellow/magenta.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from retrieval_benchmark.datasets import DATASET_LANGUAGES
from retrieval_benchmark.eval import ann_control

# Keep text as text in the SVG instead of converting every glyph to a path.
# matplotlib's default ("path") makes a figure that cannot be selected, copied
# or searched in a browser — the labels look like text and behave like a
# drawing. "none" emits <text> elements naming the font family, so a reader can
# select an axis label or a value off the published figure, and a screen reader
# can read it. The cost is that the viewer substitutes its own sans-serif when
# it does not have ours, which for a chart is a fair trade for being readable
# by something other than eyes.
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e8e8e6"

# Fixed slot order — a system keeps its hue everywhere (color follows entity).
COLORS = {
    "BM25": "#0b0b0b",
    "FremyCompany/BioLORD-2023-M": "#2a78d6",
    "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large": "#eb6834",
    "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large#cls": "#eda100",
    "Snowflake/snowflake-arctic-embed-l-v2.0": "#1baf7a",
    "intfloat/multilingual-e5-large-instruct": "#e87ba4",
    "intfloat/multilingual-e5-small": "#008300",
}
SHORT = {
    "BM25": "BM25 (rank_bm25)",
    "FremyCompany/BioLORD-2023-M": "BioLORD-2023-M",
    "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large": "SapBERT (mean, as deployed)",
    "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large#cls": "SapBERT (CLS, as intended)",
    "Snowflake/snowflake-arctic-embed-l-v2.0": "Arctic-Embed-L v2",
    "intfloat/multilingual-e5-large-instruct": "mE5-large-instruct",
    "intfloat/multilingual-e5-small": "mE5-small",
}
COMBOS = [  # display order, lookup splits first
    ("icd10gm-de", "lookup"), ("icd10who-de", "lookup"), ("ops-de", "lookup"),
    ("orpha-de", "lookup"), ("icd10gm-de", "synonym"), ("icd10who-de", "synonym"),
    ("ops-de", "synonym"), ("icdo3-de", "synonym"), ("icf-de", "synonym"),
    ("orpha-de", "synonym"), ("snomed-de", "synonym"),
    # English and across languages (2026-10-25): drawn in their own set of
    # figures (--datasets ... --suffix=-en), never among the German ones.
    ("snomed-en", "synonym"), ("snomed-de2en", "synonym"), ("snomed-en2de", "synonym"),
    ("orpha-de2en", "lookup"), ("orpha-en", "synonym"), ("orpha-de2en", "synonym"),
    ("orpha-en2de", "synonym"), ("loinc-en", "synonym"), ("loinc-de2en", "synonym"),
    ("loinc-en2de", "synonym"),
]
#: Colours for systems this file was written before. A service-backed run names
#: RETRIEVERS the deployment publishes (`bm25_word`, `biolord_bare`), not
#: HuggingFace models, and every figure came out empty because COLORS knew only
#: the latter — `plot_models` filtered its rows through `for s in COLORS` and
#: matched nothing. The catalogue now comes from the run.
PALETTE = ["#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
           "#008300", "#7b5ea8", "#b0472b", "#3a8fa8"]


#: One hue per model family, plus greys for the lexical modes. Colour follows
#: the MODEL, not the retriever id, because there are 23 ids and 8 things a reader is
#: actually comparing: five models and three lexical modes. The variant (templated vs
#: bare) is shown by fill instead, so a model's two fields sit in the same hue.
#:
#: The previous scheme gave each of the 23 ids the next colour from a ten-slot cycle,
#: which made bm25_lucene, biolord_exact and sapbert_bare all black and every figure
#: unreadable.
FAMILY_COLORS = {
    "bm25_word": "#111111",
    "bm25_3gram_wb": "#8a8a85",
    "sapbert": "#c8551f",
    "biolord": "#2a6fb0",
    "arctic": "#12866b",
    "e5_large": "#7d4fa3",
    "e5_small": "#b28800",
}
FAMILY_LABELS = {
    "bm25_word": "BM25 words",
    "bm25_3gram_wb": "BM25 3-grams (padded)",
    "sapbert": "SapBERT",
    "biolord": "BioLORD-2023-M",
    "arctic": "Arctic-Embed-L v2",
    "e5_large": "mE5-large-instruct",
    "e5_small": "mE5-small",
}
FAMILY_ORDER = ["bm25_word", "bm25_3gram_wb",
                "sapbert", "biolord", "arctic", "e5_large", "e5_small"]
LEXICAL = {"BM25", "bm25_word", "bm25_3gram_wb"}


def decompose(system: str) -> tuple[str, str, str]:
    """A retriever id as the three things it actually names: model, field, mode.

    ``sapbert_bare_exact`` is SapBERT, the bare-label vector field, exhaustive scan.
    The id is the service's own name for the combination and the only thing a results
    row carries, so this is where the structure has to be recovered -- and it is worth
    recovering, because the three parts want three different visual channels rather
    than twenty-three entries in a legend.
    """
    # `arctic_bare_exact~arctic_query`: the same retriever with a query template
    # (v0.2.11's published rows); the template is query_template_of's.
    system = system.split("~", 1)[0]
    mode = "exact" if system.endswith("_exact") else "ann"
    stem = system[: -len("_exact")] if mode == "exact" else system
    variant = "bare" if stem.endswith("_bare") else "templated"
    family = stem[: -len("_bare")] if variant == "bare" else stem
    if family in LEXICAL:
        return family, "lexical", "ann"
    return family, variant, mode


def query_template_of(system: str) -> str | None:
    """The query template a ``retriever~template`` row searched with, or None."""
    return system.split("~", 1)[1] if "~" in system else None


def published_rows(rows: dict) -> tuple[dict, int]:
    """The rows the published figures are drawn from: lexical and exhaustive only.

    Every vector retriever has two ids on the service, ``biolord_bare`` (the HNSW
    graph) and ``biolord_bare_exact`` (the scan over every vector the filter
    admits), and the sweep measures the scan everywhere: it is a property of the
    embedding and the corpus alone, deterministic, and what one run is compared
    with the next on. The graph's row is the same embedding read through a
    structure that is rebuilt with every index and walked with whatever beam the
    search-service asks for, so it moves for reasons that are not the model --
    and since 2026-09-21 the sweep measures it only as a control, on the two
    corpora big enough for the beam to miss something (sweep.py,
    select_systems). Those control rows have a figure of their own,
    ``ann-vs-exact.svg`` (plot_ann_control); here they would sit on top of their
    twins, or a hair off them, and say nothing about the model.

    Until 2026-09-21 the figures drew every id, and before 2026-09-16 that was
    ten pairs of identical points: a filtered request at this depth was
    substituted to the scan for BOTH ids, so the graph had never been measured.

    Returns the rows kept and how many ANN rows were left out.
    """
    kept = {key: row for key, row in rows.items()
            if decompose(key[2])[2] == "exact" or decompose(key[2])[1] == "lexical"}
    return kept, len(rows) - len(kept)


def systems_of(rows: dict) -> list[str]:
    """Every system the run measured, lexical first, then in a stable order.

    Derived rather than declared. A hardcoded list is a second place to edit
    whenever a retriever is added, and its failure mode here was silent: the
    figures rendered, published and showed nothing.
    """
    seen = {system for _, _, system in rows}
    lexical = sorted(s for s in seen if s in LEXICAL)
    return lexical + sorted(seen - set(lexical))


def colour_of(system: str, order: list[str]) -> str:
    """A system keeps one hue across every figure, and shares it with its own variants."""
    family, _, _ = decompose(system)
    if family in FAMILY_COLORS:
        return FAMILY_COLORS[family]
    if system in COLORS:
        return COLORS[system]
    return PALETTE[order.index(system) % len(PALETTE)]


def label_of(system: str, *, mode_suffix: bool = True) -> str:
    """``mode_suffix=False`` for a figure whose vector rows are all the scan: the
    caption says so once, and "· exact" on every column said it ten times."""
    if system in SHORT:
        return SHORT[system]
    family, variant, mode = decompose(system)
    name = FAMILY_LABELS.get(family, family)
    if variant == "lexical":
        return name
    parts = [name]
    if variant == "bare":
        parts.append("bare")
    if mode == "exact" and mode_suffix:
        parts.append("exact")
    if query_template_of(system):
        parts.append(f"query: {query_template_of(system)}")
    return " · ".join(parts)


def system_sort_key(system: str) -> tuple:
    """Lexical first, then by model, templated before bare, approximate before exact."""
    family, variant, mode = decompose(system)
    rank = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)
    return (rank, family, variant == "bare", mode == "exact", query_template_of(system) or "")


def combos_of(rows: dict) -> list[tuple[str, str]]:
    """(dataset, split) pairs present in the run, lookup splits first.

    COMBOS gives the preferred display order for the ones it knows; anything
    else is appended rather than dropped, so a run against a new dataset is
    visible instead of silently missing.
    """
    present = {(d, s) for d, s, _ in rows}
    ordered = [c for c in COMBOS if c in present]
    return ordered + sorted(present - set(ordered), key=lambda c: (c[1] != "lookup", c[0]))


BUCKETS = ["0.0  (no overlap)", "(0, 0.5)", "[0.5, 1.0)", "1.0  (full overlap)"]
BUCKET_LABELS = ["0.0\n(none)", "(0, 0.5)", "[0.5, 1.0)", "1.0\n(full)"]


def load(path: Path) -> dict:
    best: dict = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("ndcg@10") is None:
            continue
        best[(r["dataset"], r["split"], r["system"])] = r  # later record wins
    return best


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def fig_axes(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    return fig, ax


def plot_models(rows: dict, out: Path) -> bool:
    """Cleveland dot plot: nDCG@10 per dataset/split, one dot per retriever, and a
    line from the lowest to the highest of them.

    The dot plot as it was before the matrix (dd073a4~1): one filled dot per
    retriever, its value above it (Conrad, 2026-09-27: "the old dot plot
    again"). Only the BARE field of each embedding model is drawn, beside the
    two lexical retrievers: the concept display embedded as-is, the same text
    the lexical retrievers see, so the line spans the models themselves and not
    a document template. The templated fields are in the results table.

    One change to the old drawing: where values are closer than a label is
    wide, they are printed above and below the line in turn instead of over
    each other (and left out when four places are taken; the results table
    has every number).
    """
    rows, _ = published_rows(rows)
    rows = {k: r for k, r in rows.items() if decompose(k[2])[1] in ("lexical", "bare")}
    order = sorted({s for _, _, s in rows}, key=system_sort_key)
    combos = combos_of(rows)
    if not combos or not order:
        return False
    fig, ax = fig_axes(8.2, 0.62 * len(combos) + 1.6 + 0.20 * (len(order) // 3))
    y = range(len(combos), 0, -1)
    for yi, (ds, split) in zip(y, combos):
        vals = sorted((rows[(ds, split, s)]["ndcg@10"], s)
                      for s in order if (ds, split, s) in rows)
        if not vals:
            continue
        lo, hi = vals[0][0], vals[-1][0]
        ax.hlines(yi, lo, hi, color=GRID, linewidth=1.2, zorder=1)
        for v, s in vals:
            ax.plot(v, yi, "o", ms=6.5, color=colour_of(s, order), zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        # The value, beside its dot. A reader comparing two pipelines should
        # not have to measure against an axis to find out by how much. Each
        # label takes the first place -- above, below, higher, lower -- where
        # it clears the labels already there; the row's lowest and highest
        # first, as they are what the line means.
        places = [7, -12, 16, -21]
        taken: list[list[float]] = [[] for _ in places]
        for v, s in [vals[0], vals[-1], *vals[1:-1]] if len(vals) > 1 else vals:
            k = next((i for i, xs in enumerate(taken) if all(abs(v - x) > 0.05 for x in xs)), None)
            if k is None:
                continue
            taken[k].append(v)
            ax.annotate(f"{v:.3f}", (v, yi), textcoords="offset points",
                        xytext=(0, places[k]), ha="center", va="center", fontsize=6.2,
                        color=INK2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{d} / {s}" for d, s in combos], fontsize=9, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("nDCG@10  (zero-shot, higher is better)", fontsize=9, color=INK2)
    datasets = {d for d, _ in combos}
    # The German title is the published one; the English set (--suffix=-en) is
    # one terminology in two languages, so it counts datasets, not terminologies.
    title = (f"German medical terminology retrieval — {len(order)} retrievers, "
             f"{len(datasets)} terminologies"
             if not datasets & DATASET_LANGUAGES.keys() else
             f"English and across languages — {len(order)} retrievers, "
             f"{len(datasets)} datasets")
    ax.set_title(title,
                 fontsize=11.5, color=INK, loc="left", pad=14)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6.5, color=colour_of(s, order),
                          markeredgecolor=SURFACE, label=label_of(s, mode_suffix=False))
               for s in order]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.11),
              ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_pooling(rows: dict, out: Path) -> bool:
    """Paired bars: SapBERT mean vs CLS, BioLORD as reference dot.

    Returns False when the run contains no SapBERT rows, so nothing is written.
    It used to draw the empty frame anyway — axes with no bars under the title
    "What mean pooling costs SapBERT" — which is a figure asserting a comparison
    the run never made. A service-backed run against a deployment whose embed
    service serves only BioLORD has no SapBERT rows at all, so this is the
    normal case now, not an edge one.
    """
    SAP = "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large"
    combos = [c for c in COMBOS
              if (c[0], c[1], SAP) in rows and (c[0], c[1], SAP + "#cls") in rows]
    if not combos:
        return False
    fig, ax = fig_axes(8.2, 0.62 * len(combos) + 1.6)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    h = 0.32
    for i, (ds, split) in enumerate(combos):
        yc = len(combos) - i
        mean_v = rows[(ds, split, SAP)]["ndcg@10"]
        cls_v = rows[(ds, split, SAP + "#cls")]["ndcg@10"]
        ax.barh(yc + h / 2 + 0.02, mean_v, height=h, color=COLORS[SAP], zorder=3)
        ax.barh(yc - h / 2 - 0.02, cls_v, height=h, color=COLORS[SAP + "#cls"], zorder=3)
        for v, off in ((mean_v, h / 2 + 0.02), (cls_v, -h / 2 - 0.02)):
            ax.text(v + 0.008, yc + off, f"{v:.3f}", va="center", fontsize=7.2,
                    color=INK)
        bio = rows.get((ds, split, "FremyCompany/BioLORD-2023-M"))
        if bio:
            ax.plot(bio["ndcg@10"], yc, "D", ms=5.5, color=COLORS["FremyCompany/BioLORD-2023-M"],
                    markeredgecolor=SURFACE, markeredgewidth=1.1, zorder=4)
    ax.set_yticks(range(len(combos), 0, -1))
    ax.set_yticklabels([f"{d} / {s}" for d, s in combos], fontsize=9, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("nDCG@10", fontsize=9, color=INK2)
    ax.set_title("What mean pooling costs SapBERT — production pools mean,\n"
                 "the authors trained CLS; BioLORD (♦) for reference",
                 fontsize=11.5, color=INK, loc="left", pad=14)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS[SAP], label="SapBERT mean (as deployed)"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS[SAP + "#cls"], label="SapBERT CLS (as intended)"),
        plt.Line2D([], [], marker="D", ls="", ms=5.5,
                   color=COLORS["FremyCompany/BioLORD-2023-M"],
                   markeredgecolor=SURFACE, label="BioLORD-2023-M"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.10),
              ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


def _overlap_of(r: dict | None, axis: str | None):
    """The overlap bins of a row: the word overlap, or one analyzer axis."""
    if not r:
        return None
    if axis is None:
        return r.get("overlap")
    return (r.get("overlap_lexical") or {}).get(axis)


def plot_overlap(rows: dict, out: Path, axis: str | None = None) -> bool:
    """Hits@10 by query-answer lexical overlap, one panel per split.

    Three things were wrong with the previous version of this figure, and all three
    were the same mistake: it drew everything.

    It plotted all twenty-three retrievers, which is twenty-three lines through four
    x positions in a ten-colour cycle -- and ten of them were exact copies of another
    ten. It showed the first four splits of nine, silently. And the legend was placed
    at the figure's centre, on top of the middle panels, so two of the four it did
    draw were unreadable behind it.

    Now: every split, one panel each; the templated field of each model plus the three
    lexical modes, which is the comparison the figure is about; and the legend in
    space of its own underneath.
    """
    rows, _ = published_rows(rows)
    order = sorted({s for _, _, s in rows}, key=system_sort_key)
    # The templated field is the one search-service serves by default, so it is the
    # one that answers "what does a query to this deployment do at low overlap".
    # Showing the bare field as well doubles the lines and answers nothing further:
    # both variants of a model track each other closely and neither is BM25.
    shown = [s for s in order if decompose(s)[1] in ("lexical", "templated")]
    has_overlap = {s for s in shown
                   if any(_overlap_of(r, axis) for (_, _, sy), r in rows.items() if sy == s)}
    shown = [s for s in shown if s in has_overlap]
    panels = [c for c in combos_of(rows)
              if any((c[0], c[1], s) in rows and _overlap_of(rows[(c[0], c[1], s)], axis)
                     for s in shown)]
    if not panels or not shown:
        return False

    cols = min(3, len(panels))
    grid_rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(grid_rows, cols, figsize=(3.6 * cols, 2.9 * grid_rows),
                             dpi=160, sharey=True, sharex=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    flat = [a for row in axes for a in row]
    for ax in flat[len(panels):]:
        ax.set_visible(False)

    for ax, (ds, split) in zip(flat, panels):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for s in shown:
            r = rows.get((ds, split, s))
            if not _overlap_of(r, axis):
                continue
            bins = _overlap_of(r, axis)
            xs = [bi for bi, b in enumerate(BUCKETS) if b in bins]
            ys = [bins[BUCKETS[bi]]["hits@10"] for bi in xs]
            lexical = decompose(s)[1] == "lexical"
            # marker only in the fmt: passing "-o" AND linestyle makes matplotlib
            # warn that the two disagree, and the dashes are the point here.
            ax.plot(xs, ys, "o", color=colour_of(s, order),
                    linewidth=2.4 if lexical else 1.7, ms=5 if lexical else 4,
                    linestyle="-" if lexical else (0, (5, 1.6)),
                    markeredgecolor=SURFACE, markeredgewidth=1.0,
                    zorder=4 if lexical else 3)
        ax.set_xticks(range(4))
        ax.set_xticklabels(BUCKET_LABELS, fontsize=7.6)
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(0, 1.04)
        ax.set_title(f"{ds} / {split}", fontsize=9.5, color=INK, pad=6)

    for row in axes:
        row[0].set_ylabel("Hits@10", fontsize=8.5, color=INK2)
    fig.suptitle("Where dense retrieval earns its keep: query-answer lexical overlap"
                 + (" (padded character 3-grams, IDF-weighted)" if axis == "bm25_3gram_wb_w"
                    else " (padded character 3-grams)" if axis == "bm25_3gram_wb"
                    else f" ({axis} analyzer)" if axis else " (word tokens)"),
                 fontsize=12, color=INK, x=0.008, y=1.0, ha="left")
    # Under the title, not under the legend: at the foot of the figure this ran into
    # the legend's last row and both became unreadable.
    fig.text(0.008, 0.975,
             "Solid: the lexical retrievers, structurally at zero when the query shares "
             "nothing the lexical search can match with the answer. Dashed: each model's templated vector field, the "
             "one the deployment serves by default, as the exhaustive scan; the bare "
             "field tracks it closely and is omitted.",
             fontsize=8, color=INK2, ha="left", va="top", wrap=True)

    handles = [plt.Line2D([], [], marker="o", color=colour_of(s, order), ms=4.6,
                          linewidth=2.2, markeredgecolor=SURFACE,
                          linestyle="-" if decompose(s)[1] == "lexical" else (0, (5, 1.6)),
                          label=label_of(s, mode_suffix=False)) for s in shown]
    # Below the panels, in space reserved for it by tight_layout's rect. The old
    # placement put it at the figure's centre, over the middle panels.
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.055),
               ncol=min(4, len(shown)), frameon=False, fontsize=8.4, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.075, 1, 0.945))
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


#: A fine bin with fewer queries than this is not drawn: its hit rate is noise.
FINE_MIN_N = 10


def _rcs_basis(x, knots):
    """Restricted (natural) cubic spline basis, Harrell's form: linear beyond the
    outer knots, so the fitted curve does not whip up or down at the ends where
    few queries are. Columns: 1, x, and one per inner knot."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    k = np.asarray(knots, dtype=float)
    t_last, t_prev = k[-1], k[-2]
    scale = (t_last - k[0]) ** 2
    cube = lambda v: np.clip(v, 0, None) ** 3  # noqa: E731
    cols = [np.ones_like(x), x]
    for kj in k[:-2]:
        cols.append((cube(x - kj)
                     - cube(x - t_prev) * (t_last - kj) / (t_last - t_prev)
                     + cube(x - t_last) * (t_prev - kj) / (t_last - t_prev)) / scale)
    return np.column_stack(cols)


def fit_hits_curve(bins: list, width: float, *, points: int = 101):
    """Hits@10 as a smooth function of the overlap, with its 95% confidence band.

    A logistic regression of hit/miss on a restricted cubic spline of the
    overlap, fitted to every query strictly between 0 and 1 -- from the fine
    bins' counts (n queries, hits of them, at the bin's middle), which is the
    same likelihood as the queries themselves at that resolution. The band is
    pointwise, from the fit's covariance (delta method on the logit scale).

    Why not smaller bins: halving a bin halves the queries in it and doubles
    what the noise adds between neighbours; at a quarter of 0.05 the jumps
    between bins were as large as sampling noise alone makes them (2026-09-28,
    ten splits). A fitted curve uses every query for every point instead.

    Returns (x, p, lo, hi) over the range the bins cover -- nothing is
    extrapolated -- or None when there is too little to fit (under 60 queries
    or 4 bins).
    """
    import numpy as np

    pts = [(b["lo"] + width / 2, b["n"], b["hits@10"]) for b in bins
           if b.get("n") and b.get("hits@10") is not None]
    if len(pts) < 4:
        return None
    x = np.array([p_[0] for p_ in pts])
    n = np.array([p_[1] for p_ in pts], dtype=float)
    k = np.round(np.array([p_[2] for p_ in pts]) * n)
    if n.sum() < 60:
        return None
    # Knots at the 5/35/65/95% points of where the queries are (Harrell's
    # default for four knots), three when the bins are few.
    order = np.argsort(x)
    cum = np.cumsum(n[order]) / n.sum()
    qs = (0.05, 0.35, 0.65, 0.95) if len(pts) >= 8 else (0.1, 0.5, 0.9)
    knots = np.unique([x[order][min(np.searchsorted(cum, q), len(x) - 1)] for q in qs])
    if len(knots) < 3:
        knots = np.quantile(x, [0.1, 0.5, 0.9])
    X = _rcs_basis(x, knots)
    # A whisper of ridge on everything but the intercept: a panel where every
    # query in the top bins is a hit would otherwise walk the fit to infinity.
    ridge = np.eye(X.shape[1]) * 1e-4
    ridge[0, 0] = 0.0
    def loglik(b):
        e = np.clip(X @ b, -30, 30)
        return float(np.sum(k * e - n * np.logaddexp(0, e)) - 0.5 * b @ ridge @ b)

    beta = np.zeros(X.shape[1])
    beta[0] = np.log((k.sum() + 0.5) / (n.sum() - k.sum() + 0.5))
    ll = loglik(beta)
    for _ in range(200):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = n * mu * (1 - mu) + 1e-9
        H = X.T @ (w[:, None] * X) + ridge
        step = np.linalg.solve(H, X.T @ (k - n * mu) - ridge @ beta)
        # Newton, halved until it improves the likelihood: a full step from a
        # panel where nearly every query is a hit overshoots and never returns.
        t = 1.0
        while t > 1e-6 and loglik(beta + t * step) < ll - 1e-12:
            t /= 2
        beta = beta + t * step
        new = loglik(beta)
        if abs(new - ll) < 1e-10:
            ll = new
            break
        ll = new
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    cov = np.linalg.inv(X.T @ ((n * mu * (1 - mu) + 1e-9)[:, None] * X) + ridge)
    # Drawn where the plotted points are (bins of at least FINE_MIN_N), fitted
    # to all: a curve across a stretch with three queries in it would look like
    # knowledge.
    dense = x[n >= FINE_MIN_N]
    lo_x, hi_x = (dense.min(), dense.max()) if len(dense) >= 2 else (x.min(), x.max())
    grid = np.linspace(lo_x, hi_x, points)
    B = _rcs_basis(grid, knots)
    g = np.clip(B @ beta, -30, 30)
    se = np.sqrt(np.einsum("ij,jk,ik->i", B, cov, B))
    expit = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    return grid, expit(g), expit(g - 1.96 * se), expit(g + 1.96 * se)


def plot_overlap_fine(rows: dict, out: Path, axis: str = "bm25_3gram_wb_w") -> bool:
    """Hits@10 by the overlap itself: the figure plot_overlap draws in four
    buckets, with a continuous x axis -- the queries strictly between 0 and 1 in
    bins of the sweep's width (runner.FINE_WIDTH, 0.05), each a point at the
    middle of its bin, and exactly 0 and exactly 1 as squares at the edges
    (Conrad, 2026-09-27: "the same continuous x-axis ... such that the buckets
    are finer"). Same panels, retrievers and styles as plot_overlap, so the two
    can be read side by side; a bin with fewer than FINE_MIN_N queries is left
    out rather than drawn as a rate of one or two.
    """
    rows, _ = published_rows(rows)
    order = sorted({s for _, _, s in rows}, key=system_sort_key)
    shown = [s for s in order if decompose(s)[1] in ("lexical", "templated")]

    def fine(r):
        return ((r or {}).get("overlap_fine") or {}).get(axis)

    shown = [s for s in shown if any(fine(r) for (_, _, sy), r in rows.items() if sy == s)]
    panels = [c for c in combos_of(rows)
              if any((c[0], c[1], s) in rows and fine(rows[(c[0], c[1], s)]) for s in shown)]
    if not panels or not shown:
        return False

    cols = min(3, len(panels))
    grid_rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(grid_rows, cols, figsize=(3.6 * cols, 2.9 * grid_rows),
                             dpi=160, sharey=True, sharex=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    flat = [a for row in axes for a in row]
    for ax in flat[len(panels):]:
        ax.set_visible(False)

    for ax, (ds, split) in zip(flat, panels):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for s in shown:
            f = fine(rows.get((ds, split, s)))
            if not f:
                continue
            width = f.get("width") or 0.05
            pts = [(b["lo"] + width / 2, b["hits@10"]) for b in f.get("bins") or []
                   if b["n"] >= FINE_MIN_N and b["hits@10"] is not None]
            lexical = decompose(s)[1] == "lexical"
            colour = colour_of(s, order)
            # The fitted curve and its 95% band, under the points it was fitted
            # to (Conrad, 2026-09-28: smoother by a fit, not by smaller bins).
            curve = fit_hits_curve(f.get("bins") or [], width)
            if curve is not None:
                gx, gp, glo, ghi = curve
                ax.fill_between(gx, glo, ghi, color=colour, alpha=0.13, linewidth=0, zorder=2)
                ax.plot(gx, gp, color=colour, linewidth=1.5 if lexical else 1.2,
                        linestyle="-" if lexical else (0, (4, 1.6)), zorder=3)
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "o", color=colour, ms=2.9 if lexical else 2.5,
                        linestyle="none", alpha=0.75,
                        markeredgewidth=0, zorder=4 if lexical else 3.5)
            for x, key in ((0.0, "zero"), (1.0, "one")):
                edge = f.get(key) or {}
                if edge.get("n", 0) >= FINE_MIN_N and edge.get("hits@10") is not None:
                    ax.plot([x], [edge["hits@10"]], "s", color=colour, ms=4.2,
                            markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=5)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=7.6)
        ax.set_title(f"{ds} / {split}", fontsize=9.5, color=INK, pad=6)

    for row in axes:
        row[0].set_ylabel("Hits@10", fontsize=8.5, color=INK2)
    fig.supxlabel("overlap", fontsize=8.5, color=INK2, y=0.07)
    fig.suptitle("Where dense retrieval earns its keep: query-answer lexical overlap"
                 + (" (padded character 3-grams, IDF-weighted)" if axis == "bm25_3gram_wb_w" else f" ({axis})")
                 + ", continuous",
                 fontsize=12, color=INK, x=0.008, y=1.0, ha="left")
    fig.text(0.008, 0.975,
             "Points: Hits@10 per bin of 0.05 of the overlap, at the middle of the bin (bins with fewer than "
             f"{FINE_MIN_N} queries left out); squares at 0 and 1: the queries at exactly 0 and exactly 1.\n"
             "Lines: logistic regression of hit@10 on a restricted cubic spline of the overlap, fitted to every "
             "query strictly between 0 and 1; bands: its pointwise 95% confidence interval.\n"
             "Solid: the lexical retrievers; dashed: each model's templated vector field (exhaustive scan).",
             fontsize=8, color=INK2, ha="left", va="top")
    handles = [plt.Line2D([], [], marker="o", color=colour_of(s, order), ms=4,
                          linewidth=1.4, markeredgewidth=0,
                          linestyle="-" if decompose(s)[1] == "lexical" else (0, (4, 1.6)),
                          label=label_of(s, mode_suffix=False)) for s in shown]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.055),
               ncol=min(4, len(shown)), frameon=False, fontsize=8.4, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.075, 1, 0.945))
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


#: The four overlaps the sweep records per query (lexical_overlap.AXES, plain
#: and IDF-weighted), as a figure names them.
DENSITY_AXES = {
    "bm25_word": "word tokens (the bm25_word analyzer)",
    "bm25_word_w": "word tokens, IDF-weighted",
    "bm25_3gram_wb": "padded character 3-grams (the bm25_3gram_wb analyzer)",
    "bm25_3gram_wb_w": "padded character 3-grams, IDF-weighted",
}
SPLIT_COLORS = {"lookup": "#2a6fb0", "synonym": "#c8551f"}
#: Bins over (0, 1): 0.025 wide, each drawn as the point it is.
DENSITY_BINS = 40


def _histogram(values, total: int):
    """Density of the values strictly between 0 and 1, in DENSITY_BINS bins,
    scaled by the share of `total` they are: sum(density * width) is exactly
    that share, and with the shares at 0 and at 1 the whole is 1.

    Returns (bin centres, densities).
    """
    import numpy as np

    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=DENSITY_BINS, range=(0.0, 1.0))
    width = 1.0 / DENSITY_BINS
    return (edges[:-1] + edges[1:]) / 2, counts / (total * width)


def plot_overlap_density(values: dict, out: Path, axis: str) -> bool:
    """The distribution of one overlap over each dataset's queries.

    The four bins (0, (0, 0.5), [0.5, 1), 1) hide where in the middle a
    dataset's queries sit; this draws it (Conrad, 2026-09-27). One panel per
    dataset, a series per split.

    NOT SMOOTHED. Each point is one bin of 0.025, its density exactly as
    counted -- a kernel density drew curves between the data (Conrad,
    2026-09-27: "please have it such that you dont interpolate"); the light
    step line under the points only joins neighbouring bins.

    The overlap is a MIXED distribution: many queries sit at exactly 0 (nothing
    the lexical search can match) or exactly 1. Those are point masses, not a
    density, so they are stated as shares above each panel, and the points are
    the queries strictly between, scaled by their share: the area under them is
    that share, and area + share at 0 + share at 1 = 1.
    """
    import numpy as np

    datasets = (values or {}).get("datasets") or {}
    known = [d for d, _ in COMBOS]
    names = sorted((d for d, splits in datasets.items()
                    if any(axis in a for a in splits.values())),
                   key=lambda d: (known.index(d) if d in known else len(known), d))
    if not names:
        return False
    cols = min(3, len(names))
    grid_rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(grid_rows, cols, figsize=(3.9 * cols, 2.9 * grid_rows),
                             dpi=160, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    flat = [a for row in axes for a in row]
    for ax in flat[len(names):]:
        ax.set_visible(False)
    splits_seen = []
    for ax, name in zip(flat, names):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=7.6, length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        lines = []
        present = [sp for sp in ("lookup", "synonym") if axis in datasets[name].get(sp, {})]
        present += sorted(sp for sp in datasets[name]
                          if sp not in present and axis in datasets[name][sp])
        for row, split in enumerate(present):
            v = np.asarray(datasets[name][split][axis], dtype=float)
            if not len(v):
                continue
            colour = SPLIT_COLORS.get(split, INK2)
            if split not in splits_seen:
                splits_seen.append(split)
            p0, p1 = float(np.mean(v <= 0.0)), float(np.mean(v >= 1.0))
            inner = v[(v > 0.0) & (v < 1.0)]
            if len(inner):
                centres, dens = _histogram(inner, len(v))
                ax.step(centres, dens, where="mid", color=colour, linewidth=0.8, alpha=0.45, zorder=2)
                ax.plot(centres, dens, "o", color=colour, ms=2.8, zorder=3)
            # The point masses, beside the split they belong to, and the area
            # the points stand for: together they are every query.
            area = len(inner) / len(v)
            lines.append((f"{split}: {len(v):,} queries · area {area:.0%} · {p0:.0%} at 0 · {p1:.0%} at 1", colour))
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        for k, (text, colour) in enumerate(reversed(lines)):
            ax.text(0.0, 1.03 + 0.1 * k, text, transform=ax.transAxes,
                    fontsize=6.9, color=colour, ha="left", va="bottom")
        ax.set_title(name, fontsize=9.5, color=INK, pad=6 + 9 * len(lines), loc="left")
    for row in axes:
        row[0].set_ylabel("density", fontsize=8.5, color=INK2)
    fig.supxlabel("overlap", fontsize=8.5, color=INK2, y=0.045)
    fig.suptitle("Query-answer lexical overlap per terminology: " + DENSITY_AXES.get(axis, axis),
                 fontsize=12, color=INK, x=0.008, y=1.0, ha="left")
    fig.text(0.008, 0.975,
             "Each query's overlap with the best-matching title of its relevant concepts, "
             "over every query of the dataset. Each point is one bin of "
             f"{1 / DENSITY_BINS:g}, as counted, for the queries strictly between 0 and 1; "
             "the area under the points is their share, and with the shares at exactly 0 "
             "and exactly 1 (above each panel) it makes up every query.",
             fontsize=8, color=INK2, ha="left", va="top", wrap=True)
    handles = [plt.Line2D([], [], color=SPLIT_COLORS.get(sp, INK2), marker="o", ms=4,
                          linewidth=0.8, label=sp)
               for sp in splits_seen]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.04),
               ncol=len(handles), frameon=False, fontsize=8.4, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_ann_control(rows: dict, out: Path, *, tolerance: float) -> bool:
    """The control: each ANN row's distance from its exhaustive twin, against the band.

    One bar per (dataset/split, metric), the delta ANN minus exact on the same
    sampled queries at the same depth; negative is recall the graph lost. The
    band is the tolerance CI publishes under (check-ann-control.py), so the
    figure and the gate say the same thing: a bar inside the band is a graph
    answering what the scan answers, a bar outside it is the finding the run
    was refused for. A diverging bar against zero, because the quantity has a
    baseline and a sign; the values are tiny by design, and the axis is sized
    to the band rather than to the data so that "tiny" is visible as such.

    Returns False when no ANN row was measured beside its twin.
    """
    pairs = ann_control.pairs_of(list(rows.values()))
    if not pairs:
        return False
    pairs.sort(key=lambda p: (system_sort_key(p.ann), COMBOS.index((p.dataset, p.split))
                              if (p.dataset, p.split) in COMBOS else len(COMBOS)))
    metrics = list(ann_control.METRICS)
    n = len(pairs) * len(metrics)
    fig, ax = plt.subplots(figsize=(8.4, 1.3 + 0.24 * n + 0.28 * len(pairs)), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(False)

    span = max(tolerance * 1.6, max(p.max_abs_delta for p in pairs) * 1.25, 1e-4)
    ax.axvspan(-tolerance, tolerance, color=GRID, linewidth=0, zorder=0)
    ax.axvline(0, color=INK2, linewidth=0.9, zorder=1)

    y, ticks, labels = 0, [], []
    for p in pairs:
        colour = colour_of(p.ann, [p.ann])
        # The pair's name on its own line above its metrics.
        ax.text(-span, y - 0.55, f"{p.dataset} / {p.split} — {label_of(p.ann)} vs exact",
                fontsize=8.6, color=INK, ha="left", va="bottom", fontweight="bold")
        for m in metrics:
            d = p.deltas.get(m)
            if d is None:
                continue
            ax.barh(y, d, height=0.62, color=colour, edgecolor=SURFACE, linewidth=0.8,
                    zorder=3)
            # The value at the bar's end, on the far side of the mark, as ink.
            ax.text(d + (0.02 * span if d >= 0 else -0.02 * span), y,
                    f"{d:+.4f}   (ann {p.ann_values[m]:.4f} · exact {p.exact_values[m]:.4f})",
                    fontsize=7.4, color=INK2, va="center", ha="left" if d >= 0 else "right")
            ticks.append(y)
            labels.append(m)
            y += 1
        y += 0.9
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -1.2)
    ax.set_xlim(-span, span)
    ax.set_xlabel("ANN − exhaustive, same queries, same depth", fontsize=8.5, color=INK2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%+.3f"))
    ax.text(tolerance, -1.05, f" ±{tolerance:g} tolerance", fontsize=7.6, color=INK2,
            ha="left", va="center")

    ok = all(p.within(tolerance) for p in pairs)
    limit = next((r.get("limit") for r in rows.values() if r.get("limit")), None)
    ax.set_title(
        f"ANN control — the graph against the exhaustive scan: "
        f"{'within tolerance' if ok else 'OUTSIDE TOLERANCE'}"
        + (f" (limit {limit})" if limit else ""),
        fontsize=12, color=INK, loc="left", pad=14)
    # In points below the axis, not in axes fractions: the figure's height
    # follows the row count, and a fraction of it landed on the tick labels.
    ax.annotate(
        "Every published vector number is the exhaustive scan. This is the check "
        "that the HNSW graph a visitor's query walks answers the same: the ANN "
        "retriever measured beside its scan on the corpora large enough for the "
        "beam to miss something. Inside the band, the graph works; outside it, "
        "the run is not published.",
        xy=(0, 0), xycoords="axes fraction", xytext=(0, -46), textcoords="offset points",
        fontsize=7.8, color=INK2, ha="left", va="top", wrap=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


SERVICE_SYSTEMS = ["service:WORD", "service:SEMANTIC", "service:SEMANTIC_EXACT",
                   "service:SEMANTIC_EXACT@bare"]
SERVICE_COLORS = dict(zip(SERVICE_SYSTEMS, ["#0b0b0b", "#2a78d6", "#eda100", "#eb6834"]))
SERVICE_SHORT = {
    "service:WORD": "Lucene BM25 (WORD)",
    "service:SEMANTIC": "SapBERT · KNN (as served)",
    "service:SEMANTIC_EXACT": "SapBERT · exact scan",
    "service:SEMANTIC_EXACT@bare": "SapBERT · exact, bare-label field",
}


def plot_bridge(rows: dict, out: Path):
    """In-process vs through-the-deployed-system, where service records exist."""
    IN = {"BM25": "in-process rank_bm25",
          "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR-large": "in-process SapBERT (exact)"}
    combos = sorted({(d, s) for (d, s, sys_) in rows if sys_.startswith("service:")})
    if not combos:
        return False
    combos = [c for c in COMBOS if c in combos]
    systems = list(IN) + SERVICE_SYSTEMS
    labels = list(IN.values()) + [SERVICE_SHORT[s] for s in SERVICE_SYSTEMS]
    colors = ["#52514e", "#e87ba4"] + [SERVICE_COLORS[s] for s in SERVICE_SYSTEMS]
    n = len(systems)
    fig, ax = fig_axes(8.6, (0.24 * n + 0.35) * len(combos) + 1.8)
    h = 0.8 / n
    yticks, ylabels = [], []
    for i, (ds, split) in enumerate(combos):
        base = (len(combos) - i) * 1.25
        yticks.append(base)
        ylabels.append(f"{ds} / {split}")
        for j, s in enumerate(systems):
            r = rows.get((ds, split, s))
            if not r:
                continue
            yj = base + (n / 2 - j - 0.5) * h
            ax.barh(yj, r["ndcg@10"], height=h * 0.9, color=colors[j], zorder=3)
            ax.text(r["ndcg@10"] + 0.008, yj, f"{r['ndcg@10']:.3f}", va="center",
                    fontsize=6.6, color=INK)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9, color=INK)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("nDCG@10", fontsize=9, color=INK2)
    ax.set_title("In-process benchmark vs the deployed search-service\n"
                 "(same datasets, same qrels; service = real Lucene index + embed pipeline)",
                 fontsize=11.5, color=INK, loc="left", pad=14)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l)
               for c, l in zip(colors, labels)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.06),
              ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


def plot_shared(path: Path, out: Path) -> bool:
    """Hits@10 filtered to the query's own system (hollow) and in one search over
    ICD-10-GM and SNOMED CT (filled), joined by a line: one panel per split, a row
    per retriever (scripts/shared-search.py). The level and the drop show together,
    and whether one model loses more than the others."""
    if not path.exists():
        return False
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not rows:
        return False
    splits = list(dict.fromkeys((r["dataset"], r["split"]) for r in rows))
    order = sorted(dict.fromkeys(r["system"] for r in rows), key=system_sort_key)
    by = {(r["dataset"], r["split"], r["system"]): r for r in rows}
    fig, axs = plt.subplots(1, len(splits), figsize=(8.2, 0.42 * len(order) + 1.6), dpi=160,
                            sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    ys = list(range(len(order)))
    for ax, (ds, split) in zip(axs[0], splits):
        style(ax)
        for yy, s in zip(ys, order):
            r = by.get((ds, split, s))
            if r is None:
                continue
            f, sh = r["filtered"]["hits@10"], r["shared"]["hits@10"]
            c = colour_of(s, order)
            ax.plot([f, sh], [yy, yy], color=c, lw=1.4, zorder=2, solid_capstyle="butt")
            ax.plot(f, yy, "o", ms=6.5, mfc=SURFACE, mec=c, mew=1.4, zorder=3)
            ax.plot(sh, yy, "o", ms=6.5, color=c, mec=SURFACE, mew=1.0, zorder=4)
            ax.annotate(f"{f:.2f}", (f, yy), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=6.2, color=INK2)
            # Closer than a label is wide: the shared value below its dot.
            ax.annotate(f"{sh:.2f}", (sh, yy), textcoords="offset points",
                        xytext=(0, 8 if abs(f - sh) > 0.06 else -12),
                        ha="center", fontsize=6.2, color=INK2)
        ax.set_xlim(0, 1.0)
        ax.set_title(f"{ds} / {split}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Hits@10", fontsize=9, color=INK2)
    axs[0][0].set_yticks(ys, [label_of(s, mode_suffix=False) for s in order], fontsize=8.5, color=INK)
    axs[0][0].set_ylim(len(order) - 0.5, -0.7)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6.5, color=INK2, mec=SURFACE,
                          label="one search over ICD-10-GM and SNOMED CT"),
               plt.Line2D([], [], marker="o", ls="", ms=6.5, mfc=SURFACE, mec=INK2, mew=1.4,
                          label="filtered to its own coding system")]
    fig.suptitle("Without a coding-system filter", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.06), ncol=2,
               frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("sweep/results.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("sweep/plots"))
    ap.add_argument("--overlap-values", type=Path, default=None,
                    help="overlap-values.json from sweep.py; adds the four "
                         "overlap-density-<axis>.svg figures.")
    ap.add_argument("--shared", type=Path, default=None,
                    help="shared-search.jsonl from scripts/shared-search.py; adds "
                         "shared-search.svg.")
    ap.add_argument("--ann-tolerance", type=float, default=ann_control.DEFAULT_TOLERANCE,
                    help="The band drawn on ann-vs-exact.svg; the sweep's own (the "
                         "manifest's ann_control.tolerance) when it differs.")
    ap.add_argument("--datasets", nargs="+", default=None, metavar="NAME",
                    help="Draw these datasets only. Default: the German ones -- every "
                         "dataset searched in German alone (datasets.DATASET_LANGUAGES), "
                         "so a run with English leaves the German figures as they were.")
    ap.add_argument("--suffix", default="",
                    help="Appended to every figure's name: --datasets snomed-en "
                         "snomed-de2en snomed-en2de --suffix=-en draws the English set "
                         "beside the German one (model-comparison-en.svg, ...).")
    a = ap.parse_args()

    def wanted(dataset: str) -> bool:
        if a.datasets is not None:
            return dataset in a.datasets
        return dataset not in DATASET_LANGUAGES

    rows = {k: r for k, r in load(a.results).items() if wanted(k[0])}
    outdir = a.out
    outdir.mkdir(parents=True, exist_ok=True)

    def named(stem: str) -> Path:
        return outdir / f"{stem}{a.suffix}.svg"

    # Two families of figure from one results file. model-comparison and
    # overlap-stratified are the published numbers -- lexical and exhaustive
    # rows only, what /benchmark shows -- and ann-vs-exact is the control:
    # the graph's rows against those, on the datasets they were measured on.
    made_models = plot_models(rows, named("model-comparison"))
    made_pooling = plot_pooling(rows, named("sapbert-pooling"))
    # Binned by the overlap the padded 3-gram retriever sees, IDF-weighted
    # (bm25_3gram_wb_w, from the analyzer-overlap sidecar that matched the
    # index's core-lib), not by word tokens: in German "Rückenschmerz" and
    # "Rückenschmerzen" share no word. Weighted, because of the four overlaps
    # it predicts best whether that retriever finds the answer (AUC 0.919
    # against 0.907 unweighted, 600 queries per split through int,
    # 2026-09-27): a shared "en_" is not a shared "rck". Conrad's choice,
    # 2026-09-27. A run without the sidecar gets no figure rather than a
    # word-token one under the same name.
    made_overlap = plot_overlap(rows, named("overlap-stratified"), axis="bm25_3gram_wb_w")
    # The same, with the overlap as a continuous axis in fine bins -- a second
    # figure beside the first, not instead of it.
    made_fine = plot_overlap_fine(rows, named("overlap-stratified-fine"), axis="bm25_3gram_wb_w")
    # The distribution of each overlap per dataset, continuous: one figure per
    # axis the sweep recorded, plain and IDF-weighted.
    made_density = []
    if a.overlap_values and a.overlap_values.exists():
        values = json.loads(a.overlap_values.read_text(encoding="utf-8"))
        values["datasets"] = {d: v for d, v in (values.get("datasets") or {}).items()
                              if wanted(d)}
        made_density = [ax for ax in DENSITY_AXES
                        if plot_overlap_density(values, named(f"overlap-density-{ax}"), ax)]
    made_bridge = plot_bridge(rows, named("service-bridge"))
    made_control = plot_ann_control(rows, named("ann-vs-exact"),
                                    tolerance=a.ann_tolerance)
    # The German set only: its splits are German (scripts/shared-search.py).
    made_shared = (plot_shared(a.shared, named("shared-search"))
                   if a.shared and not a.suffix else False)
    print("wrote", sorted(p.name for p in outdir.glob(f"*{a.suffix}.svg")),
          "| models:", made_models, "| overlap:", made_overlap, "| shared:", made_shared,
          "| pooling:", made_pooling, "| density:", made_density, "| fine:", made_fine,
          "| bridge:", made_bridge, "| ann control:", made_control)


if __name__ == "__main__":
    main()
