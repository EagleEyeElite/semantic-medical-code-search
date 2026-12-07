"""Overlap-distribution figure and dataset-table rows for Ch. 5 (sec:corpus-stats).

Reads the committed `data/*.stats.json` (the retrieval-benchmark dataset builds the
stage run measured, see README.md) and writes:

  overlap-distribution.pdf   100% stacked bars: per dataset split, the share of
                             queries in each lexical-overlap bucket with the
                             target's title, in padded character 3-grams,
                             IDF-weighted (fig:overlap-distribution)
  overlap-histograms.pdf     the same overlap in bins of 0.05, one histogram per
                             measured split, two columns (from data/overlap-fine.json,
                             made by fine.py; candidate to replace both bar figures)
  datasets-table.tex         the body rows of tab:datasets (German, English and
                             cross-lingual datasets in one table since 2026-11-05),
                             numbers exactly as in stats.json; only the total row
                             is summed here

Only the MEASURED datasets are drawn; icd10who-de is built but not measured and
appears only in the table.

The overlap is the benchmark's analyzer overlap (retrieval-benchmark
lexical_overlap.py), IDF-weighted: sum idf(t) over A(query) ∩ A(title) / sum
idf(t) over A(query), A = the padded character 3-grams of the index field
`text_gram3_wb` after core-lib's LexicalChainAnalyzer(GRAM3_WB) -- the field the
bm25_3gram_wb retriever searches -- and idf BM25's, over the dataset's titles.
Of the four overlaps the benchmark records it predicts best whether that
retriever finds the answer (Conrad's choice, 2026-09-27).
`data/<name>.lexical-overlap.json` is the provenance file the benchmark wrote
next to each dataset; it is only drawn if it was made for that exact dataset
build and for the index's core-lib commit.

Run:
    uv run python overlap-distribution/plot.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from thesis_style import BLUE_DARK, BLUE_LIGHT, GRID, INK, MUTED, TEXTWIDTH_IN, use_thesis_font

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT_PDF = HERE / "overlap-distribution.pdf"
OUT_TEX = HERE / "datasets-table.tex"
OUT_PDF_EN = HERE / "overlap-distribution-en.pdf"

# Measured datasets in table order; the label is what the thesis calls the terminology.
DATASETS = [
    ("icd10gm-de", "ICD-10-GM", r"\gls{icd10gm}"),
    ("ops-de", "OPS", r"\gls{ops}"),
    ("orpha-de", "Orphanet", "Orphanet"),
    ("snomed-de", "SNOMED CT", r"\gls{snomedct}"),
    ("loinc-de", "LOINC", r"\gls{loinc}"),
    ("icdo3-de", "ICD-O-3", r"\glsxtrshort{icdo3}"),
    ("icf-de", "ICF", r"\glsxtrshort{icf}"),
]
NOT_MEASURED = ("icd10who-de", "ICD-10-WHO", r"\glsxtrshort{icd10who}")

# English and cross-lingual datasets (release 0.2.9): <x>-en = English queries against
# the English designations, <x>-de2en = German queries against the English ones,
# <x>-en2de = the reverse. A concept keeps its code across languages.
DIRECTIONS = [("en", "en", "en"), ("de2en", "de→en", r"de$\rightarrow$en"),
              ("en2de", "en→de", r"en$\rightarrow$de")]
TERMS_EN = [("snomed", "SNOMED CT", r"\gls{snomedct}"), ("loinc", "LOINC", r"\gls{loinc}"),
            ("orpha", "Orphanet", "Orphanet")]
DATASETS_EN = [(f"{t}-{d}", f"{label} {dl}", f"{tex} & {dt}")
               for t, label, tex in TERMS_EN for d, dl, dt in DIRECTIONS]

# Totals of the full source release where the corpus is a German slice of it; these
# are not in stats.json (its concepts_in_release is the German snapshot itself).
SOURCE_TOTALS = {"snomed-de": 379_991, "loinc-de": 109_325}
SOURCE_TOTALS.update({f"{t}-{d}": n for t, n in (("snomed", 379_991), ("loinc", 109_325))
                      for d, _, _ in DIRECTIONS})

BUCKETS = [
    ("0.0 (no lexical overlap)", "0 (no overlap)"),
    ("(0,0.5)", "(0, 0.5)"),
    ("[0.5,1)", "[0.5, 1)"),
    ("1.0 (full overlap)", "1 (full overlap)"),
]
# One hue, light -> dark with rising overlap: an ordinal ramp that passed the
# dataviz validator (--ordinal, light surface): steps 250 / 400 / 550 / 700.
COLORS = [BLUE_LIGHT, "#3987e5", BLUE_DARK, "#0d366b"]  # steps 400 / 800: only the retired plot()
LABEL_INK = [INK, INK, "white", "white"]
MIN_LABEL_SHARE = 0.09  # below this a percentage does not fit inside its segment


# The axis drawn -- padded character 3-grams, IDF-weighted -- the analyzer it is
# measured with, and the core-lib commit of the index the thesis reports on
# (lucene-index 4e88c742 of release v0.2.10, index-metadata core_lib.commit; the reported
# run's index dbbaef96 has core-lib a7f3b7ec, whose sidecars are byte-identical to these
# (cmp on the dev machine, 2026-11-21); its sidecars
# are byte-identical to those of 72bcd8bd, the core-lib of 0.2.9's index 90c996cb; was
# f1cd6715 for 2026.09.26-3e61c253 -- the analyzers did not change in between, and the
# German histograms are identical).
AXIS = "bm25_3gram_wb_w"
ANALYZER = ("bm25_3gram_wb", "LexicalChainAnalyzer(GRAM3_WB)")
INDEX_CORE_LIB = "ace26cc9e4fd3233827fa9d16006a1234ff95faa"


def load(name):
    return json.loads((DATA / f"{name}.stats.json").read_text())


def load_overlap(name):
    """The analyzer-overlap bins of one dataset, refused unless they match it."""
    prov = json.loads((DATA / f"{name}.lexical-overlap.json").read_text())
    meta = json.loads((DATA / f"{name}.dataset-metadata.json").read_text())
    assert prov["dataset"]["content_sha256"] == meta["content_sha256"], (
        f"{name}: overlap made for another dataset build")
    assert prov["core_lib"]["commit"] == INDEX_CORE_LIB, (
        f"{name}: overlap made with core-lib {prov['core_lib']['commit'][:8]}, "
        f"the index has {INDEX_CORE_LIB[:8]}")
    assert prov["axes"][ANALYZER[0]]["analyzer"] == ANALYZER[1]
    return prov["hist"][AXIS]


def rows(datasets=DATASETS):
    """(label, shares) per measured split, in table order, lookup before synonym."""
    out = []
    for name, label, _ in datasets:
        stats = load(name)
        per_split = load_overlap(name)
        for split in ("lookup", "synonym"):
            total = stats["queries"][split]
            if not total:
                continue
            hist = per_split[split]
            counts = [hist.get(key, 0) for key, _ in BUCKETS]
            assert sum(counts) == total, (name, split, counts, total)
            out.append((f"{label} {split}", [c / total for c in counts]))
    return out


def plot(datasets=DATASETS, out_pdf=OUT_PDF):
    use_thesis_font(9)
    plt.rcParams["axes.edgecolor"] = MUTED
    data = rows(datasets)

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 0.26 * len(data) + 0.75))
    ys = range(len(data))
    for y, (_, shares) in zip(ys, data):
        left = 0.0
        for share, color, ink in zip(shares, COLORS, LABEL_INK):
            if share > 0:
                # the white edge is the surface gap between touching segments
                ax.barh(y, share, left=left, height=0.62, color=color,
                        edgecolor="white", linewidth=1.2)
                if share >= MIN_LABEL_SHARE:
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center",
                            va="center", color=ink, fontsize=8)
            left += share

    ax.set_yticks(list(ys), [label for label, _ in data], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"],
                  color=INK)
    ax.set_xlabel("Share of queries", color=INK)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    ax.legend(handles, [text for _, text in BUCKETS], ncols=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, handlelength=1.2,
              columnspacing=1.2)
    # No in-figure title, not even on the legend: what is plotted is said by the
    # LaTeX \caption, in the document font.
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"wrote {out_pdf}")


# --- The fine figure (2026-11-05): one small histogram per measured split -------------
# Same axis as above, in bins of 0.05 from data/overlap-fine.json (made by fine.py on the dev machine
# from the per-query values), two columns, in the order of tab:datasets. The queries at
# exactly 0 and exactly 1 are not 0.05-wide bins but single values with a meaning of
# their own (0: BM25 cannot return the concept; 1: every 3-gram of the query is in the
# title), so they stand apart from the inner bins -- both in the same lighter blue.
OUT_FINE = HERE / "overlap-histograms.pdf"
FINE_PANELS = (
    [("icd10gm-de", "lookup"), ("icd10gm-de", "synonym"), ("ops-de", "lookup"), ("ops-de", "synonym"),
     ("icdo3-de", "synonym"), ("icf-de", "synonym"),
     ("orpha-de", "lookup"), ("orpha-de", "synonym"), ("orpha-en", "synonym"),
     ("orpha-de2en", "lookup"), ("orpha-de2en", "synonym"), ("orpha-en2de", "synonym")]
    + [(f"{t}-{d}", "synonym") for t in ("snomed", "loinc") for d, _, _ in [("de",) * 3, *DIRECTIONS]])
FINE_TERMS = {"icd10gm": "ICD-10-GM", "ops": "OPS", "icdo3": "ICD-O-3", "icf": "ICF",
              "orpha": "Orphanet", "snomed": "SNOMED CT", "loinc": "LOINC"}
FINE_LANGS = {"de": "de", "en": "en", "de2en": "de→en", "en2de": "en→de"}
FINE_INNER, FINE_ENDS = BLUE_DARK, BLUE_LIGHT


WORD_AXIS = "bm25_word_w"  # IDF-weighted whole words (field text_word), only for fig:word-vs-3gram


def load_fine(axis=AXIS):
    """Fine counts per (dataset, split), refused unless they match the provenance files.

    For the thesis axis the counts must add up to the coarse histogram of the provenance
    file; the word axis has no coarse histogram there, so it is checked by sha256 and n.
    """
    fine = json.loads((DATA / "overlap-fine.json").read_text())
    assert axis in fine["axes"] and fine["core_lib"] == INDEX_CORE_LIB and fine["bins"] == 20
    out = {}
    for name, d in fine["datasets"].items():
        prov = json.loads((DATA / f"{name}.lexical-overlap.json").read_text())
        assert d["file_sha256"] == prov["file"]["sha256"], f"{name}: fine counts from another file"
        coarse = load_overlap(name)  # also checks dataset build and core-lib
        for split, c in d["axes"][axis].items():
            assert c["n"] == load(name)["queries"][split], (name, split)
            assert c["zero"] + c["one"] + sum(c["bins"]) == c["n"], (name, split)
            if axis == AXIS:
                h = coarse[split]
                assert c["zero"] == h.get(BUCKETS[0][0], 0) and c["one"] == h.get(BUCKETS[3][0], 0), (name, split)
                assert sum(c["bins"][:10]) == h.get(BUCKETS[1][0], 0), (name, split)
                assert sum(c["bins"][10:]) == h.get(BUCKETS[2][0], 0), (name, split)
            out[name, split] = c
    return out


# fig:overlap-distribution (since 2026-11-05; replaces the two 4-bucket bar figures):
# one small histogram per measured split, 5 x 4 in the panel order of Fig. 6.2
# (plot_hits.ALL), in the style of fig:word-vs-3gram: x in %, exactly 0 and exactly 100
# apart from the 20 inner bins, one shared y-scale cut at FINE_CAP (a cut bar is notched
# and carries its value). The share at exactly 0 is written on every panel.
FINE_ORDER = (["icd10gm-de/lookup", "icd10gm-de/synonym", "ops-de/lookup", "ops-de/synonym",
               "icdo3-de/synonym", "icf-de/synonym", "orpha-de/lookup", "orpha-de/synonym",
               "snomed-de/synonym", "loinc-de/synonym",
               "orpha-en/synonym", "orpha-de2en/lookup", "orpha-de2en/synonym", "orpha-en2de/synonym"]
              + [f"{t}-{d}/synonym" for t in ("snomed", "loinc") for d in ("en", "de2en", "en2de")])
FINE_CAP = 0.25


# The x-axis of every overlap figure is broken in three: exactly 0 | the 20 bins of
# 0-100 | exactly 100. Spines are off; the baseline and the grid lines are drawn only
# under those three pieces, as real segments (no white lines painted over a spine).
# Each piece reaches PIECE_PAD beyond its outermost bar (the axis runs on a little past
# the data), and nothing is drawn in the two gaps between the pieces.
X_ZERO, X_ONE, BAR_W = -7.5, 107.5, 4.4
PIECE_PAD = 1.0
X_PIECES = [(X_ZERO - BAR_W / 2 - PIECE_PAD, X_ZERO + BAR_W / 2 + PIECE_PAD),
            (0.3 - PIECE_PAD, 99.7 + PIECE_PAD),  # bins of 5 wide, bars BAR_W wide: 0.3 .. 99.7
            (X_ONE - BAR_W / 2 - PIECE_PAD, X_ONE + BAR_W / 2 + PIECE_PAD)]
assert X_PIECES[0][1] < X_PIECES[1][0] and X_PIECES[1][1] < X_PIECES[2][0]
X_TICKS = ([X_ZERO, 0, 25, 50, 75, 100, X_ONE], ["=0", "", "25", "50", "75", "", "=100"])


def broken_x(ax, grid=(), baseline=0, labels=True, labelsize=6.5):
    """baseline: the y of the black axis line (None: no axis line)."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-12, 112)
    ax.set_xticks(X_TICKS[0], X_TICKS[1] if labels else [])
    ax.tick_params(labelsize=labelsize, length=0, colors=INK, pad=2)
    for a, b in X_PIECES:
        for y in grid:
            ax.plot([a, b], [y, y], color=GRID, lw=0.5, zorder=0, solid_capstyle="butt")
        if baseline is not None:  # above the bars, so the tiniest bar cannot thicken it
            ax.plot([a, b], [baseline, baseline], color=INK, lw=0.5, zorder=2,
                    solid_capstyle="butt", clip_on=False)


def plot_fine(out_pdf=OUT_FINE):
    use_thesis_font(9)
    fine = load_fine()
    assert len(FINE_ORDER) == 20 and {tuple(k.split("/")) for k in FINE_ORDER} == set(fine)
    x0, x1, w = X_ZERO, X_ONE, BAR_W
    # constrained layout: the margins are computed from the real extents of tick labels
    # and titles, so "=100" at the right edge is never cut (no hand-set margins)
    fig, axs = plt.subplots(5, 4, figsize=(TEXTWIDTH_IN, 6.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.03, hspace=0.02, wspace=0.05)  # wspace: room between one panel's "=100" and the next one's "=0"
    for k, key in enumerate(FINE_ORDER):
        ax = axs[k // 4][k % 4]
        name, split = key.split("/")
        c = fine[name, split]
        n = c["n"]
        broken_x(ax, grid=(0.1, 0.2), labelsize=6.3)
        bars = ([(x0, c["zero"] / n, FINE_ENDS)]
                + [(i * 5 + 2.5, v / n, FINE_INNER) for i, v in enumerate(c["bins"])]
                + [(x1, c["one"] / n, FINE_ENDS)])
        for x, share, color in bars:
            if share > 0:
                ax.bar(x, min(share, FINE_CAP), width=w, color=color, lw=0)
            if share > FINE_CAP:  # white notch marks the cut, the value is written above
                ax.plot([x - w / 2, x + w / 2], [FINE_CAP * 0.93, FINE_CAP * 0.89], color="white", lw=1.1)
                ax.text(x, FINE_CAP * 1.02, f"{share:.0%}", fontsize=6.3, color=INK,
                        va="bottom", ha="center", zorder=6)
        z = c["zero"] / n
        # left-aligned on the bar's left edge, so it never runs into the y tick labels
        ax.text(x0 - w / 2, min(z, FINE_CAP) + 0.012, f"{z:.0%}" if z >= 0.005 or z == 0 else "<1%",
                fontsize=6.3, color=INK, va="bottom", ha="left", zorder=6)
        ax.set_ylim(0, FINE_CAP * 1.18)
        ax.set_yticks([0, 0.1, 0.2], ["0", "10%", "20%"] if k % 4 == 0 else [])
        term, lang = name.rsplit("-", 1)
        ax.set_title(f"{FINE_TERMS[term]} {FINE_LANGS[lang]}\n{split}", fontsize=7, color=INK,
                     loc="left", pad=3)
    fig.supxlabel("IDF-weighted 3-gram overlap of the query with the title of its concept (%)",
                  fontsize=7.5, color=INK)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"wrote {out_pdf}")


# fig:word-vs-3gram (Ch. 5): the same IDF-weighted overlap, once over whole words (what
# bm25_word matches) and once over padded 3-grams (what bm25_3gram_wb matches), for four
# German splits side by side. German compounds and inflection put most word-level pairs
# at exactly 0 although they share most of their 3-grams -- the reason the thesis axis
# is the 3-gram one. Same bin layout and colours as overlap-histograms.pdf.
OUT_WORD = HERE / "word-vs-3gram.pdf"
WORD_PANELS = [("icd10gm-de", "lookup"), ("icd10gm-de", "synonym"), ("orpha-de", "lookup"),
               ("icdo3-de", "synonym")]
WORD_CAP = 0.7


def plot_word_vs_3gram(out_pdf=OUT_WORD):
    use_thesis_font(9)
    cols = [(load_fine(WORD_AXIS), "whole words"), (load_fine(AXIS), "padded 3-grams")]
    x0, x1, w = X_ZERO, X_ONE, BAR_W
    fig, axs = plt.subplots(len(WORD_PANELS), 2, figsize=(TEXTWIDTH_IN, 4.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.03, hspace=0.04, wspace=0.03)
    for r, (name, split) in enumerate(WORD_PANELS):
        for col, (fine, label) in enumerate(cols):
            ax = axs[r][col]
            c = fine[name, split]
            n = c["n"]
            broken_x(ax, grid=(0.2, 0.4))
            ax.bar([i * 5 + 2.5 for i in range(20)], [v / n for v in c["bins"]], width=w,
                   color=FINE_INNER, lw=0)
            z, o = c["zero"] / n, c["one"] / n
            ax.bar([x0, x1], [z, o], width=w, color=FINE_ENDS, lw=0)
            if z > 0.3:
                ax.text(x0 + 5.5, z, f"{z:.0%}", fontsize=7, color=INK, va="top", ha="left", zorder=6)
            else:
                ax.text(x0, z + 0.03, f"{z:.0%}", fontsize=7, color=INK, va="bottom", ha="center", zorder=6)
            ax.set_ylim(0, WORD_CAP)
            ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", "20%", "40%", "60%"] if col == 0 else [])
            ax.tick_params(axis="y", labelsize=6.5, length=0, colors=INK, pad=2)
            term, lang = name.rsplit("-", 1)
            ax.set_title(f"{FINE_TERMS[term]} {FINE_LANGS[lang]}, {split}: {label}",
                         fontsize=7.5, color=INK, loc="left", pad=2)
    fig.supxlabel("IDF-weighted overlap of the query with the title of its concept (%)",
                  fontsize=7.5, color=INK)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"wrote {out_pdf}")


def fmt(n):
    return "--" if n in (None, 0) else f"{n:,}"


# The merged dataset table (tab:datasets, 2026-11-05): one row per dataset, grouped by
# terminology -- first the German-only classifications, then the three terminologies
# that also publish English designations. Each group names its terminology and release
# size once; the total row sums the MEASURED splits (icd10who-de is built, not measured).
TERMS_DE_ONLY = [("icd10gm", r"\gls{icd10gm}"), ("ops", r"\gls{ops}"),
                 ("icdo3", r"\glsxtrshort{icdo3}"), ("icf", r"\glsxtrshort{icf}"),
                 ("icd10who", r"\glsxtrshort{icd10who}\textsuperscript{\dag}")]
TERMS_BILINGUAL = [("orpha", "Orphanet"), ("snomed", r"\gls{snomedct}"), ("loinc", r"\gls{loinc}")]
LANGS = [("de", "de"), ("en", "en"), ("de2en", r"de$\rightarrow$en"), ("en2de", r"en$\rightarrow$de")]


def table_groups():
    """[(terminology tex, [(dataset name, language tex), ...]), ...] in table order."""
    groups = [(tex, [(f"{t}-de", "de")]) for t, tex in TERMS_DE_ONLY]
    groups += [(tex, [(f"{t}-{d}", dl) for d, dl in LANGS]) for t, tex in TERMS_BILINGUAL]
    return groups


def table():
    measured = {name for name, _, _ in DATASETS + DATASETS_EN}
    lines, total, n_sets, n_splits = [], {"lookup": 0, "synonym": 0}, 0, 0
    groups = table_groups()
    for gi, (tex, members) in enumerate(groups):
        if gi == len(TERMS_DE_ONLY):
            lines.append(r"\addlinespace[6pt]")  # German-only | bilingual
        elif gi > len(TERMS_DE_ONLY):
            lines.append(r"\addlinespace[3pt]")  # between the bilingual groups
        for mi, (name, lang) in enumerate(members):
            s = load(name)
            q = s["queries"]
            if name == NOT_MEASURED[0]:
                release = None  # its ClaML expansion is not the FHIR package (not measured)
            else:
                release = SOURCE_TOTALS.get(
                    name, s["terminology_version_evidence"]["concepts_in_release"])
            cells = [tex if mi == 0 else "", fmt(release) if mi == 0 else "", lang,
                     fmt(s["corpus"]), fmt(q["lookup"]), fmt(q["synonym"])]
            if name == NOT_MEASURED[0]:  # built, not measured: the whole row in thesisgray
                # hyper=false: a glossary link would paint the name in the link colour
                cells[0] = cells[0].replace(r"\glsxtrshort{", r"\glsxtrshort[hyper=false]{")
                cells = [f"\\textcolor{{thesisgray}}{{{c}}}" for c in cells]
            lines.append(" & ".join(cells) + " \\\\")
            if name in measured:
                n_sets += 1
                for split in total:
                    total[split] += q[split] or 0
                    n_splits += bool(q[split])
    assert n_sets == 16 and n_splits == 20, (n_sets, n_splits)
    lines.append(r"\midrule")
    lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{Total: {n_sets} datasets, {n_splits} dataset splits}} & "
                 f"{total['lookup']:,} & {total['synonym']:,} \\\\")
    # the grand total goes into the table note in the thesis (it does not fit the row)
    print(f"total queries: {total['lookup'] + total['synonym']:,}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_TEX}")


if __name__ == "__main__":
    # plot() / plot(DATASETS_EN, OUT_PDF_EN) drew the 4-bucket bar figures, replaced by
    # plot_fine() in the thesis on 2026-11-05; kept callable, no longer drawn.
    table()
    plot_fine()
    plot_word_vs_3gram()
