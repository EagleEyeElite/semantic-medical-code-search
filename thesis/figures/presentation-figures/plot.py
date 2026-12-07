"""Figures of the talk (ODS Research Seminar, 2026-12-01), with ICD-10-GM de, lookup as the one
representative dataset split.

  overlap-icd10gm-lookup.pdf    the lexical-overlap distribution of the split (the x-axis slide);
                                one panel of fig:overlap-distribution (Ch. 5)
  hits-icd10gm-lookup.pdf       Hits@10 against the overlap, with the query strip below (slide
                                ``RQ2: the semantic gap''); the left panel of fig:hits-by-overlap (Ch. 6)
  hits-crosslingual.pdf         Hits@10 against the overlap for SNOMED CT en->de, synonym (slide ``RQ2:
                                the language gap''); the right panel of fig:hits-by-overlap-crosslingual (Ch. 6)
  ndcg-all-splits.pdf           nDCG@10 of the five retrievers on all 20 splits (slide ``RQ1''); the
                                nDCG@10 panel of fig:model-comparison (Ch. 6), without Recall@100
  shared-search.pdf             Hits@10 filtered vs one search over ICD-10-GM and SNOMED CT (slide
                                ``RQ3''); fig:shared-search (Ch. 6)

Same data, checks, bins and colours as the thesis figures (overlap-distribution/plot.py,
plot_hits.py and model-comparison/plot.py, imported from there; the overlap figures also reuse
their drawing code, the dot plot is redrawn here with matplotlib in the layout of the thesis's),
set in Arial, the font of the TU Berlin slide master. Each figure is drawn at about half its size
on the slide (the slide includes it at about twice the width given in WIDTH_CM below), so the
thesis's 7-8 pt labels become 14-16 pt there.

Run:
    uv run python presentation-figures/plot.py
The PDFs are copied by hand into thesis/presentation/assets/figures.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from thesis_style import BAND

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "overlap-distribution"))
import plot as od  # noqa: E402  (the thesis's overlap figures)
import plot_hits as ph  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("mc", HERE.parent / "model-comparison" / "plot.py")
mc = importlib.util.module_from_spec(_spec)  # the thesis's dot plot (its own "plot" module)
_spec.loader.exec_module(mc)
_spec = importlib.util.spec_from_file_location("ss", HERE.parent / "shared-search" / "plot.py")
ss = importlib.util.module_from_spec(_spec)  # the thesis's shared-search figure (data + checks)
_spec.loader.exec_module(ss)

KEY = "icd10gm-de/lookup"
CM = 1 / 2.54
# drawn size; the slide shows each figure at twice this width
WIDTH_CM = {"overlap": 6.6, "hits": 9.75, "ndcg": 9.2, "shared": 9.75}
ARIAL = Path("/System/Library/Fonts/Supplemental")


def use_slide_font():
    for f in ("Arial.ttf", "Arial Bold.ttf"):
        font_manager.fontManager.addfont(str(ARIAL / f))
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})


def overlap(fine):
    """One panel of fig:overlap-distribution: share of the split's queries per overlap bin."""
    name, split = KEY.split("/")
    c = fine[name, split]
    n = c["n"]
    x0, x1, w = od.X_ZERO, od.X_ONE, od.BAR_W
    fig, ax = plt.subplots(figsize=(WIDTH_CM["overlap"] * CM, 3.6 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
    od.broken_x(ax, grid=(0.05, 0.1), labelsize=6.5)
    # all bars in the light blue (the thesis draws the inner bins darker): on the slide the
    # arrow from the example's 70 % is the only accent
    bars = ([(x0, c["zero"] / n, od.FINE_ENDS)]
            + [(i * 5 + 2.5, v / n, od.FINE_ENDS) for i, v in enumerate(c["bins"])]
            + [(x1, c["one"] / n, od.FINE_ENDS)])
    top = max(s for _, s, _ in bars)
    for x, share, color in bars:
        if share > 0:
            ax.bar(x, share, width=w, color=color, lw=0)
    for x, share, _ in (bars[0], bars[-1]):  # the two ends, labelled with their share
        ax.text(x, share + top * 0.03, f"{share:.0%}", fontsize=6.5, color=od.INK, ha="center", va="bottom")
    ax.set_ylim(0, top * 1.2)
    ax.set_yticks([0, 0.05, 0.1], ["0", "5%", "10%"])
    ax.tick_params(axis="y", labelsize=6.5, length=0, colors=od.INK, pad=2)
    ax.set_ylabel("queries", fontsize=7, color=od.INK)
    ax.set_xlabel("3-gram overlap (%)", fontsize=7, color=od.INK)
    ax.set_title(ph.title(KEY), fontsize=7.5, color=od.INK, loc="left", pad=3)
    save(fig, "overlap-icd10gm-lookup")


def hits(hits_data, fine):
    """The left panel of fig:hits-by-overlap, with its query strip and the legend."""
    fig = plt.figure(figsize=(WIDTH_CM["hits"] * CM, 5.69 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.0)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.22])
    ax = fig.add_subplot(gs[0])
    strip = fig.add_subplot(gs[1], sharex=ax)
    ph.hits_panel(ax, hits_data[KEY], KEY, show_y=True, strip_ax=strip, fine=fine)
    ax.set_ylabel("Hits@10", fontsize=7, color=od.INK)
    # upright here (the thesis writes it across): at this width it would run off the left edge
    strip.set_ylabel("queries", fontsize=6, color=od.MUTED)
    strip.set_xlabel("3-gram overlap (%)", fontsize=7, color=od.INK)
    # direct labels instead of a legend, each next to its own line, in the line's colour; short
    # names (the talk introduces the full ones). Positions in data units, chosen from the curves
    # (65-70 % bins etc.: see hits-by-overlap.json); move them if the data changes
    LABELS = {
        "biolord_bare_exact": ("BioLORD", 2, 0.72, "left"),
        "e5_large_label_exact~e5_instruct": ("e5", 10, 0.40, "center"),
        "arctic_bare_exact~arctic_query": ("Arctic", 20, 0.175, "center"),
        "bm25_3gram_wb": ("BM25 3-grams", 53, 0.58, "left"),
        "bm25_word": ("BM25 words", 68, 0.33, "left"),
    }
    for sysid, _, color, _, _ in ph.SYSTEMS:
        text, x, y, ha = LABELS[sysid]
        ax.text(x, y, text, color=color, fontsize=6.5, ha=ha, va="bottom", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
    save(fig, "hits-icd10gm-lookup")


def crosslingual(hits_data, fine):
    """The SNOMED CT en->de panel of fig:hits-by-overlap-crosslingual (Ch. 6), with its query strip
    and the legend above in one row (slide ``RQ2: the language gap''). Same size and layout as
    hits(); a legend instead of direct labels: the dense lines lie on top of each other."""
    key = "snomed-en2de/synonym"
    fig = plt.figure(figsize=(WIDTH_CM["hits"] * CM, 5.69 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.0)
    # row 0 holds only the legend; its height (LEGEND_ROW) sets the gap to the panel title
    LEGEND_ROW = 0.16
    gs = fig.add_gridspec(3, 1, height_ratios=[LEGEND_ROW, 1, 0.22])
    leg_ax = fig.add_subplot(gs[0])
    leg_ax.axis("off")
    ax = fig.add_subplot(gs[1])
    strip = fig.add_subplot(gs[2], sharex=ax)
    ph.hits_panel(ax, hits_data[key], key, show_y=True, strip_ax=strip, fine=fine)
    ax.set_ylabel("Hits@10", fontsize=7, color=od.INK)
    strip.set_ylabel("queries", fontsize=6, color=od.MUTED)
    strip.set_xlabel("3-gram overlap (%)", fontsize=7, color=od.INK)
    handles = [Line2D([], [], color=c, ls=ls, lw=1.5, marker=m, ms=3.5, markeredgewidth=0)
               for _, _, c, ls, m in ph.SYSTEMS]
    # at the top of its row, so the rest of the row is the gap
    leg_ax.legend(handles, ["BM25 words", "BM25 3-grams", "e5", "Arctic", "BioLORD"],
                  loc="upper center", ncols=5, frameon=False, fontsize=6.5,
                  handlelength=2.0, columnspacing=1.2, borderaxespad=0)
    save(fig, "hits-crosslingual")


def ndcg(res):
    """fig:model-comparison with nDCG@10 only: per split a bar from the worst to the best
    retriever and one marker per retriever, splits grouped by terminology on alternating
    bands (darker than the thesis's #f5f5f5, for the projector)."""
    # drawn smaller than the others (9.2 x 5.45 cm): the slide shows it 21 cm wide (scale about
    # 2.3, so its labels come out larger than on the other slides) and lets it reach about 1.1 cm
    # below the image box, down to the footer
    fig = plt.figure(figsize=(WIDTH_CM["ndcg"] * CM, 5.45 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.002)
    ax = fig.add_subplot()
    # the labels sit inside the axes at negative x (LEFT .. 0), so the grey bands run under them
    # from the terminology names to the right end of the axis, as in the thesis figure
    LEFT, ROW_X, band, grid = -0.62, -0.025, "#e6e6e6", "#cfcfcf"
    gap, y = 0.35, 0.0
    for gi, (term, members) in enumerate(mc.GROUPS):
        if gi % 2 == 0:
            ax.axhspan(y - 0.5, y + len(members) - 0.5, color=band, lw=0, zorder=0)
        ax.text(LEFT + 0.01, y, term, ha="left", va="center", fontsize=5.2, fontweight="bold", color=od.INK)
        for k, (ds, sp) in enumerate(members):
            yy = y + k
            ax.text(ROW_X, yy, f"{mc.LANG[ds.rsplit('-', 1)[1]]}, {sp}", ha="right", va="center",
                    fontsize=5.2, color=od.INK)
            vals = [res[ds, sp, sysid]["ndcg@10"] for sysid, *_ in mc.SYSTEMS]
            ax.plot([min(vals), max(vals)], [yy, yy], color=mc.RANGE, lw=0.9, zorder=2, solid_capstyle="round")
            for v, (sysid, _, c, mk) in zip(vals, mc.SYSTEMS):
                ax.plot(v, yy, marker=mk, ms=3.0, color=c, mew=0, ls="none", zorder=3)
        y += len(members) + gap
    ax.set_ylim(y - gap - 0.5, -0.6)
    ax.set_yticks([])
    ax.set_xlim(LEFT, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", ".2", ".4", ".6", ".8", "1"], fontsize=5.5)
    ax.tick_params(axis="x", length=0, pad=2, colors=od.INK)
    for t in (0.2, 0.4, 0.6, 0.8, 1):  # grid, a shade darker than the bands
        ax.axvline(t, color=grid, lw=0.5, zorder=1)
    ax.axvline(0, color=od.INK, lw=0.6, zorder=1)  # the axis at 0
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("nDCG@10 (zero-shot, higher is better)", fontsize=6, color=od.INK, labelpad=2)
    ax.xaxis.set_label_coords((0.5 - LEFT) / (1 - LEFT), -0.06)  # centred under 0..1, not under the labels
    handles = [Line2D([], [], marker=mk, ms=3.5, color=c, mew=0, ls="none") for _, _, c, mk in mc.SYSTEMS]
    # the legend stacked on the right: it narrows the 0-1 axis, so the dots sit closer together
    fig.legend(handles, [lab for _, lab, _, _ in mc.SYSTEMS], loc="outside right center", ncols=1,
               frameon=False, fontsize=5.5, handletextpad=0.2, labelspacing=0.9)
    # transparent background: the figure reaches into the slide's footer gradient, and a white
    # figure rectangle would cover it
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    save(fig, "ndcg-all-splits")


def shared(data):
    """fig:shared-search (Ch. 6) for the slide: per split and retriever the filtered Hits@10
    (hollow) and the one over both systems (filled), joined by a line; short retriever names as
    on the other slides, legend in one row above."""
    SHORT = {"bm25_word": "BM25 words", "bm25_3gram_wb": "BM25 3-grams",
             "e5_large_label_exact~e5_instruct": "e5", "arctic_bare_exact~arctic_query": "Arctic",
             "biolord_bare_exact": "BioLORD"}
    rets = ss.RETRIEVERS
    assert set(SHORT) == {r.id for r in rets}
    fig = plt.figure(figsize=(WIDTH_CM["shared"] * CM, 5.0 * CM), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.0, wspace=0.06)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.14, 1])
    leg_ax = fig.add_subplot(gs[0, :])
    leg_ax.axis("off")
    ys = list(range(len(rets)))
    for c, key in enumerate(ss.TITLE):
        ax = fig.add_subplot(gs[1, c])
        for yy, r in zip(ys, rets):
            t = data[key][r.id]
            f, sh = t["filtered"]["hits@10"], t["shared"]["hits@10"]
            ax.plot([f, sh], [yy, yy], color=r.colour, lw=1.3, zorder=2, solid_capstyle="butt")
            ax.plot(f, yy, marker=r.marker, ms=4.2, mfc="white", mec=r.colour, mew=1.0, ls="none", zorder=3)
            ax.plot(sh, yy, marker=r.marker, ms=4.2, color=r.colour, mew=0, ls="none", zorder=4)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.tick_params(axis="x", labelsize=6, colors=od.INK, width=0.5, length=2)
        ax.grid(True, axis="x", color=od.GRID, lw=0.5, zorder=1)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(od.INK)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(rets) - 0.5, -0.6)  # thesis order top-down
        if c == 0:
            ax.set_yticks(ys, [SHORT[r.id] for r in rets], fontsize=6.5, color=od.INK)
        else:
            ax.set_yticks(ys, [])
        ax.set_title(ph.title(key), fontsize=7, color=od.INK, loc="left", pad=3)
        ax.set_xlabel("Hits@10", fontsize=7, color=od.INK)
    handles = [Line2D([], [], marker="o", ms=4.2, color=od.INK, mew=0, ls="none"),
               Line2D([], [], marker="o", ms=4.2, mfc="white", mec=od.INK, mew=1.0, ls="none")]
    leg_ax.legend(handles, ["both systems in one search", "filtered to its own system"],
                  loc="upper center", ncols=2, frameon=False, fontsize=6.5,
                  handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
    save(fig, "shared-search")


def save(fig, name):
    out = HERE / f"{name}.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    use_slide_font()
    fine = od.load_fine()
    hits_data = ph.load_hits()
    overlap(fine)
    hits(hits_data, fine)
    crosslingual(hits_data, fine)
    ndcg(mc.load())
    shared(ss.load())
