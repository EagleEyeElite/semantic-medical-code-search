"""Filtered vs shared search (Hits@10), ICD-10-GM + SNOMED CT (fig:shared-search, Ch. 6 sec:per-coding-system).

Per split and retriever: the filtered value (hollow marker) and the value in one search over
both systems (filled marker), joined by a line, so the level and the drop show together.
Data: data/shared-search.jsonl of the one-off measurement on the dev machine with the console's pipelines
(data/README.md, data/SOURCE.json; refuses to plot on a sha mismatch). Same layout as the measurement's own report.py, in the thesis style.

Run from thesis/figures (thesis font):
    direnv exec ../../thesis uv run python shared-search/plot.py
Writes shared-search.{pdf,svg}; the PDF is copied by hand into thesis/assets/figures.
"""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from retrievers import RETRIEVERS
from thesis_style import GRID, INK, TEXTWIDTH_IN, use_thesis_font

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "shared-search"
TITLE = {"icd10gm-de/lookup": "ICD-10-GM de, lookup", "snomed-de/synonym": "SNOMED CT de, synonym"}
METRIC = ("hits@10", "Hits@10")


def load():
    """{split: {retriever id: {"filtered": {...}, "shared": {...}}}} from data/shared-search.jsonl."""
    src = json.loads((DATA / "SOURCE.json").read_text())
    raw = (DATA / "shared-search.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == src["sha256"]["shared-search.jsonl"], "shared-search.jsonl: other data than SOURCE.json"
    out = {}
    for line in raw.decode().splitlines():
        r = json.loads(line)
        out.setdefault(f"{r['dataset']}/{r['split']}", {})[r["system"]] = r
    assert list(out) == list(TITLE)
    assert all(r.id in out[k] for k in TITLE for r in RETRIEVERS)
    return out


def main():
    s = load()
    use_thesis_font(9)
    m, mlabel = METRIC
    ys = list(range(len(RETRIEVERS)))
    # one panel per split, side by side; the retrievers on the shared y axis
    fig, axs = plt.subplots(1, len(TITLE), figsize=(TEXTWIDTH_IN, 2.45), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.04, wspace=0.05)
    for ax, key in zip(axs, TITLE):
        for yy, r in zip(ys, RETRIEVERS):
            t = s[key][r.id]
            f, sh = t["filtered"][m], t["shared"][m]
            ax.plot([f, sh], [yy, yy], color=r.colour, lw=1.2, zorder=2, solid_capstyle="butt")
            ax.plot(f, yy, marker=r.marker, ms=4.6, mfc="white", mec=r.colour, mew=1.0, ls="none", zorder=3)
            ax.plot(sh, yy, marker=r.marker, ms=4.6, color=r.colour, mew=0, ls="none", zorder=4)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
        ax.tick_params(axis="x", labelsize=6.5, colors=INK, width=0.5, length=2.5)
        ax.grid(True, axis="x", color=GRID, lw=0.5, zorder=1)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(INK)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(TITLE[key], fontsize=8, color=INK, loc="left", pad=4)
        ax.set_xlabel(mlabel, fontsize=7.5, color=INK)
    axs[0].set_yticks(ys, [r.label for r in RETRIEVERS], fontsize=7, color=INK)
    axs[0].set_ylim(len(RETRIEVERS) - 0.5, -0.6)  # inverted: thesis order top-down
    handles = [Line2D([], [], marker="o", ms=4.6, color=INK, mew=0, ls="none"),
               Line2D([], [], marker="o", ms=4.6, mfc="white", mec=INK, mew=1.0, ls="none")]
    fig.legend(handles, ["one search over ICD-10-GM and SNOMED CT", "filtered to its own coding system"],
               loc="outside upper center", ncols=2, frameon=False, fontsize=7)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT.with_suffix("." + ext), format=ext)
        print(f"wrote {OUT.with_suffix('.' + ext)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
