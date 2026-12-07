"""results.md, examples.md and shared-vs-filtered.png from summary.json (measure.py).
report.py rewrites results.md without the section conditional.py appends: run conditional.py after it.

    cd code/benchmark
    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
# Order, labels, colours and markers of the thesis (thesis/figures/src/retrievers).
RETRIEVERS = [
    ("bm25_word", "BM25 words", "#9a9a9a", "s"),
    ("bm25_3gram_wb", "BM25 3-grams", "#000000", "s"),
    ("e5_large_bare_exact", "e5-large-instruct", "#1baf7a", "D"),
    ("arctic_bare_exact", "Arctic Embed L v2.0", "#eb6834", "^"),
    ("biolord_bare_exact", "BioLORD-2023-M", "#6250d6", "o"),
]
LABEL = {r: l for r, l, _, _ in RETRIEVERS}
TITLE = {"icd10gm-de/lookup": "ICD-10-GM de, lookup", "snomed-de/synonym": "SNOMED CT de, synonym"}


def f3(x):
    return f"{x:.3f}"


def d(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def tables(s):
    out = []
    sizes = s["german_documents"]
    out.append(f"German documents in the shared search: ICD-10-GM {sizes['ICD-10-GM']:,}, "
               f"SNOMED CT {sizes['SNOMED CT']:,} ({sizes['SNOMED CT'] / sizes['ICD-10-GM']:.1f}x).\n")
    for key, sp in s["splits"].items():
        other = "SNOMED CT" if sp["own_system"] == "ICD-10-GM" else "ICD-10-GM"
        out.append(f"\n### {TITLE[key]} ({sp['queries']:,} queries)\n")
        out.append("| retriever | nDCG@10 filtered | shared | delta [95 % CI] | Recall@100 filtered | shared "
                   f"| delta [95 % CI] | top-10 slots {other} | in top 10 filtered | dropped out | median rank change |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r, *_ in RETRIEVERS:
            t = sp["table"][r]
            rs = t["rank_shift"]
            out.append(f"| {LABEL[r]} | {f3(t['ndcg@10']['filtered'])} | {f3(t['ndcg@10']['shared'])} | "
                       f"{d(t['ndcg@10']['delta'])} | {f3(t['recall@100']['filtered'])} | "
                       f"{f3(t['recall@100']['shared'])} | {d(t['recall@100']['delta'])} | "
                       f"{t['intrusion@10']:.1%} | {rs['in_filtered_top10']:,} | "
                       f"{rs['dropped_out_of_top10']:,} ({rs['share_dropped']:.1%}) | {rs['median_rank_change']:+g} |")
        out.append("\nRecall@10 and Hits@10 delta [95 % CI]:\n")
        out.append("| retriever | Recall@10 filtered | shared | delta | Hits@10 filtered | shared | delta |")
        out.append("|---|---|---|---|---|---|---|")
        for r, *_ in RETRIEVERS:
            t = sp["table"][r]
            out.append(f"| {LABEL[r]} | {f3(t['recall@10']['filtered'])} | {f3(t['recall@10']['shared'])} | "
                       f"{d(t['recall@10']['delta'])} | {f3(t['hits@10']['filtered'])} | "
                       f"{f3(t['hits@10']['shared'])} | {d(t['hits@10']['delta'])} |")
        out.append("\nDifference of the deltas, delta(BioLORD) - delta(control) [95 % paired bootstrap CI]; "
                   "negative = BioLORD loses more in the shared search:\n")
        out.append("| control | nDCG@10 | Recall@10 | Recall@100 | Hits@10 |")
        out.append("|---|---|---|---|---|")
        for c, v in sp["biolord_minus_control"].items():
            out.append(f"| {LABEL[c]} | {d(v['ndcg@10'])} | {d(v['recall@10'])} | {d(v['recall@100'])} "
                       f"| {d(v['hits@10'])} |")
        out.append("\nSanity check, filtered mode against this morning's local run "
                   "(`../local/results/`):\n")
        out.append("| retriever | same query ids | ranks differ | nDCG@10 here / local | Recall@100 here / local |")
        out.append("|---|---|---|---|---|")
        for r, v in sp["sanity"].items():
            out.append(f"| {LABEL[r]} | {v['same_query_ids']} | {v['ranks_differ']} | "
                       f"{v['ndcg@10']} / {v['ndcg@10_local']} | {v['recall@100']} / {v['recall@100_local']} |")
    return "\n".join(out) + "\n"


def examples(s):
    e = s["examples"]
    out = [f"# ICD-10-GM queries whose code SNOMED CT pushed out of BioLORD's top 10\n",
           f"{e['count']} queries had the correct code at rank 1-3 filtered and below rank 10 shared "
           f"(icd10gm-de/lookup, biolord_bare_exact); the first {len(e['examples'])} by query id.\n"]
    for x in e["examples"]:
        gold = "; ".join(f"{c} {t}" for c, t in x["gold"])
        out.append(f"\n## \"{x['query']}\" ({x['qid']})\n")
        out.append(f"Gold: {gold}. Filtered rank {x['filtered_rank']}, shared rank "
                   f"{x['shared_rank'] or '>100'}.\n")
        for i, (code, system, disp) in enumerate(x["shared_top10"], 1):
            out.append(f"{i}. {system} {code} {disp}")
    return "\n".join(out) + "\n"


def plot(s):
    """One figure, Hits@10 and nDCG@10: per split and retriever the filtered value (hollow)
    and the shared value (filled), joined by a line, so level and drop show together."""
    metrics = [("hits@10", "Hits@10"), ("ndcg@10", "nDCG@10")]
    splits = list(s["splits"].items())
    rows = []  # (y, split title or None, retriever entry)
    y = 0
    labels, ticks, groups = [], [], []
    for key, _ in splits:
        start = y
        for ret in RETRIEVERS:  # thesis order top-down; the y axis is inverted
            ticks.append(y)
            labels.append(ret[1])
            rows.append((y, key, ret))
            y += 1
        groups.append((key, start, y - 1))
        y += 1.2  # gap between the two splits
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True, layout="constrained")
    for ax, (m, mlabel) in zip(axs, metrics):
        for yy, key, (r, _, colour, marker) in rows:
            t = s["splits"][key]["table"][r][m]
            f, sh = t["filtered"], t["shared"]
            ax.plot([f, sh], [yy, yy], color=colour, lw=1.4, zorder=2, solid_capstyle="butt")
            ax.plot(f, yy, marker=marker, ms=6.5, mfc="white", mec=colour, mew=1.3, ls="none", zorder=3)
            ax.plot(sh, yy, marker=marker, ms=6.5, color=colour, ls="none", zorder=4)
        for key, lo, hi in groups:
            ax.axhspan(lo - 0.5, hi + 0.5, color="#f5f5f5" if key.startswith("snomed") else "white", lw=0, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, axis="x", color="#e0e0e0", lw=0.5, zorder=1)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(mlabel, fontsize=9)
    axs[0].set_yticks(ticks, labels, fontsize=8)
    for key, lo, hi in groups:
        axs[0].annotate(TITLE[key], xy=(0, lo - 0.75), xycoords=("axes fraction", "data"),
                        fontsize=8.5, fontweight="bold", ha="left", va="center")
    axs[0].set_ylim(y - 1.6, -1.3)  # inverted: ICD-10-GM, the first split, on top
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ms=6, color="#333333", ls="none"),
               Line2D([], [], marker="o", ms=6, mfc="white", mec="#333333", mew=1.2, ls="none")]
    fig.legend(handles, ["shared: ICD-10-GM + SNOMED CT", "filtered to its own system"],
               loc="outside upper center", ncols=2, frameon=False, fontsize=8)
    out = HERE / "shared-vs-filtered.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def main():
    s = json.loads((HERE / "summary.json").read_text())
    (HERE / "results.md").write_text("# Shared ICD-10-GM + SNOMED CT search vs. filtered\n\n" + tables(s))
    (HERE / "examples.md").write_text(examples(s))
    plot(s)
    print("wrote results.md, examples.md")


if __name__ == "__main__":
    main()
