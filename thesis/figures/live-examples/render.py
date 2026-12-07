"""Render the Ch. 6 live-system tables from one snapshot.

    python render.py                      # newest snapshot in data/
    python render.py data/2026-11-13T1449Z

Writes tables/<name>.tex for every example with a ``table`` (examples.toml) and for the
latency block: the table BODY only (query line, tabularx, console path). Caption and label
stay in the chapter, which \\input's the file. Copy tables/*.tex into the thesis
(thesis/thesis/assets/tables/) by hand, like every other generated figure and table.
Refuses to render when a file's sha256 does not match the snapshot's manifest.
"""
import hashlib
import json
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATH_WIDTH = 81  # characters per line in the `render` listing at the full text width

NAMES = {  # column heads, as in the rest of the thesis
    "bm25_word": r"\gls{bm25} words",
    "bm25_3gram_wb": r"\gls{bm25} 3-grams",
    "e5_large_bare": r"\glsxtrshort{e5instruct}",
    "arctic_bare": r"\glsxtrshort{arctic}",
    "e5_large_label~e5_instruct": r"\glsxtrshort{e5instruct}",
    "arctic_bare~arctic_query": r"\glsxtrshort{arctic}",
    "biolord_bare": r"\glsxtrshort{biolord}",
}
# The console's pipelines (frontend src/lib/pipelines.ts DENSE_PIPELINES): what a user of the live system runs.
LATENCY_ORDER = ["bm25_word", "bm25_3gram_wb", "e5_large_label~e5_instruct", "arctic_bare~arctic_query", "biolord_bare"]


def tex(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def ms(x):
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def wrap_path(path):
    """Break only after an '&', each line as full as fits; a parameter is never split."""
    lines, cur = [], ""
    for part in [p + "&" for p in path.split("&")[:-1]] + [path.split("&")[-1]]:
        if cur and len(cur) + len(part) > PATH_WIDTH:
            lines.append(cur)
            cur = ""
        cur += part
    return lines + [cur]


def listing(path):
    return ("\\begin{lstlisting}[style=render, columns=fullflexible, keepspaces=true, aboveskip=12pt, belowskip=0pt]\n"
            + "\n".join(wrap_path(path)) + "\n\\end{lstlisting}\n")


def example_table(ex):
    qs, rets = ex["queries"], ex["retrievers"]
    if len(qs) > 1 and len(rets) > 1:
        raise SystemExit(f"{ex['id']}: several queries AND several retrievers -- no layout for that")
    if len(qs) > 1:
        cols = [(q, rets[0]) for q in qs]
        head = [f"\\textbf{{``{tex(q)}''}}" for q in qs]
        ids = None
    else:
        cols = [(qs[0], r) for r in rets]
        head = [f"\\textbf{{{NAMES.get(r, tex(r))}}}" for r in rets]
        ids = [f"\\texttt{{{tex(r)}}}" for r in rets]
    label = "Queries" if len(qs) > 1 else "Query"
    out = [f"{{\\small\\textbf{{{label}:}} {', '.join(tex(q) for q in qs)}\\par}}\\smallskip",
           "\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabularx}{\\textwidth}{@{}r" + ">{\\raggedright\\arraybackslash}X" * len(cols) + "@{}}",
           "\\toprule",
           "\\textbf{Rank} & " + " & ".join(head) + " \\\\"]
    if ids:
        out.append(" & " + " & ".join(ids) + " \\\\")
    out.append("\\midrule")
    for i in range(ex["limit"]):
        cells = []
        for q, r in cols:
            m = ex["results"][q][r]["matches"]
            cells.append(f"\\textbf{{{tex(m[i]['code'])}}} {tex(m[i]['display'])}" if i < len(m) else "")
        out.append(f"{i + 1} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabularx}"]
    return "\n".join(out) + "\n" + listing(ex["path"])


def latency_table(lat):
    """One row: the live total per retriever (median, 90th percentile in brackets) -- what a user
    waits for. The parts (embedding, search) and the warm model time stay in the data
    (latency.json, warm-embed/), not in the table: on the live system the embedding time is a
    wake-up floor of the idle GPU node, the same for every model (README, ``Why a warm row'')."""
    assert list(lat["raw"]) == LATENCY_ORDER, f"latency columns must be {LATENCY_ORDER}"
    med = {r: statistics.median(t["total"] for t in ts) for r, ts in lat["raw"].items()}
    p90 = {r: sorted(t["total"] for t in ts)[int(0.9 * len(ts))] for r, ts in lat["raw"].items()}
    tot = [f"{ms(med[r])}\\,ms ({ms(p90[r])})" for r in LATENCY_ORDER]
    return "\n".join([
        "\\setlength{\\tabcolsep}{1pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l rrrrr@{}}",  # natural widths, nothing wraps
        "\\toprule",
        " & \\multicolumn{2}{c}{\\textbf{\\gls{bm25}}} & \\multicolumn{3}{c}{\\textbf{Dense}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}",
        " & \\textbf{words} & \\textbf{3-grams} & \\textbf{\\glsxtrshort{e5instruct}} & "
        "\\textbf{\\glsxtrshort{arctic}} & \\textbf{\\glsxtrshort{biolord}} \\\\",
        "\\midrule",
        "Latency & " + " & ".join(tot) + " \\\\",
        "\\bottomrule",
        "\\end{tabular*}",
    ]) + "\n"


def main():
    if len(sys.argv) > 1:
        snap = Path(sys.argv[1]).resolve()
    else:
        snap = sorted(p for p in (HERE / "data").iterdir() if (p / "manifest.json").exists())[-1]
    manifest = json.loads((snap / "manifest.json").read_text())
    for name, want in manifest["sha256"].items():
        got = hashlib.sha256((snap / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{snap.name}/{name}: sha256 {got[:12]} does not match the manifest {want[:12]}")

    st = manifest["state"]
    header = (f"% GENERATED by thesis/figures/live-examples/render.py -- do not edit by hand.\n"
              f"% Snapshot {snap.name} (taken {manifest['taken']}): index {st['index']}, "
              f"frontend {st['frontend']}, v={st['v']}.\n")
    tables = HERE / "tables"
    tables.mkdir(exist_ok=True)
    written = []
    for ex in json.loads((snap / "examples.json").read_text()):
        if ex.get("table"):
            (tables / f"{ex['table']}.tex").write_text(header + example_table(ex))
            written.append(ex["table"])
    if (snap / "latency.json").exists():
        lat = json.loads((snap / "latency.json").read_text())
        if lat.get("table"):
            (tables / f"{lat['table']}.tex").write_text(header + latency_table(lat))
            written.append(lat["table"])
    print(f"rendered {', '.join(written)} from {snap.name}")


if __name__ == "__main__":
    main()
