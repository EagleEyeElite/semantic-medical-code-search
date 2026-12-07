"""The renderer, as tables a reader can follow (the thesis's template tables).

From core-lib's checkout (its own environment does not install the package):

    PYTHONPATH=src uv run python -m semsearch_embedding.tables            # Markdown
    PYTHONPATH=src uv run python -m semsearch_embedding.tables --latex    # LaTeX (booktabs)
    PYTHONPATH=src uv run python -m semsearch_embedding.tables --latex --only profiles

One worked example runs through every table -- the same concept as a
document and the same query -- so each row shows the template AND the exact
text the model receives. Generated from render.py, so the thesis cannot drift
from what the index and the embed service run.
"""

from __future__ import annotations

import argparse
import sys

from semsearch_embedding import render
from semsearch_embedding.render import (
    DOCUMENT_TEMPLATES,
    PROFILES,
    QUERY_TEMPLATES,
    Ingredients,
    Side,
)

SNOMED = "http://snomed.info/sct"
_S = render.SYSTEMS[SNOMED]

#: The worked example: one German SNOMED CT designation, and a query for it.
DOCUMENT = Ingredients(
    "Myokardinfarkt",
    Side.DOCUMENT,
    language="de",
    system=_S["label"],
    system_name=_S["name"],
    system_title_de=_S["title_de"],
    system_title_en=_S["title_en"],
    kind="Default",
    tag="disorder",
    tag_de="Erkrankung",
    synonyms=("Herzinfarkt", "Herzmuskelinfarkt"),
)
QUERY = render.query("Herzinfarkt", SNOMED)

SLOTS = [
    ("text", "the designation (document) or the typed query"),
    ("system", "the code system's short label"),
    ("system_name", "the code system's name in the concept sentence"),
    ("system_title_de", "what the code system is for, German"),
    ("system_title_en", "what the code system is for, English"),
    ("kind", "the designation's kind: Default or Synonym"),
    ("tag", "the concept's type (SNOMED's semantic tag), English"),
    ("tag_de", "the same, German"),
    ("synonyms", "the concept's other designations, comma-separated"),
]

MODELS = [
    (render.BIOLORD, "BioLORD-2023-M"),
    (render.E5, "multilingual-e5-large-instruct"),
    (render.ARCTIC, "arctic-embed-l-v2.0"),
]

#: Templates a reader of the thesis needs; the rest are experiment controls.
MAIN_DOCUMENT = ["bare", "templated", "label", "label_syn", "templated_syn"]
MAIN_QUERY = ["bare", "e5_instruct", "arctic_query", "label"]


def slots_rows():
    return [(f"{{{name}}}", meaning, DOCUMENT.slots()[name]) for name, meaning in SLOTS]


def template_rows(templates, names, example):
    rows = []
    for name in names:
        t = templates[name]
        rows.append((name, t.text_for(example.language), t.fill(example), t.description))
    return rows


def profile_rows():
    rows = []
    for profile in PROFILES.values():
        for model, short in MODELS:
            q, d = profile.templates(model)
            rows.append((profile.name, short, q.name, q.fill(QUERY), d.name, d.fill(DOCUMENT)))
    return rows


# -- Markdown ----------------------------------------------------------------------


def _md_cell(s: str) -> str:
    return "`" + s.replace("\n", "⏎").replace("|", "\\|") + "`" if s else "—"


def md_table(header, rows, code_cols):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [_md_cell(c) if i in code_cols else c.replace("|", "\\|") for i, c in enumerate(r)]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def markdown(only):
    parts = []
    if only in (None, "levels"):
        parts.append(
            "### How a text is rendered\n\n"
            "`text = Profile.template(model, side).fill(Ingredients)`\n\n"
            "1. **Ingredients**: what is known about one text (below).\n"
            "2. **Template**: text with `{slots}`; a `[segment]` is dropped when a slot "
            "in it is empty.\n"
            "3. **Profile**: per model, one template for queries, one for documents.\n\n"
            f"Example: the document *{DOCUMENT.text}* (SNOMED CT, German) and the "
            f"query *{QUERY.text}*, searched in SNOMED CT."
        )
    if only in (None, "slots"):
        parts.append("### Ingredients\n\n" + md_table(
            ["slot", "meaning", "example"], slots_rows(), {0, 2}))
    if only in (None, "documents"):
        parts.append("### Document templates\n\n" + md_table(
            ["name", "template", "rendered", "note"],
            template_rows(DOCUMENT_TEMPLATES, MAIN_DOCUMENT, DOCUMENT), {1, 2}))
    if only in (None, "queries"):
        parts.append("### Query templates\n\n" + md_table(
            ["name", "template", "rendered", "note"],
            template_rows(QUERY_TEMPLATES, MAIN_QUERY, QUERY), {1, 2}))
    if only in (None, "profiles"):
        parts.append("### Profiles\n\n" + md_table(
            ["profile", "model", "query template", "query as embedded",
             "document template", "document as embedded"],
            profile_rows(), {3, 5}))
    return "\n\n".join(parts) + "\n"


# -- LaTeX -------------------------------------------------------------------------

_TEX = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
    "$": r"\$", "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\^{}",
}


def tex(s: str) -> str:
    return "".join(_TEX.get(c, c) for c in s)


def _tex_code(s: str) -> str:
    if not s:
        return "--"
    # e5's instruction ends its first line: show the break the model sees.
    return r"\texttt{" + tex(s).replace("\n", r"$\hookleftarrow$\allowbreak ") + "}"


def tex_table(caption, label, spec, header, rows, code_cols):
    out = [
        r"\begin{table}[htbp]", r"\centering\small",
        rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\begin{{tabularx}}{{\textwidth}}{{{spec}}}", r"\toprule",
        " & ".join(rf"\textbf{{{tex(h)}}}" for h in header) + r" \\", r"\midrule",
    ]
    previous = None
    for r in rows:
        cells = [_tex_code(c) if i in code_cols else tex(c) for i, c in enumerate(r)]
        if previous is not None and r[0] != previous and label.endswith("profiles"):
            out.append(r"\midrule")
        previous = r[0]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    return "\n".join(out)


def latex(only):
    parts = [
        "% Generated by python -m semsearch_embedding.tables --latex; do not edit.\n"
        "% Needs \\usepackage{booktabs,tabularx,array,amssymb}."
    ]
    example = (f"Example: the document \\emph{{{tex(DOCUMENT.text)}}} (SNOMED CT, German), "
               f"the query \\emph{{{tex(QUERY.text)}}}.")
    if only in (None, "slots"):
        parts.append(tex_table(
            "Ingredients: what a template may use about one text. " + example,
            "tab:render-slots", "l>{\\raggedright\\arraybackslash}Xl", ["slot", "meaning", "example"], slots_rows(), {0, 2}))
    if only in (None, "documents"):
        rows = [r[:3] for r in template_rows(DOCUMENT_TEMPLATES, MAIN_DOCUMENT, DOCUMENT)]
        parts.append(tex_table(
            "Document templates. A bracketed segment is dropped when a slot in it is "
            "empty. " + example,
            "tab:render-documents", "l>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X",
            ["name", "template", "rendered"], rows, {1, 2}))
    if only in (None, "queries"):
        rows = [r[:3] for r in template_rows(QUERY_TEMPLATES, MAIN_QUERY, QUERY)]
        parts.append(tex_table(
            "Query templates. " + example, "tab:render-queries",
            "l>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X",
            ["name", "template", "rendered"], rows, {1, 2}))
    if only in (None, "profiles"):
        rows = [(p, m, q, d) for p, m, q, _, d, _ in profile_rows()]
        parts.append(tex_table(
            "Profiles: per model, the query template and the document template.",
            "tab:render-profiles", "l>{\\raggedright\\arraybackslash}Xll", ["profile", "model", "query", "document"],
            rows, {2, 3}))
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--latex", action="store_true", help="LaTeX instead of Markdown")
    p.add_argument("--only", choices=["levels", "slots", "documents", "queries", "profiles"])
    args = p.parse_args(argv)
    sys.stdout.write(latex(args.only) if args.latex else markdown(args.only))


if __name__ == "__main__":
    main()
