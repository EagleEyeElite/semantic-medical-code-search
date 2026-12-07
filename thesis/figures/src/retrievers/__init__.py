"""The five retrievers of the thesis: one order, one colour, one marker, one line style.

Every figure that compares retrievers imports this, so they all look the same (rules
below). Order: lexical first, then the dense models from the general to the
medical one; legends, draw order and table columns follow it. Validated palette (dataviz
validate_palette.js): lexical in greys, dense in three hues, each with its own marker, so
identity never rests on colour alone.
"""

from typing import NamedTuple

from thesis_style import CATEGORICAL


# Dense ids = the console's pipelines (frontend src/lib/pipelines.ts DENSE_PIPELINES), each
# model with its recommended query template: e5 on the label field with its instruction,
# Arctic on the bare field with ``query: ``, BioLORD bare without a template.


class Retriever(NamedTuple):
    id: str          # system id in the benchmark's results.jsonl / per-query.jsonl
    label: str       # legend label
    colour: str
    marker: str      # matplotlib / svg_figure marker: s square, D diamond, ^ triangle, o circle
    linestyle: object  # matplotlib dash spec for line plots
    lexical: bool    # BM25: line plots draw its line without markers


RETRIEVERS = [
    Retriever("bm25_word", "BM25 words", "#9a9a9a", "s", (0, (3, 2)), True),
    Retriever("bm25_3gram_wb", "BM25 3-grams", "#000000", "s", "-", True),
    Retriever("e5_large_label_exact~e5_instruct", "e5-large-instruct", CATEGORICAL[2], "D", "-", False),
    Retriever("arctic_bare_exact~arctic_query", "Arctic Embed L v2.0", CATEGORICAL[1], "^", "-", False),
    Retriever("biolord_bare_exact", "BioLORD-2023-M", CATEGORICAL[6], "o", "-", False),
]
