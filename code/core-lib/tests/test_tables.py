"""The thesis tables are generated from the templates the system runs."""

from semsearch_embedding import tables
from semsearch_embedding.render import BEST, E5


def test_every_table_renders_in_both_formats():
    md, tex = tables.markdown(None), tables.latex(None)
    assert "| best | multilingual-e5-large-instruct |" in md
    assert r"\label{tab:render-profiles}" in tex


def test_the_rendered_column_is_what_the_model_receives():
    rows = {(p, m): (qr, dr) for p, m, _, qr, _, dr in tables.profile_rows()}
    q, d = rows[("best", "multilingual-e5-large-instruct")]
    assert q == BEST.render(E5, tables.QUERY)
    assert d == "Myokardinfarkt | SNOMED CT"


def test_latex_escapes_the_template_syntax():
    assert tables.tex("{system_name}_x & 50%") == r"\{system\_name\}\_x \& 50\%"
