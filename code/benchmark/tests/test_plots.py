"""The published figures: what each one draws, not how it looks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plots  # noqa: E402


def _row(ds, split, system, ndcg):
    return {"dataset": ds, "split": split, "system": system, "ndcg@10": ndcg}


def test_histogram_area_is_the_share_between_and_the_whole_is_one():
    total = 10
    inner = [0.1, 0.1, 0.3, 0.55, 0.9, 0.99]          # six of ten strictly between
    centres, dens = plots._histogram(inner, total)
    width = 1 / plots.DENSITY_BINS
    assert len(centres) == plots.DENSITY_BINS
    assert float((dens * width).sum()) == pytest.approx(0.6)
    # with 3 at 0 and 1 at 1, every query is accounted for
    assert float((dens * width).sum()) + 3 / total + 1 / total == pytest.approx(1.0)
    # not smoothed: a bin holds exactly what fell into it
    assert int(round(dens[int(0.1 * plots.DENSITY_BINS)] * width * total)) == 2


def test_overlap_density_states_the_point_masses_and_draws_every_dataset(tmp_path):
    values = {"datasets": {
        "icd10gm-de": {"lookup": {"bm25_3gram_wb": [0.0, 0.0, 0.3, 0.5, 1.0]},
                       "synonym": {"bm25_3gram_wb": [0.2, 0.4, 0.6]}},
        "icf-de": {"synonym": {"bm25_3gram_wb": [0.1, 0.15, 0.3]}},
    }}
    out = tmp_path / "d.svg"
    assert plots.plot_overlap_density(values, out, "bm25_3gram_wb")
    svg = out.read_text()
    assert "icd10gm-de" in svg and "icf-de" in svg
    assert "lookup: 5 queries · area 40% · 40% at 0 · 20% at 1" in svg
    assert "synonym: 3 queries · area 100% · 0% at 0 · 0% at 1" in svg


def test_overlap_density_is_not_drawn_for_an_axis_no_dataset_has(tmp_path):
    values = {"datasets": {"icf-de": {"synonym": {"bm25_word": [0.1, 0.2]}}}}
    assert not plots.plot_overlap_density(values, tmp_path / "d.svg", "bm25_3gram_wb")
    assert not plots.plot_overlap_density({}, tmp_path / "d.svg", "bm25_word")


def test_model_comparison_draws_the_lexical_retrievers_and_the_bare_fields_only(tmp_path):
    rows = {}
    for system, v in [("bm25_word", 0.2), ("bm25_3gram_wb", 0.3), ("biolord_bare_exact", 0.5),
                      ("biolord_exact", 0.6), ("biolord_bare", 0.49), ("arctic_bare_exact", 0.4)]:
        r = _row("icd10gm-de", "synonym", system, v)
        rows[(r["dataset"], r["split"], r["system"])] = r
    out = tmp_path / "m.svg"
    assert plots.plot_models(rows, out)
    svg = out.read_text()
    assert "4 retrievers" in svg
    assert "BioLORD-2023-M · bare" in svg and "Arctic-Embed-L v2 · bare" in svg
    # The templated field and the graph's row are not drawn.
    assert "0.600" not in svg and "0.490" not in svg
    assert "0.500" in svg and "0.200" in svg


def test_overlap_fine_draws_the_bins_it_has_enough_queries_for(tmp_path):
    fine = {"bm25_3gram_wb_w": {
        "width": 0.05,
        "zero": {"n": 30, "hits@10": 0.0},
        "one": {"n": 3, "hits@10": 1.0},          # too few: not drawn
        "bins": [{"lo": 0.1, "n": 40, "hits@10": 0.5}, {"lo": 0.5, "n": 12, "hits@10": 0.9}],
    }}
    rows = {}
    for system in ("bm25_3gram_wb", "biolord_exact"):
        r = {"dataset": "icd10gm-de", "split": "synonym", "system": system, "ndcg@10": 0.3,
             "overlap_fine": fine}
        rows[("icd10gm-de", "synonym", system)] = r
    out = tmp_path / "f.svg"
    assert plots.plot_overlap_fine(rows, out)
    svg = out.read_text()
    assert "continuous" in svg and "icd10gm-de / synonym" in svg
    assert not plots.plot_overlap_fine({}, tmp_path / "none.svg")


def test_snapshot_digest_is_order_free_and_moves_with_a_snapshot():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import sweep

    a = {"x": {"version": "1", "csv_sha256": "aa"}, "y": {"version": "2", "csv_sha256": "bb"}}
    b = dict(reversed(list(a.items())))
    assert sweep.snapshots_sha256(a) == sweep.snapshots_sha256(b)
    assert sweep.snapshots_sha256(a) != sweep.snapshots_sha256({**a, "y": {"version": "2", "csv_sha256": "bc"}})
    # The frontend's bake computes the same string; this pins it.
    import hashlib
    assert sweep.snapshots_sha256(a) == hashlib.sha256(b"x\t1\taa\ny\t2\tbb\n").hexdigest()


def test_a_query_template_row_is_its_retriever_s_scan_named_with_its_template():
    """v0.2.11 publishes `arctic_bare_exact~arctic_query` beside the bare query:
    the same model, field and mode, kept in the published figures, its own label."""
    row = "arctic_bare_exact~arctic_query"
    assert plots.decompose(row) == plots.decompose("arctic_bare_exact")
    rows = {("icd10gm-de", "lookup", row): _row("icd10gm-de", "lookup", row, 0.5)}
    assert plots.published_rows(rows)[0] == rows
    assert plots.label_of(row).endswith("query: arctic_query")
    assert plots.label_of(row) != plots.label_of("arctic_bare_exact")
    order = sorted([row, "arctic_bare_exact", "arctic_exact"], key=plots.system_sort_key)
    assert order.index(row) == order.index("arctic_bare_exact") + 1
