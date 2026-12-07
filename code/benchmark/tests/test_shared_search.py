"""scripts/shared-search.py: the row it writes from the sweep's ranks and the shared ones,
and plots.py's figure of it."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import plots  # noqa: E402

_spec = importlib.util.spec_from_file_location("shared_search", SCRIPTS / "shared-search.py")
shared_search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared_search)


def _row(filtered, shared, key=("icd10gm-de", "lookup", "biolord_bare_exact")):
    sweep_row = {"ndcg@10": 0.5, "recall@100": 0.9, "sample_queries": 4, "limit": 100}
    result = SimpleNamespace(ndcg={"NDCG@10": 0.25}, recall={"Recall@100": 0.8})
    return shared_search.row_for(key, sweep_row, filtered, result, shared)


def test_dropped_out_is_the_share_of_the_filtered_top10_that_leaves_it():
    filtered = {"a": 1, "b": 3, "c": 12, "d": None}
    shared = {"a": 2, "b": 11, "c": 40, "d": None}
    r = _row(filtered, shared)
    assert r["filtered"]["hits@10"] == 0.5 and r["shared"]["hits@10"] == 0.25
    assert r["filtered_top10"] == 2 and r["dropped_out_of_top10"] == 1
    assert r["share_dropped"] == 0.5
    # with ranks that only get worse, the relative Hits@10 loss is the share dropped
    assert r["relative"]["hits@10"] == pytest.approx(-r["share_dropped"])
    assert r["relative"]["ndcg@10"] == -0.5
    assert r["ranks_improved"] == 0
    assert r["filtered"]["ndcg@10"] == 0.5 and r["shared"]["ndcg@10"] == 0.25
    assert r["systems"] == shared_search.SYSTEMS


def test_a_rank_that_improved_is_counted_and_a_code_gone_from_the_top_100_has_dropped():
    r = _row({"a": 5, "b": 2}, {"a": 3, "b": None})
    assert r["ranks_improved"] == 1
    assert r["dropped_out_of_top10"] == 1


def test_other_queries_than_the_sweep_asked_are_refused():
    with pytest.raises(SystemExit):
        _row({"a": 1}, {"b": 1})


def test_the_shared_search_covers_both_systems_and_both_splits():
    assert shared_search.SYSTEMS == ["http://fhir.de/CodeSystem/bfarm/icd-10-gm", "http://snomed.info/sct"]
    assert [d for d, _ in shared_search.SPLITS] == ["icd10gm-de", "snomed-de"]


def test_the_figure_draws_every_split_and_retriever(tmp_path):
    rows = []
    for ds, split in shared_search.SPLITS:
        for s in shared_search.RETRIEVERS:
            rows.append({"dataset": ds, "split": split, "system": s,
                         "filtered": {"hits@10": 0.7}, "shared": {"hits@10": 0.48}})
    path = tmp_path / "shared-search.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "shared-search.svg"
    assert plots.plot_shared(path, out)
    svg = out.read_text()
    assert "icd10gm-de / lookup" in svg and "snomed-de / synonym" in svg
    assert "BioLORD-2023-M" in svg and "BM25 3-grams (padded)" in svg
    assert "0.48" in svg and "0.70" in svg


def test_no_figure_without_the_file(tmp_path):
    assert not plots.plot_shared(tmp_path / "absent.jsonl", tmp_path / "x.svg")
