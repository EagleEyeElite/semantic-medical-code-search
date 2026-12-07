"""The ANN control: the graph against the exhaustive scan, and the gate on it.

Since 2026-09-21 the sweep publishes the exhaustive rows and measures the graph
only as a control pair (biolord_bare beside biolord_bare_exact on snomed-de and
ops-de). These pin down the three things that make that a control rather than
a decoration: which rows are swept for which dataset, how a pair is judged,
and that a control which did not run fails rather than passes.
"""

import importlib.util
from pathlib import Path

from retrieval_benchmark.eval import ann_control

SWEEP = Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"


def _sweep_module():
    spec = importlib.util.spec_from_file_location("sweep_selection_under_test", SWEEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SERVED = [
    "bm25_word", "bm25_3gram_wb",
    "biolord_bare", "biolord_bare_exact", "biolord", "biolord_exact",
    "arctic_bare", "arctic_bare_exact", "arctic", "arctic_exact",
]


class Args:
    def __init__(self, vector_rows="exact", ann_control=("biolord_bare",),
                 ann_control_datasets=("snomed-de", "ops-de")):
        self.vector_rows = vector_rows
        self.ann_control = list(ann_control)
        self.ann_control_datasets = list(ann_control_datasets)


def _row(dataset, split, system, **metrics):
    base = {m: 0.5 for m in ann_control.METRICS}
    base.update(metrics)
    return {"dataset": dataset, "split": split, "system": system, **base}


# --- selection ---------------------------------------------------------------


def test_exact_rows_everywhere_and_the_ann_twin_only_on_the_control_datasets():
    sweep = _sweep_module()
    args = Args()
    assert sweep.select_systems(SERVED, "icd10gm-de", args) == [
        "bm25_word", "bm25_3gram_wb",
        "biolord_bare_exact", "biolord_exact",
        "arctic_bare_exact", "arctic_bare_exact~arctic_query",
        "arctic_exact", "arctic_exact~arctic_query",
    ]
    on_control = sweep.select_systems(SERVED, "snomed-de", args)
    assert "biolord_bare" in on_control
    assert "biolord" not in on_control and "arctic_bare" not in on_control
    # In the deployment's own order, the control's ANN id beside its twin.
    assert on_control.index("biolord_bare") < on_control.index("biolord_bare_exact")


def test_ann_rows_everywhere_still_carry_the_control_pair_s_exact_twin():
    """The mirror image: a run that wants the graph's numbers everywhere still
    has to prove the graph against the scan somewhere."""
    sweep = _sweep_module()
    chosen = sweep.select_systems(SERVED, "ops-de", Args(vector_rows="ann"))
    assert "biolord_bare_exact" in chosen and "arctic_exact" not in chosen
    elsewhere = sweep.select_systems(SERVED, "icf-de", Args(vector_rows="ann"))
    assert not any(s.endswith("_exact") for s in elsewhere)


def test_each_arctic_and_e5_scan_is_swept_once_more_with_its_query_template():
    """v0.2.11's published rows: the query side each console card uses, on
    all three fields of the model; never on an ANN id, never for BioLORD."""
    sweep = _sweep_module()
    served = SERVED + ["e5_large_bare_exact", "e5_large_label_exact", "e5_large_exact",
                       "arctic_label_exact"]
    chosen = sweep.select_systems(served, "icd10gm-de", Args())
    assert [s for s in chosen if "~" in s] == [
        "arctic_bare_exact~arctic_query", "arctic_exact~arctic_query",
        "e5_large_bare_exact~e5_instruct", "e5_large_label_exact~e5_instruct",
        "e5_large_exact~e5_instruct", "arctic_label_exact~arctic_query",
    ]
    assert chosen.index("arctic_bare_exact~arctic_query") == chosen.index("arctic_bare_exact") + 1
    assert sweep.query_template_rows("arctic_bare") == []
    assert sweep.query_template_rows("biolord_bare_exact") == []


def test_all_is_every_id_the_deployment_serves():
    sweep = _sweep_module()
    assert sweep.select_systems(SERVED, "icf-de", Args(vector_rows="all")) == SERVED


def test_a_control_the_deployment_does_not_serve_is_not_invented():
    """SapBERT is unavailable on stage; asking for it as the control adds
    nothing, and the missing pair is what check() reports."""
    sweep = _sweep_module()
    chosen = sweep.select_systems(SERVED, "snomed-de", Args(ann_control=("sapbert_bare",)))
    assert "sapbert_bare" not in chosen and "sapbert_bare_exact" not in chosen


# --- the verdict -------------------------------------------------------------


def test_a_pair_within_the_tolerance_on_every_metric_passes():
    rows = [
        _row("ops-de", "lookup", "biolord_bare", **{"recall@100": 0.9944}),
        _row("ops-de", "lookup", "biolord_bare_exact", **{"recall@100": 0.9946}),
    ]
    record = ann_control.check(rows, tolerance=0.005)
    assert record["ok"]
    (pair,) = record["pairs"]
    assert pair["deltas"]["recall@100"] == -0.0002
    assert pair["max_abs_delta"] == 0.0002


def test_one_metric_outside_the_tolerance_fails_the_pair():
    """recall@100 alone: a beam that covers depth 10 and not depth 100 is the
    failure the gate exists for, and the headline metric would not show it."""
    rows = [
        _row("ops-de", "lookup", "e5_small", **{"recall@100": 0.9556}),
        _row("ops-de", "lookup", "e5_small_exact", **{"recall@100": 0.9738}),
    ]
    record = ann_control.check(rows, tolerance=0.005)
    assert not record["ok"]
    assert "FAIL" in ann_control.explain(record)


def test_only_the_expected_pairs_decide_the_verdict():
    """A --vector-rows all run carries fifty pairs; e5_small sitting 0.018 off
    its scan is a finding about that field, not a broken graph."""
    rows = [
        _row("ops-de", "lookup", "biolord_bare"),
        _row("ops-de", "lookup", "biolord_bare_exact"),
        _row("ops-de", "lookup", "e5_small", **{"recall@100": 0.9556}),
        _row("ops-de", "lookup", "e5_small_exact", **{"recall@100": 0.9738}),
    ]
    record = ann_control.check(rows, tolerance=0.005, expected={"biolord_bare": ["ops-de"]})
    assert record["ok"]
    by_ann = {p["ann"]: p for p in record["pairs"]}
    assert by_ann["biolord_bare"]["control"] and by_ann["biolord_bare"]["ok"]
    assert not by_ann["e5_small"]["control"] and not by_ann["e5_small"]["ok"]
    assert "off  ops-de/lookup: e5_small" in ann_control.explain(record)


def test_a_control_that_did_not_run_fails_rather_than_passes():
    rows = [
        _row("ops-de", "lookup", "biolord_bare"),
        _row("ops-de", "lookup", "biolord_bare_exact"),
    ]
    record = ann_control.check(
        rows, tolerance=0.005, expected={"biolord_bare": ["ops-de", "snomed-de"]})
    assert not record["ok"]
    assert record["missing"] == [{"ann": "biolord_bare", "dataset": "snomed-de"}]
    assert "snomed-de: biolord_bare and biolord_bare_exact were not both measured" in (
        ann_control.explain(record))


def test_a_twin_that_errored_is_a_missing_pair_not_a_passing_one():
    rows = [
        _row("snomed-de", "synonym", "biolord_bare"),
        {"dataset": "snomed-de", "split": "synonym", "system": "biolord_bare_exact",
         "error": "RuntimeError: the batch failed"},
    ]
    assert ann_control.pairs_of(rows) == []
    assert not ann_control.check(rows)["ok"]


def test_no_pair_at_all_is_a_failure():
    rows = [_row("snomed-de", "synonym", "biolord_bare_exact")]
    record = ann_control.check(rows)
    assert not record["ok"]
    assert "no ANN retriever was measured beside its _exact twin" in ann_control.explain(record)


def test_the_default_control_is_every_ann_retriever_the_console_offers():
    # The frontend lists the ANN retrievers only (2026-11-10): each of them is
    # held to its scan, and none of them is an exact id.
    assert not any(ann_control.is_exact(r) for r in ann_control.DEFAULT_CONTROL)
    for model in ("biolord", "arctic", "e5_large"):
        for field in (f"{model}_bare", f"{model}_label", model):
            assert field in ann_control.DEFAULT_CONTROL
    # The largest corpus of each language direction is in the control.
    for dataset in ("snomed-de", "snomed-en", "snomed-de2en", "snomed-en2de", "ops-de"):
        assert dataset in ann_control.DEFAULT_CONTROL_DATASETS
    # Still fails the beam of 40 (0.019 off its scan).
    assert ann_control.DEFAULT_TOLERANCE < 0.019
