"""run_verdict: a run is fit to publish, or it says why not -- and the verdict
travels with the published manifest."""

import json

from retrieval_benchmark.run_verdict import main, verdict

GOOD = {
    "execution": "search-service",
    "benchmark": {"dirty": False},
    "run": {"through_ingress": False},
    "compatibility": {"icd10gm-de": {"compatible": True, "overridden": False}},
    "ann_control": {"ok": True, "tolerance": 0.005, "pairs": []},
}


def test_a_clean_run_is_ok():
    assert verdict(GOOD) == {"ok": True, "problems": [], "published_anyway": False,
                             "checked_by": "retrieval-benchmark run_verdict"}


def test_each_reason_is_named():
    bad = {**GOOD, "benchmark": {"dirty": True, "dirty_files": ["sweep.py"]},
           "run": {"through_ingress": True},
           "compatibility": {"a": {"overridden": True}, "b": {"compatible": False}},
           "ann_control": {"ok": False, "tolerance": 0.005,
                           "pairs": [{"dataset": "ops-de", "split": "lookup", "ann": "biolord_bare", "ok": False}],
                           "missing": [{"dataset": "snomed-de", "ann": "biolord_bare"}]}}
    p = verdict(bad)["problems"]
    assert len(p) == 5
    assert any("dirty" in x for x in p) and any("route" in x for x in p)
    assert any("a: index compatibility was overridden" in x for x in p)
    assert any("outside: ops-de/lookup" in x and "not measured: snomed-de" in x for x in p)


def test_a_service_run_without_a_control_is_not_ok():
    m = {k: v for k, v in GOOD.items() if k != "ann_control"}
    assert not verdict(m)["ok"]


def test_the_verdict_is_written_into_the_manifest(tmp_path):
    src, out = tmp_path / "m.json", tmp_path / "out.json"
    src.write_text(json.dumps({**GOOD, "run": {"through_ingress": True}}))
    assert main([str(src), "--write", str(out)]) == 1
    assert main([str(src), "--write", str(out), "--anyway"]) == 0
    v = json.loads(out.read_text())["verdict"]
    assert v["ok"] is False and v["published_anyway"] is True
