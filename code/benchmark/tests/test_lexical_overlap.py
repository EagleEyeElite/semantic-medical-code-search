"""Analyzer-based lexical overlap: the arithmetic and the guard (no JVM needed)."""

import json

import pytest

from retrieval_benchmark import lexical_overlap as lo

COMMIT = "20317fd274ad971ca64fa1731ad1ebc29b61f707"


def _dataset(tmp_path):
    d = tmp_path / "toy-de"
    (d / "qrels").mkdir(parents=True)
    (d / "corpus.jsonl").write_text(
        json.dumps({"_id": "M54", "title": "Rückenschmerzen", "text": ""}) + "\n"
        + json.dumps({"_id": "I10", "title": "Essentielle Hypertonie", "text": ""}) + "\n",
        encoding="utf-8")
    (d / "queries.jsonl").write_text(
        json.dumps({"_id": "loo-1", "text": "Rückenschmerz",
                    "metadata": {"split": "lookup", "overlap": 0.0}}) + "\n"
        + json.dumps({"_id": "syn-1", "text": "Bluthochdruck",
                      "metadata": {"split": "synonym", "overlap": 0.0}}) + "\n",
        encoding="utf-8")
    (d / "qrels" / "lookup.tsv").write_text("query-id\tcorpus-id\tscore\nloo-1\tM54\t1\n")
    (d / "qrels" / "synonym.tsv").write_text("query-id\tcorpus-id\tscore\nsyn-1\tI10\t1\n")
    (d / "stats.json").write_text(json.dumps({"corpus": 2}))
    return d


# Tokens as the real analyzers produce them (checked against AnalyzeCli at 17419ad).
TOKENS = {
    "Rückenschmerz": {"text_word": {"ruckenschmerz"},
                      "text_gram3_wb": {"_ru", "ruc", "uck", "cke", "ken", "ens", "nsc",
                                        "sch", "chm", "hme", "mer", "erz", "rz_"}},
    "Rückenschmerzen": {"text_word": {"ruckenschmerzen"},
                        "text_gram3_wb": {"_ru", "ruc", "uck", "cke", "ken", "ens", "nsc",
                                          "sch", "chm", "hme", "mer", "erz", "rze", "zen",
                                          "en_"}},
    "Bluthochdruck": {"text_word": {"bluthochdruck"},
                      "text_gram3_wb": {"_bl", "blu", "lut", "uth", "tho", "hoc", "och",
                                        "chd", "hdr", "dru", "ruc", "uck", "ck_"}},
    "Essentielle Hypertonie": {"text_word": {"essentielle", "hypertonie"},
                               "text_gram3_wb": {"_es", "ess", "sse", "sen", "ent", "nti",
                                                 "tie", "iel", "ell", "lle", "le_", "_hy",
                                                 "hyp", "ype", "per", "ert", "rto", "ton",
                                                 "oni", "nie", "ie_"}},
}


def fake_analyze(texts):
    return {k: {f: frozenset(v) for f, v in TOKENS[t].items()} for k, t in texts.items()}


def test_ratio_is_the_share_of_query_tokens_and_the_best_target():
    q = frozenset({"a", "b", "c", "d"})
    assert lo.overlap_ratio(q, [frozenset({"a"}), frozenset({"a", "b"})]) == 0.5
    assert lo.overlap_ratio(frozenset(), [frozenset({"a"})]) == 0.0
    assert lo.overlap_ratio(q, []) == 0.0


def test_compound_is_zero_for_words_but_not_for_padded_3grams(tmp_path):
    rows, summary = lo.compute(_dataset(tmp_path), fake_analyze)
    by_id = {r["_id"]: r for r in rows}
    assert by_id["loo-1"]["bm25_word"] == 0.0
    assert by_id["loo-1"]["bm25_3gram_wb"] == round(12 / 13, 4)
    # "Bluthochdruck" shares no padded 3-gram with the hypertension title.
    assert by_id["syn-1"]["bm25_word"] == 0.0 and by_id["syn-1"]["bm25_3gram_wb"] == 0.0
    assert summary["hist"]["bm25_3gram_wb"]["lookup"]["[0.5,1)"] == 1


def _annotated(tmp_path, monkeypatch):
    d = _dataset(tmp_path)
    monkeypatch.setattr(lo, "analyze", lambda tc, texts: fake_analyze(texts))
    tc = lo.Toolchain(core_lib_commit=COMMIT, core_lib_version="0.2.5",
                      analyze_cli_commit="c16146f", classpath="",
                      describe={"fields": {"text_word": "fp1", "text_gram3_wb": "fp2"},
                                "lucene_version": "10.2.2"})
    lo.annotate(d, tc)
    return d


def test_load_returns_the_sidecar_for_the_index_commit(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    by_axis, prov = lo.load(d, COMMIT)
    assert by_axis["bm25_3gram_wb"]["loo-1"] > 0.5
    assert prov["axes"]["bm25_word"]["field"] == "text_word"
    assert lo.load(d, COMMIT[:8])[1]["core_lib"]["commit"] == COMMIT


def test_load_refuses_another_core_lib(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    with pytest.raises(lo.LexicalOverlapUnavailable, match="no analyzer overlap"):
        lo.load(d, "8dc8c7f0")


def test_load_refuses_an_index_without_a_core_lib_commit(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    with pytest.raises(lo.LexicalOverlapUnavailable, match="does not state"):
        lo.load(d, None)


def test_load_refuses_a_rebuilt_dataset(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    (d / "qrels" / "synonym.tsv").write_text("query-id\tcorpus-id\tscore\nsyn-1\tM54\t1\n")
    with pytest.raises(lo.LexicalOverlapUnavailable, match="another build"):
        lo.load(d, COMMIT)


def test_load_refuses_an_edited_sidecar(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    data = d / lo.SIDECAR_DIR / f"{COMMIT}.jsonl"
    data.write_text(data.read_text().replace('"bm25_3gram_wb": 0.0', '"bm25_3gram_wb": 1.0'))
    with pytest.raises(lo.LexicalOverlapUnavailable, match="edited"):
        lo.load(d, COMMIT)


def test_sidecar_does_not_change_the_dataset_identity(tmp_path, monkeypatch):
    from retrieval_benchmark.datasets import content_digest
    d = _dataset(tmp_path)
    before = content_digest(d)
    monkeypatch.setattr(lo, "analyze", lambda tc, texts: fake_analyze(texts))
    lo.annotate(d, lo.Toolchain(COMMIT, "0.2.5", "c16146f", ""))
    assert content_digest(d) == before


def test_weighted_ratio_discounts_common_tokens():
    common = {'sch': 0.1, 'rue': 3.0, 'uck': 3.0}
    w = lambda t: common.get(t, 1.0)
    q = frozenset({'sch', 'rue', 'uck'})
    only_common = lo.weighted_ratio(q, [frozenset({'sch'})], w)
    assert only_common == round(0.1 / 6.1, 4)
    assert lo.overlap_ratio(q, [frozenset({'sch'})]) == round(1 / 3, 4)
    assert lo.weighted_ratio(frozenset(), [frozenset({'x'})], w) == 0.0


def test_every_axis_has_a_weighted_twin(tmp_path):
    rows, summary = lo.compute(_dataset(tmp_path), fake_analyze)
    assert set(rows[0]) == {'_id', 'split', 'bm25_word', 'bm25_word_w',
                            'bm25_3gram_wb', 'bm25_3gram_wb_w'}
    assert set(summary['hist']) == {'bm25_word', 'bm25_word_w', 'bm25_3gram_wb', 'bm25_3gram_wb_w'}


def test_loinc_notation_is_split_into_words():
    from retrieval_benchmark.concept import Concept
    from retrieval_benchmark.sources.loinc import split_notation
    c = Concept(code='718-7', preferred='Hämoglobin [Masse/Volumen] in Blut',
                synonyms=['Hämoglobin:MCnc:Pt:Bld:Qn'], kind='loinc')
    assert split_notation({'718-7': c})['718-7'].synonyms == ['Hämoglobin MCnc Pt Bld Qn']


def test_distribution_is_every_query_per_split_through_the_same_guard(tmp_path, monkeypatch):
    d = _annotated(tmp_path, monkeypatch)
    dist = lo.distribution(d, COMMIT)
    by_axis, _ = lo.load(d, COMMIT)
    assert set(dist) == {"lookup", "synonym"}
    assert dist["lookup"]["bm25_3gram_wb"] == [by_axis["bm25_3gram_wb"]["loo-1"]]
    assert dist["synonym"]["bm25_word"] == [0.0]
    assert set(dist["lookup"]) == {"bm25_word", "bm25_word_w", "bm25_3gram_wb", "bm25_3gram_wb_w"}
    with pytest.raises(lo.LexicalOverlapUnavailable):
        lo.distribution(d, "8dc8c7f0")
