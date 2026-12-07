"""Offline tests for the BEIR builder (synthetic Concepts, no jar / no network)."""

from __future__ import annotations

import json
from pathlib import Path

from retrieval_benchmark.beir import LOOKUP, SYNONYM, build_dataset
from retrieval_benchmark.concept import Concept


def _concepts() -> dict[str, Concept]:
    return {
        # assignable leaf codes (corpus)
        "E11": Concept("E11", "Diabetes mellitus, Typ 2", ["Zuckerkrankheit"],
                       kind="category", parent="E10-E14"),
        "E11.0": Concept("E11.0", "Diabetes mellitus, Typ 2: Mit Koma", [],
                         kind="category", parent="E11"),
        "I20.0": Concept("I20.0", "Instabile Angina pectoris", ["Crescendoangina"],
                         kind="category"),
        # a non-corpus concept (block) — must be excluded and its synonyms ignored
        "E10-E14": Concept("E10-E14", "Diabetes mellitus", ["Stoffwechsel"], kind="block"),
    }


def _load(out: Path):
    corpus = [json.loads(l) for l in (out / "corpus.jsonl").read_text().splitlines()]
    queries = [json.loads(l) for l in (out / "queries.jsonl").read_text().splitlines()]
    return corpus, queries


def test_corpus_filtering_and_inclusion_split(tmp_path):
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"})

    corpus, queries = _load(out)
    ids = {c["_id"] for c in corpus}
    assert ids == {"E11", "E11.0", "I20.0"}          # block excluded
    # corpus text is held out: only the preferred title, empty text
    assert all(c["text"] == "" for c in corpus)
    # synonym-split queries came from the corpus concepts' synonyms
    texts = {q["text"] for q in queries}
    assert "Zuckerkrankheit" in texts and "Crescendoangina" in texts
    assert "Stoffwechsel" not in texts               # from the excluded block
    assert stats.queries[SYNONYM] == 2 and stats.queries.get(LOOKUP, 0) == 0
    assert all(q["metadata"]["split"] == SYNONYM for q in queries)


def test_index_split_ancestor_fallback(tmp_path):
    out = tmp_path / "ds"
    # E11.01 is post-coordinated / absent -> should map to ancestor E11.0; ZZZ.9 -> dropped
    pairs = [("E11.01", "Diabetes Typ 2 mit Koma, entgleist"), ("ZZZ.9", "nonsense")]
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"},
                          index_pairs=pairs, ancestor_fallback=True)

    assert stats.queries[LOOKUP] == 1
    assert stats.ancestor_mapped[LOOKUP] == 1
    assert stats.dropped_no_target[LOOKUP] == 1

    qrels = (out / "qrels" / "lookup.tsv").read_text().splitlines()
    assert qrels[0] == "query-id\tcorpus-id\tscore"
    assert any(row.split("\t")[1] == "E11.0" for row in qrels[1:])  # remapped target


def test_no_ancestor_fallback_drops(tmp_path):
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"},
                          index_pairs=[("E11.01", "x")], ancestor_fallback=False)
    assert stats.queries.get(LOOKUP, 0) == 0
    assert stats.dropped_no_target[LOOKUP] == 1
    assert not (out / "qrels" / "lookup.tsv").exists()  # empty split removed


def test_test_split_aliases_the_primary_split(tmp_path):
    """`test` must be the index split when it exists — not a union of both."""
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"},
                          index_pairs=[("I20.0", "Herzenge")])

    assert stats.primary_split == LOOKUP
    test_rows = (out / "qrels" / "test.tsv").read_text().splitlines()[1:]
    lookup_rows = (out / "qrels" / "lookup.tsv").read_text().splitlines()[1:]
    assert test_rows == lookup_rows
    # the inclusion queries exist, but are NOT in `test`
    assert stats.queries[SYNONYM] == 2
    assert len(test_rows) == 1


def test_test_split_falls_back_to_inclusion(tmp_path):
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"})
    assert stats.primary_split == SYNONYM
    test_rows = (out / "qrels" / "test.tsv").read_text().splitlines()[1:]
    assert len(test_rows) == 2


def test_trivial_exact_title_queries_are_dropped(tmp_path):
    """A query that restates its target's preferred label is a free lexical hit."""
    out = tmp_path / "ds"
    pairs = [
        ("I20.0", "Instabile Angina pectoris"),   # == the preferred label -> drop
        ("I20.0", "instabile ANGINA PECTORIS"),   # same, case-insensitive -> drop
        ("I20.0", "Herzenge"),                    # genuine -> keep
    ]
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"}, index_pairs=pairs)

    _, queries = _load(out)
    lookup_texts = {q["text"] for q in queries if q["metadata"]["split"] == LOOKUP}
    assert lookup_texts == {"Herzenge"}
    assert stats.queries[LOOKUP] == 1
    assert stats.exact_title_dropped[LOOKUP] == 1  # both spellings collapse to one key


def test_keep_trivial_opt_out(tmp_path):
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"},
                          index_pairs=[("I20.0", "Instabile Angina pectoris")],
                          keep_trivial=True)
    assert stats.queries[LOOKUP] == 1
    assert stats.exact_title_dropped[LOOKUP] == 0


def test_shared_query_strings_are_reported(tmp_path):
    """The splits are not disjoint; the overlap must be visible in stats."""
    out = tmp_path / "ds"
    stats = build_dataset(_concepts(), out, corpus_kinds={"category"},
                          index_pairs=[("E11", "Zuckerkrankheit"), ("I20.0", "Herzenge")])
    assert stats.shared_query_strings == 1
    assert json.loads((out / "stats.json").read_text())["shared_query_strings"] == 1


def test_ancestor_context_in_corpus_text(tmp_path):
    """Fragment leaf labels (OPS/ICF) need their parent to be representable."""
    out = tmp_path / "ds"
    build_dataset(_concepts(), out, corpus_kinds={"category"}, context=2)

    corpus, _ = _load(out)
    by_id = {c["_id"]: c for c in corpus}
    # E11.0 -> parent E11 -> grandparent E10-E14, outermost first
    assert by_id["E11.0"]["text"] == "Diabetes mellitus > Diabetes mellitus, Typ 2"
    # no recorded parent and no in-map code prefix -> no context, never a crash
    assert by_id["I20.0"]["text"] == ""
    # titles are untouched by context
    assert by_id["E11.0"]["title"] == "Diabetes mellitus, Typ 2: Mit Koma"


def test_ancestor_context_falls_back_to_code_trimming(tmp_path):
    """Sources without a parent link still get context on hierarchical codes."""
    concepts = {
        "5-812": Concept("5-812", "Arthroskopische Operation am Gelenkknorpel", kind="block"),
        "5-812.5": Concept("5-812.5", "Mit primaerem Wundverschluss", kind="category"),
    }
    out = tmp_path / "ds"
    build_dataset(concepts, out, corpus_kinds={"category"}, context=1)
    corpus, _ = _load(out)
    assert corpus[0]["text"] == "Arthroskopische Operation am Gelenkknorpel"
