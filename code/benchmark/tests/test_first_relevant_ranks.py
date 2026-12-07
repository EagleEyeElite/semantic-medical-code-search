from retrieval_benchmark.eval.runner import first_relevant_ranks


def test_the_rank_of_the_first_relevant_document_or_none():
    results = {
        "q1": {"a": 0.9, "b": 0.8, "c": 0.7},   # gold at 2
        "q2": {"a": 0.9, "b": 0.8},             # gold not returned
        "q3": {"x": 0.1, "y": 0.5},             # gold at 1 (scores, not insertion order)
    }
    qrels = {"q1": {"b": 1}, "q2": {"z": 1}, "q3": {"x": 0, "y": 1}, "q4": {"a": 1}}
    # q4 has no results at all: not a query this system was asked, so absent.
    assert first_relevant_ranks(results, qrels) == {"q1": 2, "q2": None, "q3": 1}


def test_several_relevant_count_the_first_one_found():
    assert first_relevant_ranks({"q": {"a": 3, "b": 2, "c": 1}}, {"q": {"c": 1, "b": 1}}) == {"q": 2}
