"""The dataset-against-index check.

The failure it prevents is the one that does not look like a failure: a dataset
built from ICD-10-GM 2025 measured against an index holding 2026 answers every
query, produces plausible metrics, and is wrong. These pin the cases where the
check must fire, and — just as important — the case where it must not.

The `index_info` payloads below are the shape `GET /api/v1/index` really
returns, trimmed to the fields the check reads.
"""

import pytest

from retrieval_benchmark.eval.compatibility import (
    IncompatibleIndex,
    check_dataset_against_index,
    enforce,
)

ICD10GM = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"
OPS = "http://fhir.de/CodeSystem/bfarm/ops"


def index_with(*systems):
    return {
        "documents": 300176,
        "systems": [
            {"system": s, "version": v, "canonical": f"{s}|{v}", "documents": n}
            for s, v, n in systems
        ],
    }


def test_matching_version_passes():
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=index_with((ICD10GM, "2026", 17177), (OPS, "2026", 39270)),
        dataset_version="2026",
    )
    assert compat.ok
    assert compat.index_versions == ["2026"]
    enforce(compat)  # does not raise


def test_a_different_version_is_refused():
    """The expensive silent failure: same terminology, different year."""
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=index_with((ICD10GM, "2026", 17177)),
        dataset_version="2025",
    )
    assert not compat.ok
    assert "2025" in compat.problems[0] and "2026" in compat.problems[0]
    with pytest.raises(IncompatibleIndex, match="version mismatch"):
        enforce(compat)


def test_a_system_the_index_does_not_hold_at_all():
    compat = check_dataset_against_index(
        dataset_name="loinc-de",
        code_system="http://loinc.org",
        index_info=index_with((ICD10GM, "2026", 17177)),
        dataset_version="2.82",
    )
    assert not compat.ok
    assert "does not hold" in compat.problems[0]
    # Every graded code would miss, so the metric would be near zero and would
    # look like a retrieval failure rather than a configuration one.
    assert "miss" in compat.problems[0]


def test_an_unreachable_service_is_a_problem_not_a_pass():
    """No index metadata means the run cannot be attributed to an index at all.
    Treating that as "fine" is how an unattributable number gets published."""
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=None,
        dataset_version="2026",
    )
    assert not compat.ok
    with pytest.raises(IncompatibleIndex):
        enforce(compat)


def test_a_dataset_that_does_not_state_its_version_is_unverifiable():
    """Not an error in the dataset, but not a pass either — and the distinction
    is what makes the record honest when someone reads it later."""
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=index_with((ICD10GM, "2026", 17177)),
        dataset_version=None,
    )
    assert not compat.ok
    assert "cannot be proven" in compat.problems[0]
    # The index versions are still reported, so the reader can judge.
    assert compat.index_versions == ["2026"]


def test_a_dataset_with_no_declared_system_cannot_be_matched():
    compat = check_dataset_against_index(
        dataset_name="mystery-de",
        code_system=None,
        index_info=index_with((ICD10GM, "2026", 17177)),
    )
    assert not compat.ok
    assert "no code system is declared" in compat.problems[0]


def test_an_empty_index_is_refused():
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info={"documents": 0, "systems": []},
        dataset_version="2026",
    )
    assert not compat.ok


def test_several_versions_of_one_system_pass_when_ours_is_among_them():
    """The index may legitimately hold two editions; the dataset only needs its
    own to be present."""
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=index_with((ICD10GM, "2025", 16905), (ICD10GM, "2026", 17177)),
        dataset_version="2025",
    )
    assert compat.ok
    assert compat.index_versions == ["2025", "2026"]


def test_override_proceeds_but_is_recorded():
    """A deliberate cross-version comparison stays possible — and can never be
    mistaken for a matched run afterwards."""
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=index_with((ICD10GM, "2026", 17177)),
        dataset_version="2025",
    )
    enforce(compat, allow_mismatch=True)
    assert compat.overridden is True

    record = compat.record()
    assert record["compatible"] is False
    assert record["overridden"] is True
    assert record["dataset_version"] == "2025"
    assert record["index_versions"] == ["2026"]


def test_the_record_travels_with_the_numbers():
    """Whatever the outcome, the check itself is part of the run's provenance —
    a reader should never have to take "it was fine" on trust."""
    compat = check_dataset_against_index(
        dataset_name="ops-de",
        code_system=OPS,
        index_info=index_with((OPS, "2026", 39270)),
        dataset_version="2026",
    )
    record = compat.record()
    assert record == {
        "dataset": "ops-de",
        "code_system": OPS,
        "dataset_version": "2026",
        "index_versions": ["2026"],
        # None, not 0: this caller passed no corpus size, and "unknown" and
        # "empty" are not the same fact about a dataset.
        "dataset_documents": None,
        "index_documents": None,
        "compatible": True,
        "problems": [],
        "overridden": False,
    }


SCT = "http://snomed.info/sct"


def snomed_with_english(languages=True):
    entry = {"system": SCT, "version": "20260515", "canonical": f"{SCT}|20260515",
             "documents": 834343}
    if languages:
        entry["languages"] = {"de": 196102, "en": 638241}
    return {"documents": 938417, "systems": [entry]}


def test_documents_are_counted_in_the_languages_searched():
    # 379,991 English concepts fit into 638,241 English designations...
    compat = check_dataset_against_index(
        dataset_name="snomed-en", code_system=SCT, index_info=snomed_with_english(),
        dataset_version="20260515", dataset_documents=379991, languages=["en"])
    assert compat.ok and compat.index_documents == 638241
    # ...and German is compared with German only, as before English arrived.
    compat = check_dataset_against_index(
        dataset_name="snomed-de", code_system=SCT, index_info=snomed_with_english(),
        dataset_version="20260515", dataset_documents=118790)
    assert compat.ok and compat.index_documents == 196102


def test_an_index_without_the_language_is_refused():
    compat = check_dataset_against_index(
        dataset_name="snomed-en", code_system=SCT,
        index_info=snomed_with_english(languages=False),
        dataset_version="20260515", dataset_documents=379991, languages=["en"])
    assert not compat.ok
    assert "holds no such designations" in compat.problems[0]
