"""The compatibility gate compares CONTENT, not only the version label.

A version string is what two artifacts call themselves, not what they contain.
ICD-10-WHO 2019 is 15,855 classes as BfArM's ClaML export and 12,593 as the
FHIR CodeSystem the lucene index is built from: the ClaML carries German
five-character subdivisions the FHIR rendering omits, and the FHIR side has
since been re-edited under the same label (U07.1 reads "COVID-19, Virus
nachgewiesen" where the 2018-08-24 ClaML reads "Nicht belegte Schlüsselnummer
U07.1").

Both say "2019", so the label check passed them both. 3,642 of the dataset's
graded codes were not in the index, every query graded against one was
unanswerable, and the metrics would have come out lower for a reason that is
not retrieval -- the exact failure this module's docstring describes.
"""

from retrieval_benchmark.eval.compatibility import check_dataset_against_index

ICD10WHO = "http://hl7.org/fhir/sid/icd-10"
ICD10GM = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"


def _index(system: str, version: str, documents: int) -> dict:
    return {"systems": [{"system": system, "version": version, "documents": documents}]}


def test_a_dataset_larger_than_the_index_is_refused_though_the_label_matches():
    compat = check_dataset_against_index(
        dataset_name="icd10who-de",
        code_system=ICD10WHO,
        index_info=_index(ICD10WHO, "2019", 12593),
        dataset_version="2019",
        dataset_documents=15855,
    )
    assert not compat.ok
    joined = " ".join(compat.problems)
    assert "15855" in joined and "12593" in joined
    assert "3262" in joined or "cannot be returned" in joined


def test_a_dataset_smaller_than_the_index_is_normal():
    # icd10gm-de grades the explicit ClaML classes; the index also holds
    # modifier expansions, so it is legitimately bigger.
    compat = check_dataset_against_index(
        dataset_name="icd10gm-de",
        code_system=ICD10GM,
        index_info=_index(ICD10GM, "2026", 17177),
        dataset_version="2026",
        dataset_documents=16905,
    )
    assert compat.ok, compat.problems


def test_equal_counts_pass():
    compat = check_dataset_against_index(
        dataset_name="loinc-de",
        code_system="http://loinc.org",
        index_info=_index("http://loinc.org", "2.82", 18010),
        dataset_version="2.82",
        dataset_documents=18010,
    )
    assert compat.ok, compat.problems


def test_the_counts_are_recorded_either_way():
    # The record is what a later reader has; a check whose numbers are not in
    # it can only be re-run, not re-read.
    compat = check_dataset_against_index(
        dataset_name="loinc-de",
        code_system="http://loinc.org",
        index_info=_index("http://loinc.org", "2.82", 18010),
        dataset_version="2.82",
        dataset_documents=18010,
    )
    rec = compat.record()
    assert rec["dataset_documents"] == 18010
    assert rec["index_documents"] == 18010


def test_a_version_mismatch_still_short_circuits_before_the_size_check():
    # Two problems reported as one would read as "and also the sizes differ",
    # which is a consequence of the first, not a second finding.
    compat = check_dataset_against_index(
        dataset_name="icd10who-de",
        code_system=ICD10WHO,
        index_info=_index(ICD10WHO, "2019", 12593),
        dataset_version="2016",
        dataset_documents=15855,
    )
    assert not compat.ok
    assert len(compat.problems) == 1
    assert "does not hold" in compat.problems[0]


def test_an_index_that_does_not_report_counts_is_not_treated_as_zero():
    compat = check_dataset_against_index(
        dataset_name="loinc-de",
        code_system="http://loinc.org",
        index_info={"systems": [{"system": "http://loinc.org", "version": "2.82"}]},
        dataset_version="2.82",
        dataset_documents=18010,
    )
    assert compat.ok, compat.problems
