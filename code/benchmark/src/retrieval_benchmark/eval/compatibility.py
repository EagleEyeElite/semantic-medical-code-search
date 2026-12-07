"""Refuse to measure a dataset against an index it does not describe.

The failure this prevents is silent and expensive. A dataset is built from one
snapshot of a terminology; the deployed index is built from another. Run one
against the other and nothing errors — the queries are answered, the metrics
come out, and they are lower than they should be because codes that exist in
the dataset are not in the index (or have moved). The number looks like a
retrieval result. It is a version mismatch.

Today that is a `log.warning` about codes outside the corpus and a shrug. That
was defensible when the benchmark was something a person ran and read; it is
not defensible for a published artifact that someone will later compare against
another published artifact.

So this compares what the dataset says it is against what `GET /api/v1/index`
says the index holds, and by default refuses to proceed on a mismatch. Refusing
is the point: a benchmark measured against the wrong index is not a
conservative number, it is a wrong one, and publishing it is worse than not
running.

`--allow-version-mismatch` exists for the case the check cannot cover — a
deliberate cross-version comparison — and it is recorded in the run's
provenance so a result produced that way can never be mistaken for a matched
one.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class IncompatibleIndex(RuntimeError):
    """The deployed index does not hold what the dataset was built from."""


@dataclass
class Compatibility:
    """The comparison, whether or not it was fatal."""

    dataset: str
    #: The CodeSystem this dataset grades against, FHIR canonical.
    system: str | None
    #: Versions of that system the index actually holds.
    index_versions: list[str] = field(default_factory=list)
    #: The version the dataset was built from, when it says.
    dataset_version: str | None = None
    #: How many documents the dataset grades, and how many the index holds for
    #: this system. Two artifacts can carry the same version label and still
    #: disagree on content -- see the corpus-size check below.
    dataset_documents: int | None = None
    index_documents: int | None = None
    problems: list[str] = field(default_factory=list)
    #: Set when the caller asked to proceed anyway.
    overridden: bool = False

    @property
    def ok(self) -> bool:
        return not self.problems

    def record(self) -> dict:
        """For the run's provenance — the check, and its result, kept together
        with the numbers it guarded."""
        return {
            "dataset": self.dataset,
            "code_system": self.system,
            "dataset_version": self.dataset_version,
            "index_versions": self.index_versions,
            "dataset_documents": self.dataset_documents,
            "index_documents": self.index_documents,
            "compatible": self.ok,
            "problems": self.problems,
            "overridden": self.overridden,
        }


def check_dataset_against_index(
    *,
    dataset_name: str,
    code_system: str | None,
    index_info: dict | None,
    dataset_version: str | None = None,
    dataset_documents: int | None = None,
    languages: list[str] | None = None,
) -> Compatibility:
    """Compare a dataset's terminology against the deployed index's.

    `index_info` is `GET /api/v1/index` verbatim. Its `systems` list is the
    authority on what is present: each entry carries the canonical url, the
    version, and how many documents it holds.

    `languages` are the designation languages the dataset is searched in
    (datasets.DATASET_LANGUAGES). Since search-service 0.2.8 a system entry
    counts its documents per language too; the documents compared are then
    those languages' only -- SNOMED CT's 834,343 are 196,102 German and
    638,241 English, and an English dataset is answered by the English ones.
    An entry without per-language counts is an index from before languages,
    and German.
    """
    result = Compatibility(
        dataset=dataset_name, system=code_system, dataset_version=dataset_version,
        dataset_documents=dataset_documents,
    )

    if index_info is None:
        result.problems.append(
            "the search service did not report its index, so nothing about this "
            "run can be attributed to a specific index build"
        )
        return result

    systems = index_info.get("systems") or []
    if not systems:
        result.problems.append("the index reports no code systems at all")
        return result

    if code_system is None:
        # Nothing to check against, and that is a gap rather than a pass: a
        # dataset with no declared system cannot be shown to match anything.
        result.problems.append(
            f"no code system is declared for dataset {dataset_name!r}, so it "
            "cannot be matched against the index"
        )
        return result

    present = [s for s in systems if s.get("system") == code_system]
    if not present:
        held = sorted({s.get("system", "?") for s in systems})
        result.problems.append(
            f"the index does not hold {code_system} at all — it holds "
            f"{len(held)} other system(s), so every graded code would count as "
            f"a miss"
        )
        return result

    result.index_versions = sorted(
        str(s.get("version")) for s in present if s.get("version") is not None
    )

    # A dataset that names its version must find that version in the index.
    # One that does not is reported as unverifiable rather than as passing —
    # the difference matters when the record is read later.
    if dataset_version is None:
        result.problems.append(
            f"dataset {dataset_name!r} does not record which version of "
            f"{code_system} it was built from, so a match cannot be proven "
            f"(the index holds: {', '.join(result.index_versions) or 'none'})"
        )
        return result

    if str(dataset_version) not in result.index_versions:
        result.problems.append(
            f"dataset {dataset_name!r} was built from {code_system}|"
            f"{dataset_version}, which the index does not hold — it has "
            f"{', '.join(result.index_versions) or 'no version of it'}"
        )
        return result

    # SAME LABEL, DIFFERENT CONTENT. A version string is what two artifacts
    # call themselves, not what they contain, and the two can part company:
    # ICD-10-WHO 2019 is 15,855 classes as BfArM's ClaML export and 12,593 as
    # the FHIR CodeSystem the index is built from -- the ClaML carries German
    # five-character subdivisions (B18.00, I70.00) the FHIR rendering omits,
    # and the FHIR side has since been re-edited under the same version label
    # (U07.1 reads "COVID-19, Virus nachgewiesen" where the 2018-08-24 ClaML
    # reads "Nicht belegte Schlüsselnummer U07.1").
    #
    # Sweep that pair and nothing errors: 3,642 of the dataset's codes are not
    # in the index, every query graded against one is unanswerable, and the
    # metrics come out lower for a reason that is not retrieval. Which is
    # precisely what this module exists to refuse -- it was just checking the
    # label.
    #
    # A dataset SMALLER than the index is normal and not flagged: icd10gm-de
    # grades 16,905 of the 17,177 ICD-10-GM documents the index holds, because
    # the corpus is the explicit ClaML classes and the index also holds
    # modifier expansions. Only the other direction is unanswerable.
    wanted = languages or ["de"]
    if wanted != ["de"]:
        held = {lang for s in present for lang in (s.get("languages") or {"de": 1})}
        missing = [lang for lang in wanted if lang not in held]
        if missing:
            result.problems.append(
                f"dataset {dataset_name!r} is searched in {', '.join(missing)}, and the "
                f"index holds no such designations of {code_system} -- it holds "
                f"{', '.join(sorted(held))}"
            )
            return result

    def documents(entry: dict) -> int | None:
        per_language = entry.get("languages")
        if not per_language:
            return entry.get("documents") if wanted == ["de"] else None
        return sum(int(per_language.get(lang, 0)) for lang in wanted)

    counts = [documents(s) for s in present if documents(s) is not None]
    if counts and dataset_documents:
        result.index_documents = max(int(c) for c in counts)
        if dataset_documents > result.index_documents:
            result.problems.append(
                f"dataset {dataset_name!r} grades {dataset_documents} documents but "
                f"the index holds {result.index_documents} for {code_system}|"
                f"{dataset_version} — at least "
                f"{dataset_documents - result.index_documents} graded codes cannot "
                f"be returned by any retriever, so they count as misses and lower "
                f"every score for a reason that is not retrieval. Same version "
                f"label, different content: rebuild the dataset from what the "
                f"index was built from"
            )

    return result


def enforce(compat: Compatibility, *, allow_mismatch: bool = False) -> Compatibility:
    """Raise unless the check passed, or the caller explicitly overrode it."""
    if compat.ok:
        return compat
    if allow_mismatch:
        compat.overridden = True
        return compat
    raise IncompatibleIndex(
        "refusing to benchmark against an index the dataset does not describe:\n  - "
        + "\n  - ".join(compat.problems)
        + "\n\nA number produced this way is a version mismatch wearing the shape "
        "of a retrieval result. Pass --allow-version-mismatch to proceed anyway; "
        "it will be recorded in the run's provenance."
    )
