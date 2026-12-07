"""SNOMED CT / LOINC terminology source — live termzilla FHIR ``$expand``.

Instead of parsing SNOMED RF2 or LOINC release files ourselves, we read
terminology content from the live termzilla FHIR terminology server
(prod ``<terminology-server>``, dev ``tx-dev.…``; the trailing
``/fhir`` path segment is the tenant/scope). The server has the SNOMED CT
German edition (module 11000274103) and LOINC loaded, so the content is
licence-covered and already carries the German designations we need as
`synonym`-split query material.

Everything goes through the FHIR ``ValueSet/$expand`` operation:

* SNOMED subtrees are expanded with an inline ValueSet whose compose uses an
  ``is-a`` filter (descendants-or-self of a root SCTID), POSTed as a
  ``Parameters`` resource with ``includeDesignations`` and a German
  ``displayLanguage``.
* Predefined value sets (e.g. LOINC ones) are expanded by canonical ``url``
  via GET.

We deliberately use *only* ``$expand``: termzilla's ``$translate`` and
``$subsumes`` are server-side stubs, so no other terminology operation is
relied upon. Results are paginated with ``count``/``offset`` (the server caps
the page size) and mapped onto the shared :class:`~retrieval_benchmark.concept.Concept`
model: the expansion ``display`` becomes ``preferred``, the German
``designation[]`` values become ``synonyms``.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable

import requests

from ..concept import Concept, dedup, norm

SNOMED_SYSTEM = "http://snomed.info/sct"

# `SNOMED CT Concept` — the root, so `is-a` on it expands the whole edition
# (379,991 concepts on the German edition 20260515).
SNOMED_ROOT = "138875005"

# SNOMED's English fully specified names end in a parenthesized semantic tag
# ("Bacterial sepsis (disorder)"), one per concept. It is the only
# concept classification `$expand` exposes, so it becomes `Concept.kind` — the
# SNOMED analogue of ClaML `classKind`, and the way to slice a whole-tree corpus
# without pulling it again.
_SEMANTIC_TAG = re.compile(r"\(([^()]+)\)\s*$")
_FSN_USE = "900000000000003001"
_SYNONYM_USE = "900000000000013009"

LOINC_SYSTEM = "http://loinc.org"

# LOINC's implicit "all codes" value set. There is no German LOINC value set on the
# server -- the German linguistic variant is a set of designations on the ordinary
# concepts, so the German slice is cut by `displayLanguage` + `require_language`, not
# by picking a different value set.
LOINC_ALL_CODES_VS = "http://loinc.org/vs"

# No public endpoint is configured: set TERMZILLA_URL to a FHIR terminology server you can use
# (its base URL, ending in /fhir).
DEFAULT_BASE_URL = os.environ.get("TERMZILLA_URL", "")


class TermzillaError(RuntimeError):
    """A termzilla request failed or returned a FHIR ``OperationOutcome``."""


class TermzillaClient:
    """Small client for termzilla's ``ValueSet/$expand`` operation."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    # ------------------------------------------------------------------ public

    def expand_snomed_isa(
        self,
        root_code: str = SNOMED_ROOT,
        *,
        language: str = "de-DE",
        count: int = 0,
        page_size: int = 1000,
        require_language: bool = True,
        synonyms_only: bool = False,
    ) -> dict[str, Concept]:
        """Expand all descendants-or-self of a SNOMED concept.

        Uses an inline ValueSet with an ``is-a`` filter on ``root_code``,
        POSTed to ``$expand``. Pages through the expansion until
        ``expansion.total`` is covered (or ``count`` concepts were fetched,
        if ``count`` > 0). Defaults to the SNOMED root, i.e. the whole edition.
        Returns ``{code: Concept}``, ``kind`` = the concept's semantic tag.

        ``require_language`` (default) drops concepts that have no term in the
        requested language. This is not a nicety: only 118,790 of the German
        edition's 379,991 concepts carry a German term, and without this the
        remaining 261,201 enter a German corpus under their *English* labels.

        ``synonyms_only`` keeps, of the designations, only SNOMED synonyms (use
        900000000000013009): no fully specified names, which is what the index
        holds of English (lucene-index-builder ``snomed_source``, 2026-10-25).
        An English FSN is the display plus a semantic tag ("Asthma (disorder)"),
        a query nobody types that would still find its concept every time.
        """

        def fetch(offset: int, page_count: int) -> dict[str, Any]:
            body = {
                "resourceType": "Parameters",
                "parameter": [
                    {
                        "name": "valueSet",
                        "resource": {
                            "resourceType": "ValueSet",
                            "compose": {
                                "include": [
                                    {
                                        "system": SNOMED_SYSTEM,
                                        "filter": [
                                            {
                                                "property": "concept",
                                                "op": "is-a",
                                                "value": str(root_code),
                                            }
                                        ],
                                    }
                                ]
                            },
                        },
                    },
                    {"name": "count", "valueInteger": page_count},
                    {"name": "offset", "valueInteger": offset},
                    {"name": "includeDesignations", "valueBoolean": True},
                    {"name": "displayLanguage", "valueCode": language},
                ],
            }
            resp = self.session.post(
                f"{self.base_url}/ValueSet/$expand",
                json=body,
                headers={"Content-Type": "application/fhir+json"},
                timeout=self.timeout,
            )
            return self._expansion(resp)

        return self._paginate(fetch, count=count, page_size=page_size, kind=None,
                              language=language, require_language=require_language,
                              synonyms_only=synonyms_only)

    def expand_valueset_url(
        self,
        valueset_url: str,
        *,
        version: str | None = None,
        language: str = "de-DE",
        count: int = 0,
        page_size: int = 1000,
        kind: str | None = None,
        require_language: bool = False,
        skip_inactive: bool = False,
        uses: frozenset[str] | None = None,
    ) -> dict[str, Concept]:
        """Expand a ValueSet identified by its canonical ``url`` (via GET).

        General form used for predefined value sets (LOINC etc.). Same
        pagination and ``Concept`` mapping as :meth:`expand_snomed_isa`, except
        that ``require_language`` is off by default — a named value set is
        usually already scoped to a language.

        ``version`` pins ``valueSetVersion``, i.e. the terminology release. Leave
        it None to take whatever the server currently prefers; pass it whenever
        the corpus has to match a specific release (a benchmark compared against
        a built index does).

        ``uses`` keeps only synonyms whose designation use is one of these codes
        (English LOINC: its FullySpecifiedName, as German has nothing else).
        """

        def fetch(offset: int, page_count: int) -> dict[str, Any]:
            params: dict[str, Any] = {
                "url": valueset_url,
                "count": page_count,
                "offset": offset,
                "includeDesignations": "true",
                "displayLanguage": language,
            }
            if version:
                params["valueSetVersion"] = version
            resp = self.session.get(
                f"{self.base_url}/ValueSet/$expand",
                params=params,
                headers={"Accept": "application/fhir+json"},
                timeout=self.timeout,
            )
            return self._expansion(resp)

        return self._paginate(fetch, count=count, page_size=page_size, kind=kind,
                              language=language, require_language=require_language,
                              skip_inactive=skip_inactive, uses=uses)

    def expand_loinc(
        self,
        valueset_url: str = LOINC_ALL_CODES_VS,
        **kw: Any,
    ) -> dict[str, Concept]:
        """Expand LOINC by value-set url — the German slice of a release.

        Three defaults differ from the generic :meth:`expand_valueset_url`, and each
        one is what makes the result a *German LOINC corpus* rather than a mixed bag:

        ``require_language`` is **on**. LOINC is one value set holding every concept,
        German-labelled or not: of the 109,325 codes in release 2.82 only 18,712 carry
        a German ``LONG_COMMON_NAME``. Without this the other 90,613 enter under an
        English label — and worse than for SNOMED, because LOINC has no
        SNOMED-style plain-synonym designation, so the fallback in :func:`_to_concept`
        reaches ``designation[0]`` and lands on the English *ShortName*
        ("R wave dur L-AVR", "DBG Ab SerPl BPU Ql"). Those are abbreviation strings,
        not labels.

        ``skip_inactive`` is **on** (702 of the 18,712 on 2.82). A retrieval benchmark
        that rewards returning a deprecated LOINC code measures the wrong thing.

        ``kind`` is ``"loinc"``; LOINC concepts have no FSN semantic tag to derive one
        from.
        """
        kw.setdefault("kind", "loinc")
        kw.setdefault("require_language", True)
        kw.setdefault("skip_inactive", True)
        return self.expand_valueset_url(valueset_url, **kw)

    # ----------------------------------------------------------------- private

    def _expansion(self, resp: requests.Response) -> dict[str, Any]:
        """Parse a ``$expand`` response, raising on ``OperationOutcome``."""
        try:
            resource = resp.json()
        except ValueError:
            resp.raise_for_status()
            raise TermzillaError(
                f"termzilla returned non-JSON response (HTTP {resp.status_code})"
            ) from None

        if resource.get("resourceType") == "OperationOutcome":
            diagnostics = "; ".join(
                issue.get("diagnostics") or issue.get("details", {}).get("text", "")
                for issue in resource.get("issue", [])
            ).strip("; ")
            raise TermzillaError(
                f"termzilla $expand failed (HTTP {resp.status_code}): "
                f"{diagnostics or 'no diagnostics provided'}"
            )
        resp.raise_for_status()

        expansion = resource.get("expansion")
        if expansion is None:
            raise TermzillaError(
                "termzilla response has no 'expansion' element "
                f"(resourceType={resource.get('resourceType')!r})"
            )
        return expansion

    def _paginate(
        self,
        fetch: Callable[[int, int], dict[str, Any]],
        *,
        count: int,
        page_size: int,
        kind: str | None,
        language: str,
        require_language: bool = False,
        skip_inactive: bool = False,
        synonyms_only: bool = False,
        uses: frozenset[str] | None = None,
    ) -> dict[str, Concept]:
        """Loop ``fetch(offset, page_count)`` until the expansion is covered.

        ``count`` == 0 means "everything the server has"; otherwise stop after
        that many concepts. The server may cap the effective page size, so we
        advance ``offset`` by however many entries actually came back.

        ``count`` bounds the *kept* concepts, so with ``require_language`` /
        ``skip_inactive`` it keeps paging past the ones it skips rather than
        stopping early.
        """
        concepts: dict[str, Concept] = {}
        offset = 0
        while True:
            expansion = fetch(offset, page_size)
            contains = expansion.get("contains", [])
            if not contains:
                break
            for entry in contains:
                if skip_inactive and entry.get("inactive"):
                    continue
                concept = _to_concept(entry, kind=kind, language=language,
                                      require_language=require_language,
                                      synonyms_only=synonyms_only, uses=uses)
                if concept is not None and concept.code:
                    concepts[concept.code] = concept
                if 0 < count <= len(concepts):
                    break
            offset += len(contains)
            if 0 < count <= len(concepts):
                break
            total = expansion.get("total")
            if total is not None and offset >= total:
                break
        return concepts


def _to_concept(
    entry: dict[str, Any],
    *,
    kind: str | None,
    language: str,
    require_language: bool = False,
    synonyms_only: bool = False,
    uses: frozenset[str] | None = None,
) -> Concept | None:
    """Map one ``expansion.contains[]`` entry onto the shared ``Concept``.

    ``display`` becomes ``preferred``. The server omits ``display`` exactly
    when the concept has no term in the requested ``displayLanguage`` (checked
    against the German edition: ``display`` is present iff a German
    designation exists), which is the common case — 261,201 of SNOMED's
    379,991 concepts have no German term at all.

    ``require_language`` returns ``None`` for those, dropping them. Otherwise
    we fall back to a designation — a plain synonym (SNOMED use
    900000000000013009) if one exists, else the first designation — which for
    an untranslated concept means an **English** label in a German corpus, so
    only do that deliberately.

    Designations become ``synonyms``: we keep those tagged with the requested
    language family (``de`` for ``de-DE``) — or all of them if the server
    leaves designations untagged — always dropping duplicates and anything
    equal to the preferred term. ``synonyms_only`` keeps only designations
    whose use is SNOMED's synonym (no FSN, nothing untyped); ``uses`` only
    those whose use code is in it.
    """
    designations = entry.get("designation", [])
    preferred = norm(entry.get("display", ""))
    if not preferred and require_language:
        return None
    if not preferred and designations:
        plain = next(
            (d for d in designations if d.get("use", {}).get("code") == _SYNONYM_USE),
            designations[0],
        )
        preferred = norm(plain.get("value", ""))

    lang_family = language.split("-")[0].lower()
    synonyms: list[str] = []
    for designation in designations:
        value = norm(designation.get("value", ""))
        if not value or value == preferred:
            continue
        tag = designation.get("language")
        if tag and not tag.lower().startswith(lang_family):
            continue
        if synonyms_only and designation.get("use", {}).get("code") != _SYNONYM_USE:
            continue
        if uses is not None and designation.get("use", {}).get("code") not in uses:
            continue
        synonyms.append(value)
    return Concept(
        code=str(entry.get("code", "")),
        preferred=preferred,
        synonyms=dedup(synonyms),
        kind=kind if kind is not None else _semantic_tag(designations),
    )


def _semantic_tag(designations: list[dict[str, Any]]) -> str | None:
    """SNOMED semantic tag ("disorder", "procedure", ...) from the English FSN.

    Every SNOMED concept has exactly one fully specified name ending in a
    parenthesized semantic tag; it is the only concept classification
    ``$expand`` carries, and it is what lets a whole-tree corpus be sliced by
    hierarchy afterwards without re-expanding. Returns None for value sets
    whose concepts have no FSN (LOINC etc.).
    """
    fsn = next(
        (d.get("value", "") for d in designations
         if d.get("use", {}).get("code") == _FSN_USE),
        "",
    )
    match = _SEMANTIC_TAG.search(fsn or "")
    return match.group(1).strip().lower() if match else None
