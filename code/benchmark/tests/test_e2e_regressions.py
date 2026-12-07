"""End-to-end regressions: bugs that reached a deployed system, one test each.

Every test here corresponds to a defect that actually shipped. The docstrings say
what the symptom was, what was wrong in the code, and which commit fixed it, so
that a failure is readable years later and so the list doubles as a written record
of what has gone wrong in this system.

These run against a LIVE search-service (marker e2e, deselected by default; CI
runs them in benchmark-slurm against the stack it is about to measure):

    pytest -m e2e --service-url http://localhost:8080

They deliberately assert properties, not numbers. Retrieval quality changes with
every model and index; what must not change is that an exact string finds its own
concept, that approximation agrees with exhaustive search, that the two endpoints
answer alike, and that no user input can fail a request.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import pytest

pytestmark = pytest.mark.e2e

TIMEOUT = 180
#: How long the vector retrievers may take to become available (an embed
#: service still loading its models) before the suite fails.
WAIT_SECONDS = float(os.environ.get("E2E_WAIT_SECONDS", "120"))

# Two BfArM terminologies that are always in the index and overlap in subject
# matter -- the filter combination the original bug report used.
OPS = "http://fhir.de/CodeSystem/bfarm/ops"
ICD10GM = "http://fhir.de/CodeSystem/bfarm/icd-10-gm"


def get(url: str, path: str, **params):
    """GET with repeatable query params; returns parsed JSON."""
    parts = []
    for key, value in params.items():
        key = key.rstrip("_")
        if isinstance(value, (list, tuple)):
            parts.extend((key, str(v)) for v in value)
        elif value is not None:
            parts.append((key, str(value)))
    full = f"{url}{path}?{urllib.parse.urlencode(parts)}"
    with urllib.request.urlopen(full, timeout=TIMEOUT) as response:
        return json.load(response)


def post(url: str, path: str, body: dict):
    request = urllib.request.Request(
        f"{url}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def first_pipeline(payload: dict) -> dict:
    return payload["results"][0]["retrievers"][0]


def codes(payload: dict) -> list[str]:
    return [m["code"] for m in first_pipeline(payload).get("matches", [])]


@pytest.fixture(scope="session")
def retrievers(service_url) -> list[dict]:
    return get(service_url, "/api/v1/retrievers")["retrievers"]


def _pairs(retrievers) -> list[tuple[str, str]]:
    available = {r["id"] for r in retrievers if r["available"]}
    return [
        (r["id"], f"{r['id']}_exact")
        for r in retrievers
        if r["available"]
        and r.get("details", {}).get("ann") == "hnsw"
        and f"{r['id']}_exact" in available
    ]


@pytest.fixture(scope="session")
def vector_pairs(service_url, retrievers) -> list[tuple[str, str]]:
    """(approximate, exhaustive) ids for every available vector retriever.

    Waits up to E2E_WAIT_SECONDS for them (an embed service still loading its
    models), then fails: a search-service without vector retrievers is a
    broken deployment, not a reason to test less.
    """
    deadline = time.monotonic() + WAIT_SECONDS
    pairs = _pairs(retrievers)
    while not pairs and time.monotonic() < deadline:
        time.sleep(5)
        pairs = _pairs(get(service_url, "/api/v1/retrievers")["retrievers"])
    assert pairs, (f"no vector retriever pair available after {WAIT_SECONDS:.0f} s "
                   "(is the embed service up?)")
    return pairs


# ----------------------------------------------------------------------------
# 1. The embedding template made a concept unable to find itself
# ----------------------------------------------------------------------------
def test_an_exact_display_string_retrieves_its_own_concept(service_url, vector_pairs):
    """A query that IS a concept's display must return that concept, at ~1.0.

    THE BUG. Document vectors were built from a templated sentence -- "Das Konzept
    ist Teil des Codesystems 'ICD-10-GM', einem System fuer '...'. Deutsch: Das
    Konzept 'Schlafapnoe'" -- while queries were embedded bare. Query and document
    therefore lived in different regions of the space. Querying the exact string
    "Schlafapnoe" scored its own concept at cosine 0.41, statistically level with
    unrelated concepts (R40.0 Somnolenz scored 0.4083 against G47.3's 0.4086), and
    across the corpus nonsense strings like "Pizza" outscored real clinical terms.

    THE FIX. Index a "bare" variant that embeds the display itself, and make the
    index name the template each vector field was built from. Against the bare
    field the same query returns its own concept at exactly 1.00000.

    WHY THIS TEST. It is the cheapest possible probe of query/document symmetry.
    If anyone reintroduces an asymmetry -- a prefix, an instruction, a template on
    one side only -- self-retrieval degrades first and this fails.
    """
    term = "Schlafapnoe"
    for approximate, _ in vector_pairs:
        payload = get(
            service_url, "/api/v1/search", q=term, retrieve=approximate, limit=5
        )
        matches = first_pipeline(payload).get("matches", [])
        assert matches, f"{approximate}: no results for an exact display string"
        best = matches[0]
        variant = first_pipeline(payload)["provenance"].get("variant")
        if variant == "bare":
            # Bare embeds the display directly, so the identity is exact.
            assert best["score"] > 0.99, (
                f"{approximate}: exact string {term!r} scored only {best['score']:.4f} "
                "against its own concept -- query and document embeddings have "
                "drifted apart again"
            )
        assert any(
            term.lower() in (m.get("display") or "").lower() for m in matches
        ), f"{approximate}: {term!r} did not retrieve any concept containing it"


# ----------------------------------------------------------------------------
# 2. Filtered approximate search silently lost its best hits
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("limit", [5, 10])
def test_approximate_agrees_with_exhaustive_under_a_system_filter(
    service_url, vector_pairs, limit
):
    """ANN and a full scan must return the same top-k when a system filter applies.

    THE BUG (search-service 74bbe8f). "apnoe" filtered to OPS + ICD-10-GM at
    limit 5 returned R09.2 (0.9262) as its best hit, while an exhaustive scan of
    the very same vectors returned G47.39 (0.9392) and G47.3 (0.9355) above it.
    The ANN path dropped the two best answers and reported the rest confidently.

    THE CAUSE. The corpus holds exact vector duplicates across terminologies:
    "Schlafapnoe" is a concept in ICD-10-GM, one in ICD-10-WHO and one in SNOMED,
    and the bare variant embeds the display directly, so all three vectors are
    bit-identical. HNSW collects whichever twins its beam reaches; the filter then
    removes exactly those, and the accepted twin -- which scored higher -- was
    never collected at all.

    WHY THESE LIMITS. The beam width is k = limit * overfetch, so the failure is
    limit-dependent: it appeared at limit <= 10 and vanished by limit 15. The
    benchmark's own evaluator runs at limit 100, where k = 400 is wide enough that
    the bug is invisible -- aggregate NDCG@10 differed by 0.0000 between the two
    retrievers on 8,993 ICD-10-GM queries while the defect was live. Production
    uses small limits (the FHIR facade caps _count at 10), so that is where this
    has to be measured.

    NOTE. search-service now routes filtered vector searches to the exhaustive
    twin, so this passes trivially there. It still guards the property: if that
    routing is removed, or the ANN path is made to serve filtered queries again
    without fixing the duplicates, this fails.
    """
    for approximate, exhaustive in vector_pairs:
        common = dict(q="apnoe", limit=limit, systems=[OPS, ICD10GM])
        ann = codes(get(service_url, "/api/v1/search", retrieve=approximate, **common))
        full = codes(get(service_url, "/api/v1/search", retrieve=exhaustive, **common))
        assert ann == full, (
            f"{approximate} disagrees with {exhaustive} at limit={limit} under a "
            f"system filter.\n  approximate: {ann}\n  exhaustive : {full}\n"
            "The approximate path is losing hits the exhaustive scan finds."
        )


# ----------------------------------------------------------------------------
# 2b. The reported bug, in its own words
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("limit", [5, 10])
def test_apnoe_filtered_to_ops_and_icd10gm_returns_an_apnoea_concept(service_url, limit):
    """The original report: searching "apnoe" must not return only ventilation codes.

    THE BUG AS REPORTED. A colleague searched `apnoe` across OPS and ICD-10-GM and
    got five OPS results, all of them the same code family:

        8-718.7   Beatmungsentwoehnung [Weaning] bei maschineller Beatmung: ...
        8-718.74  ... Mindestens 21 bis hoechstens 40 Behandlungstage
        8-718.75  ... Mindestens 41 bis hoechstens 75 Behandlungstage
        8-718.76  ... Mindestens 76 Behandlungstage
        8-718.73  ... Mindestens 11 bis hoechstens 20 Behandlungstage

    G47.3 Schlafapnoe -- the obvious answer, and rank 1 within ICD-10-GM on its own
    -- appeared nowhere, at any _count. Weaning from a ventilator is not apnoea.

    THE CAUSE. Document vectors were built from a templated sentence that names the
    concept's own code system, while queries were embedded bare. Every OPS vector
    was pulled toward a shared "OPS" direction, so the whole terminology sat higher
    in the similarity band than ICD-10-GM did: the worst OPS hit in the top five
    (0.78562) still outscored the best ICD-10-GM hit (0.75060). One system's block
    outranked the other's best answer wholesale, and _count simply truncated.

    THE FIX. Index a bare variant that embeds the display itself, and lead with it.

    WHY THIS TEST EXISTS SEPARATELY. The neighbouring test asserts that approximate
    and exhaustive search agree -- but if BOTH returned the ventilation block they
    would agree, and it would pass while the reported bug was live. This one asserts
    the thing a person actually complained about: that a query for a condition
    returns concepts about that condition.

    It is deliberately weak about WHICH concept. Ranking moves with every model and
    index and that is allowed; what is not allowed is a full page of results whose
    displays have nothing to do with the query.
    """
    payload = get(
        service_url, "/api/v1/search", q="apnoe", limit=limit, systems=[OPS, ICD10GM]
    )
    matches = first_pipeline(payload).get("matches", [])
    assert matches, "no results at all for a plain clinical query"

    displays = [(m.get("display") or "") for m in matches]
    on_topic = [d for d in displays if "apno" in d.lower()]
    assert on_topic, (
        "not one result mentions apnoea. Returned:\n  "
        + "\n  ".join(f"{m['code']}  {m.get('display', '')[:70]}" for m in matches)
        + "\nThis is the shape of the original report: a whole page of one "
        "terminology's near-duplicates, none of them about the query."
    )

    # The original result was five members of ONE code family. A page that is
    # entirely one family is the crowding half of the same bug.
    families = {str(m["code"]).split(".")[0] for m in matches}
    assert len(families) > 1, (
        f"every result came from the single code family {families.pop()!r} -- "
        "near-duplicate siblings are filling the page again"
    )


# ----------------------------------------------------------------------------
# 2c. One code system outranked another wholesale
# ----------------------------------------------------------------------------

#: Terms whose correct answer is unambiguously in one terminology or the other.
#: Diagnoses belong to ICD-10-GM, procedures to OPS; nobody argues that
#: "Appendektomie" is a diagnosis or that "Fieber" is a procedure.
#:
#: Every one of these was run against the deployed service before being written
#: down, and the comment records what it returned. That matters: a probe nobody
#: checked turns a future failure into "is the system wrong, or was the probe
#: always bad?" -- these have an answer. See BASELINE in the test below.
SYSTEM_PROBES = [
    ("Diabetes mellitus", ICD10GM),    # -> icd-10-gm E10-E14  Diabetes mellitus
    ("Schlafapnoe", ICD10GM),          # -> icd-10-gm G47.3    Schlafapnoe
    ("Bluthochdruck", ICD10GM),        # -> icd-10-gm I10-I15  Hypertonie [Hochdruckkrankheit]
    ("Fieber", ICD10GM),               # -> icd-10-gm R50.9    Fieber, nicht naeher bezeichnet
    ("Appendektomie", OPS),            # -> ops       5-470    Appendektomie
    ("Koloskopie", OPS),               # -> ops       1-650    Diagnostische Koloskopie
    ("Beatmung", OPS),                 # -> ops       8-718    Beatmungsentwoehnung [Weaning]
    # The most diagnostic probe in the list, and the reason it is worth keeping
    # even though "Appendektomie" already covers OPS. This one resolved to OPS
    # BEFORE the fix too -- but to "Biopsie am Duenndarm durch Inzision: Duodenum",
    # a small-bowel biopsy, not an appendectomy. OPS won it by outscoring
    # everything rather than by fitting the query, so a test asserting only "which
    # system won" would have passed straight through the bug.
    #
    # It now returns 5-470 Appendektomie: same system, right answer. That is the
    # distinction this whole test is about, and it is why the assertions below are
    # backed up by test_apnoe_... and test_an_exact_display_string_..., which check
    # that the winning concept is actually about the query.
    ("Blinddarmentfernung", OPS),      # -> ops       5-470    Appendektomie
]


def test_no_single_code_system_outranks_every_other(service_url):
    """Which terminology wins must depend on the query, not on the terminology.

    THE BUG. Scores were not comparable across code systems, so one system's whole
    distribution sat above another's and won regardless of what was asked. Probing
    each system alone at the time:

        term                  best OPS   best ICD-10-GM   winner
        Blinddarmentfernung    0.77357       0.66519      OPS  +0.108
        Beatmung               0.80863       0.69657      OPS  +0.112
        Herzinfarkt            0.78159       0.73653      OPS
        Bluthochdruck          0.70331       0.66556      OPS
        Schlafapnoe            0.72328       0.70428      OPS
        diabetes               0.69685       0.75286      GM
        Fieber                 0.71849       0.75081      GM

    OPS took top-1 on roughly 11 of 15 probes -- including terms where its own best
    hit was plainly wrong. "Blinddarmentfernung" (appendectomy) returned "Biopsie am
    Duenndarm durch Inzision: Duodenum" rather than 5-470 Appendektomie. So this was
    not OPS being more relevant; OPS simply scored higher at everything.

    THE CAUSE. The templated embedding input wrote each code system's own name and
    title into every one of its vectors -- "Das Konzept ist Teil des Codesystems
    'OPS', einem System fuer 'Operationen- und Prozedurenschluessel'. ..." -- which
    pulled all of a system's vectors toward a shared direction. A cross-system score
    comparison was then measuring distances from two different origins, and whichever
    centroid happened to sit nearer the query region won wholesale. That is also how
    the apnoe report happened: OPS's block outranked ICD-10-GM's best answer and
    _count truncated before ICD-10-GM appeared at all.

    BASELINE, VERIFIED. Every probe below was run against the deployed service on
    2026-08-26, after the fix, and returned the system it should:

        term                  ->  system      code       display
        Diabetes mellitus     ->  icd-10-gm   E10-E14    Diabetes mellitus
        Schlafapnoe           ->  icd-10-gm   G47.3      Schlafapnoe
        Bluthochdruck         ->  icd-10-gm   I10-I15    Hypertonie [Hochdruckkrankheit]
        Fieber                ->  icd-10-gm   R50.9      Fieber, nicht naeher bezeichnet
        Appendektomie         ->  ops         5-470      Appendektomie
        Koloskopie            ->  ops         1-650      Diagnostische Koloskopie
        Beatmung              ->  ops         8-718      Beatmungsentwoehnung [Weaning]
        Blinddarmentfernung   ->  ops         5-470      Appendektomie

    Four to each system, and the split follows the query rather than the
    terminology. Note the last row against the history above: "Blinddarmentfernung"
    used to return a duodenal biopsy from OPS and now returns 5-470 Appendektomie --
    the same system, but because it is the right answer rather than because OPS
    outscored everything.

    Recording the baseline is the point of running it first. A probe nobody checked
    turns a future red into an argument about whether the probe was ever any good;
    these have a documented answer.

    WHAT IS ASSERTED. Systemic dominance, not per-term ranking. Requiring an exact
    concept per term would encode today's model and fail on a legitimately better
    one. Requiring that BOTH systems win something, and that each group mostly goes
    where it belongs, is the property that actually broke -- and it stays true across
    model and index changes as long as scores remain comparable between systems.
    """
    wins: dict[str, list[str]] = {ICD10GM: [], OPS: []}
    rows = []
    for term, expected in SYSTEM_PROBES:
        payload = get(
            service_url, "/api/v1/search", q=term, limit=1, systems=[OPS, ICD10GM]
        )
        matches = first_pipeline(payload).get("matches", [])
        assert matches, f"{term!r} returned nothing"
        top = matches[0]
        system = top.get("system") or ""
        wins.setdefault(system, []).append(term)
        rows.append(
            f"    {term:22s} -> {system.split('/')[-1]:10s} "
            f"{top['code']:10s} {str(top.get('display'))[:40]}  "
            f"(expected {expected.split('/')[-1]})"
        )
    table = "\n".join(rows)

    # The bug in its purest form: one system takes everything.
    for system in (ICD10GM, OPS):
        assert wins.get(system), (
            f"no query in the battery reached {system.split('/')[-1]!r} -- one code "
            f"system is outranking the other wholesale.\n{table}"
        )

    # And each group should mostly land where it belongs. One term drifting is a
    # model changing its mind; a whole group drifting is the offset returning.
    for expected in (ICD10GM, OPS):
        group = [t for t, e in SYSTEM_PROBES if e == expected]
        correct = sum(1 for t in group if t in wins.get(expected, []))
        assert correct >= len(group) - 1, (
            f"only {correct}/{len(group)} of the "
            f"{expected.split('/')[-1]} probes reached {expected.split('/')[-1]}"
            f"\n{table}"
        )


# ----------------------------------------------------------------------------
# 3. GET and POST disagreed on the configured default pipeline
# ----------------------------------------------------------------------------
def test_get_and_post_resolve_the_same_default_pipeline(service_url):
    """Naming no retriever must mean the same thing on both methods.

    THE BUG (search-service 0e2e53a). SearchController's javadoc claimed the two
    endpoints "cannot drift the way the previous pair did" because they share one
    service. They drifted anyway: the GET carried
    @RequestParam(defaultValue = "bm25_lucene"), so Spring filled the parameter in
    before SearchService ever looked, and the GET could not reach
    ssb.default-pipeline at all. On a deployment configured with
    biolord>qwen3_reranker@50, the same query returned that over POST and plain
    bm25_lucene over GET.

    THE FIX. A GET that names no stage now sends no pipeline, which is already
    what an empty 'retrievers' means on the POST, so both resolve through one path.

    WHY THIS TEST. A hardcoded default is invisible in unit tests that always pass
    a retriever explicitly. It only shows up when a deployment configures something
    and one endpoint ignores it.
    """
    from_get = first_pipeline(get(service_url, "/api/v1/search", q="apnoe", limit=1))
    from_post = first_pipeline(
        post(service_url, "/api/v1/search", {"queries": ["apnoe"], "limit": 1})
    )
    assert from_get["id"] == from_post["id"], (
        f"GET resolved {from_get['id']!r} but POST resolved {from_post['id']!r} "
        "for a request naming no retriever"
    )


# ----------------------------------------------------------------------------
# 4. Ordinary clinical text could fail a request outright
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "term",
    [
        "Diabetes mellitus",          # a space: the commonest possible query
        "Zustand nach OP [Z98]",      # brackets, everywhere in terminology work
        'Schmerz"',                   # an unbalanced quote
        "AND",                        # a bare Lucene boolean keyword
        "Z98:1",                      # a colon
        "Schmerz!",                   # a bang
        "a/b",                        # a slash
        "(Herz)",                     # parentheses
    ],
)
def test_no_user_input_can_fail_a_search(service_url, term):
    """Anything typed into a search box must come back 200, however odd.

    THE BUG (search-service 2b3e773). The search term went to Lucene's QueryParser
    unescaped, so text that occurs constantly in terminology work threw
    ParseException, which the controller turned into a 500 with an empty body.
    Brackets, an unbalanced quote and the bare word "AND" all did it.

    THE FIX. sanitize() escapes the term and lowercases bare AND/OR/NOT, turning
    operators back into the ordinary words a user meant.

    RELATED, AND NOT OURS. The TERMzilla FHIR facade in front of this service has
    the same class of bug and still has it: it builds its outbound URI without
    percent-encoding, so any term containing a space, '[' or '"' fails there with
    HAPI-0389 before the request ever reaches search-service. Verified by log: a
    multi-word query never arrives here, while the single-word control does. If
    this test is ever run against the facade rather than the service, expect it to
    fail for that reason -- which is the point of naming it here.
    """
    payload = get(service_url, "/api/v1/search", q=term, limit=3)
    assert "results" in payload, f"{term!r} did not produce a well-formed response"


# ----------------------------------------------------------------------------
# 5. The index stopped saying how it was built
# ----------------------------------------------------------------------------
def test_the_index_states_how_it_was_built(service_url):
    """/api/v1/index must carry enough provenance to attribute a number later.

    THE BUG (search-service 0876cca, "lost its provenance in the metadata
    redesign"). The endpoint stopped reporting what produced the index, which
    silently broke attribution: a benchmark result could no longer be traced to
    the code and model that generated the vectors it measured.

    WHAT MUST BE PRESENT. core_lib and builder commits, and -- since
    lucene-index-builder 6362f22 -- the template each vector field was built from
    ("concept_sentence_de" or "bare"). The template is recorded and never checked
    at query time; recording it is the whole point, because with builder.commit
    beside it an old result resolves back to the exact code that wrote the strings.

    WHY THIS TEST. Provenance has no user-visible symptom when it breaks. Nothing
    fails, numbers keep coming out, and they simply stop meaning anything.
    """
    index = get(service_url, "/api/v1/index")
    metadata = index.get("metadata", index)
    assert metadata.get("core_lib", {}).get("commit"), "no core_lib commit recorded"
    assert metadata.get("builder", {}).get("commit"), "no builder commit recorded"
    fields = metadata.get("vector_fields", {})
    assert fields, "index reports no vector fields"
    for name, field in fields.items():
        assert field.get("template"), f"{name} does not name the template it was built from"
        assert field.get("dimensions"), f"{name} does not record its width"


# ----------------------------------------------------------------------------
# 6. Scores stopped separating meaning from noise
# ----------------------------------------------------------------------------
def test_a_real_clinical_term_outscores_nonsense(service_url, vector_pairs):
    """A clinical term must retrieve a better match than an invented word does.

    THE BUG. With the templated embedding input, the whole corpus collapsed into a
    narrow similarity band: every query, meaningful or not, retrieved something at
    roughly the same score. Measured on the deployed system at the time, top-1
    scores were "Pizza" 0.758, "qqqq" 0.750, "Bundeskanzler" 0.746 -- all ABOVE
    "Schlafapnoe" at 0.723. Ranking inside that band was driven by properties of
    the document text rather than by any relation to the query, which is why one
    terminology could take every result slot.

    WHY THIS TEST. It is a floor, not a quality measure: it does not care how good
    retrieval is, only that the score still distinguishes a real term from a made-up
    one. That distinction disappearing is the signature of an embedding-input
    regression, and it is visible long before NDCG moves enough to notice.
    """
    for approximate, _ in vector_pairs:
        real = get(service_url, "/api/v1/search", q="Schlafapnoe", retrieve=approximate, limit=1)
        noise = get(service_url, "/api/v1/search", q="qqqzzzxyw", retrieve=approximate, limit=1)
        real_matches, noise_matches = first_pipeline(real).get("matches", []), first_pipeline(noise).get("matches", [])
        assert real_matches, f"{approximate}: a real clinical term returned nothing"
        if not noise_matches:
            continue  # nothing to compare against; a stricter service is fine
        assert real_matches[0]["score"] > noise_matches[0]["score"], (
            f"{approximate}: nonsense scored {noise_matches[0]['score']:.4f}, at or above "
            f"a real term's {real_matches[0]['score']:.4f} -- the score no longer "
            "separates meaning from noise"
        )
