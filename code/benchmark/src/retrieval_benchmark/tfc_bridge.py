"""In-process bridge to the Java `tfc` (Terminology Format Converter) release readers.

Two of tfc's readers are used: the ClaML loader (`load_claml`, the bulk of this
module) and the Orphanet nomenclature loader (`load_orphanet`, at the bottom). Both
are static utilities over a single release XML file, so they share one JVM.

Instead of shelling out to the `tfc` CLI and reading back a FHIR `.tgz`, this boots
a JVM inside the Python process (JPype) against the prebuilt fat jar
`vendor/tfc/tfc-1.3.0.jar` and calls the converter directly:

    ClaML claml = ClamlLoader.load(path);
    ClamlConverter conv = new ICD10GMClamlConverter(claml, defaultConfig);
    Resources resources = conv.convert();          // ModifiedBy already expanded
    CodeSystem cs = (CodeSystem) resources.getCodeSystems().values().iterator().next();

The HAPI FHIR `CodeSystem` object is then walked in-process — no file round-trip.
Crucially the `tfc` converter **expands post-coordinated / `ModifiedBy` codes** into
real concepts.

The shaded release jar bundles every dependency, so JPype loads it standalone
(expected at `vendor/tfc/`).

Mapping to the shared `Concept` model:
  - preferred (corpus title)  = `concept.display`
  - synonyms (`synonym`
    split queries)            = property `code="inclusion"` (ClaML Inklusiva)
                                 UNION `concept.designation[]`
  - kind (corpus filtering)   = property `code="classKind"` (category / block / chapter / ...)
  - parent (ancestor context) = the enclosing concept in the nested CodeSystem
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import jpype
import jpype.imports  # noqa: F401  (enables `import java.*` after startJVM)

from .concept import Concept, dedup, norm

# --------------------------------------------------------------------------------------
# Locations / Java class names
# --------------------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JAR = _REPO_ROOT / "vendor" / "tfc" / "tfc-1.3.0.jar"

_PKG = "de.conradklaus.semanticsearch.tfc.converter.clamlv2"
_CLAML_LOADER = f"{_PKG}.ClamlLoader"

# tfc also ships an Orphanet reader (converter/orphanet/, doc/converters/orphanet.md).
# Same shape as ClamlLoader — a static utility over one release XML — so it rides the
# same JVM and needs no converter/config dance.
_ORPHANET_LOADER = "de.conradklaus.semanticsearch.tfc.converter.orphanet.OrphanetLoader"

# ClaML-based converters that carry per-terminology defaults (incl. modifier expansion
# for the post-coordinated systems). See tfc converter/clamlv2/.
CONVERTERS = {
    "icd10gm": f"{_PKG}.ICD10GMClamlConverter",
    "icd10who": f"{_PKG}.ICD10WHOClamlConverter",
    "ops": f"{_PKG}.OPSClamlConverter",
    "icdo3": f"{_PKG}.ICDO3ClamlConverter",
    "icf": f"{_PKG}.ICFClamlConverter",
    "generic": f"{_PKG}.GenericClamlConverter",
}

# FHIR CodeSystem property codes tfc emits (converter/clamlv2/PropertyHelper.java).
_PROP_INCLUSION = "inclusion"
_PROP_CLASSKIND = "classKind"

log = logging.getLogger(__name__)

# tfc renders ClaML <Reference> children into the rubric string it puts on the
# `inclusion` property (ClamlHelper hard-codes
# TfcConstants.DEFAULT_CONVERT_RENDER_REFERENCES_TO_STRING = true on that path; the
# configurable ConverterConfiguration.renderReferencesInDisplay only affects
# displays). Measured against ICD-10-GM 2026, it renders them PARENTHESIZED, and not
# only at the end of the string:
#
#   "Akute Chagas-Krankheit mit: Myokarditis (I41.2*)"
#   "Atemwegskrankheiten bei: Dermatomyositis (M33.0-M33.1†)"
#   "Arthritis (M01.3-*) † durch Salmonellen"
#
# A parenthesis holding nothing but codes and dagger/star markers is unambiguously a
# cross-reference, never query language — so that is the only thing stripped. The
# parenthetical must consist ENTIRELY of code-shaped tokens, which keeps "(chronisch)",
# "(mit)", "(und der Leber)" and "(B12-Mangel)" intact.
#
# Deliberately NOT stripped: bare codes in running prose ("Zustaende, klassifizierbar
# unter C50.-", "Unter A15.0 aufgefuehrte Zustaende"). There the code is grammatically
# load-bearing and removing it leaves a dangling preposition. Those rubrics are notes
# rather than synonyms; filtering them out is a separate question from this cleanup.
_CODE = r"[A-Z]\d{2}(?:\.[\d\-]{1,3})?"
_PAREN_REF = re.compile(
    rf"\s*\(\s*{_CODE}(?:\s*[-–,]\s*{_CODE})*\s*[*†!+]*\s*\)"
)
# Dagger/star markers orphaned once their parenthesized code is gone.
_ORPHAN_MARKER = re.compile(r"\s+[*†!+]+(?=\s|$)")


def strip_reference_codes(text: str) -> str:
    """Remove parenthesized cross-reference codes from an inclusion rubric.

    Returns the original string if stripping would empty it (a rubric that is
    nothing but a reference has no query value either way, but callers filter on
    emptiness and should see the input unchanged).
    """
    out = _PAREN_REF.sub("", text)
    if out == text:
        return text
    out = _ORPHAN_MARKER.sub("", out)
    out = re.sub(r"\s{2,}", " ", out).strip().rstrip(",;:")
    return out or text


# --------------------------------------------------------------------------------------
# JVM lifecycle
# --------------------------------------------------------------------------------------

def start_jvm(jar: Path | str = DEFAULT_JAR, heap: str = "4g") -> None:
    """Boot the JVM against the tfc fat jar (idempotent; JVM starts once per process)."""
    if jpype.isJVMStarted():
        return
    jar = Path(jar)
    if not jar.exists():
        raise FileNotFoundError(
            f"tfc jar not found at {jar}."
        )
    jpype.startJVM(f"-Xmx{heap}", classpath=[str(jar)], convertStrings=False)


# --------------------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------------------

def load_claml(
    claml_xml: Path | str,
    terminology: str = "icd10gm",
    jar: Path | str = DEFAULT_JAR,
    keep_rubrics: tuple[str, ...] = ("inclusion",),
    strip_references: bool = True,
) -> dict[str, Concept]:
    """Parse a ClaML XML file via tfc and return {code: Concept}.

    `terminology` selects the converter (and thus modifier-expansion defaults); see
    CONVERTERS. Post-coordinated codes are expanded into real concepts for the systems
    that support it (icd10gm / icd10who / ops).

    `keep_rubrics`: rubric kinds to force back ON as concept properties. The BfArM
    default converter configs put `inclusion` (and exclusion/note/...) on an
    `excludedRubricProperties` "simplification" list, so the FHIR package omits them.
    The benchmark needs the ClaML Inklusiva as query material, so by default we remove
    `inclusion` from that exclusion set. Pass `()` to reproduce the stock package.

    `strip_references`: drop cross-reference codes that tfc renders into the rubric
    text (see `strip_trailing_refs`). On by default — a query string must not carry
    the answer's code.
    """
    if terminology not in CONVERTERS:
        raise ValueError(f"unknown terminology {terminology!r}; one of {list(CONVERTERS)}")

    start_jvm(jar)
    from java.nio.file import Paths  # type: ignore  (available post-startJVM)
    from java.util import HashSet  # type: ignore

    ClamlLoader = jpype.JClass(_CLAML_LOADER)
    Converter = jpype.JClass(CONVERTERS[terminology])

    claml = ClamlLoader.load(Paths.get(str(claml_xml)))
    config = Converter.getDefaultConverterConfiguration()

    if keep_rubrics:
        excluded = {str(x) for x in config.getExcludedRubricProperties()}
        excluded.difference_update(keep_rubrics)
        js = HashSet()
        for x in excluded:
            js.add(x)
        config.setExcludedRubricProperties(js)

    resources = Converter(claml, config).convert()

    codesystem = _pick_main_codesystem(resources)
    out: dict[str, Concept] = {}
    _walk(codesystem.getConcept(), out, parent=None)
    if strip_references:
        _strip_references(out)
    return out


def _strip_references(concepts: dict[str, Concept]) -> None:
    """In-place removal of parenthesized cross-reference codes from every synonym."""
    changed = 0
    for c in concepts.values():
        cleaned = []
        for s in c.synonyms:
            stripped = strip_reference_codes(s)
            changed += stripped != s
            cleaned.append(stripped)
        c.synonyms = [s for s in dedup(cleaned) if s and s != c.preferred]
    if changed:
        log.info("Stripped cross-reference codes from %d inclusion rubrics.", changed)


def _pick_main_codesystem(resources):
    """The ClaML converter emits one main CodeSystem; pick the concept-richest one."""
    cs_map = resources.getCodeSystems()
    values = list(cs_map.values())
    if not values:
        raise RuntimeError("tfc converter returned no CodeSystem")
    return max(values, key=lambda cs: cs.getConcept().size())


def _walk(concept_list, out: dict[str, Concept], parent: str | None = None) -> None:
    """Depth-first over FHIR concepts (handles both flat and nested CodeSystems).

    `synonym`-split query material (`synonyms`) is the union of the ClaML
    `inclusion` (Inklusiva) property values and the FHIR `designation[]` entries —
    for ICD-10-GM only the former exist (its real synonym thesaurus is the Alpha-ID
    index); for other systems designations may carry synonyms too. Both play the
    same role.

    `parent` is threaded through the recursion so each concept records its enclosing
    code, which the builder turns into corpus-document context for terminologies
    whose leaf labels are fragments (OPS, ICF).
    """
    for c in concept_list:
        code = str(c.getCode())
        display = c.getDisplay()
        inclusions: list[str] = []
        kind: str | None = None
        for p in c.getProperty():
            pcode = str(p.getCode())
            if pcode == _PROP_INCLUSION:
                inclusions.append(_prop_str(p))
            elif pcode == _PROP_CLASSKIND:
                kind = _prop_str(p)
        designations = [norm(str(d.getValue())) for d in c.getDesignation() if d.getValue() is not None]

        # Preferred term: the FHIR `display` when tfc sets it (ICD-10-GM), else the
        # first designation — ICD-10-WHO / ICD-O-3 / ICF leave `display` empty and
        # carry the preferred label as a single untyped designation. Any remaining
        # designations are synonyms.
        display_txt = norm(str(display)) if display is not None else ""
        if display_txt:
            preferred, syn_designations = display_txt, designations
        elif designations:
            preferred, syn_designations = designations[0], designations[1:]
        else:
            preferred, syn_designations = "", []

        synonyms = [s for s in dedup([norm(s) for s in inclusions] + syn_designations)
                    if s and s != preferred]
        out[code] = Concept(code=code, preferred=preferred, synonyms=synonyms,
                            kind=kind, parent=parent)

        children = c.getConcept()
        if children is not None and children.size() > 0:
            _walk(children, out, parent=code)


def _prop_str(prop) -> str:
    """String value of a FHIR CodeSystem concept property (STRING/CODE types)."""
    val = prop.getValue()
    if val is None:
        return ""
    prim = val.primitiveValue()
    return str(prim) if prim is not None else ""


# --------------------------------------------------------------------------------------
# Orphanet (ORPHAcodes)
# --------------------------------------------------------------------------------------

# Orphanet marks retired concepts in `Totalstatus`. The 2025 pack spells the *live*
# value two ways -- "Active" (9,426) and "Aktiv" (358) -- so testing for the active
# spelling would silently drop 358 valid concepts. The three retired values all start
# with "Inaktiv:" ("Inaktiv: veraltet" 988, "Inaktiv: abgelehnt" 323, "Inaktiv: Nicht
# selten in Europa" 144), so match on that instead.
# German "Inaktiv: ...", English "Inactive: ..." (the same 1,455 codes of 2025).
_ORPHA_INACTIVE_PREFIX = ("inaktiv", "inactive")


def load_orphanet(
    nomenclature_xml: Path | str,
    jar: Path | str = DEFAULT_JAR,
    keep_inactive: bool = False,
) -> dict[str, Concept]:
    """Parse an Orphanet nomenclature XML via tfc and return {orpha_code: Concept}.

    Reads `ORPHAnomenclature_de.xml` (the German Orphanet nomenclature pack; the
    English pack's `ORPHAnomenclature_en_<year>.xml` has the same schema) through
    tfc's `OrphanetLoader`, mapping each `Disorder` onto the shared model:

      preferred  <- Name              the official German label -> corpus document
      synonyms   <- SynonymList       German synonyms -> `synonym` split queries
      kind       <- DisorderType      Krankheit / Kategorie / Klinischer Subtyp / ...
      parent     <- None              Orphanet's hierarchy lives in the separate
                                      ORPHAclassification files, which tfc itself
                                      leaves unprocessed (feature-flagged off)

    `keep_inactive`: keep concepts whose `Totalstatus` is retired (veraltet /
    abgelehnt / nicht selten in Europa). Off by default and free of cost: measured on
    the 2026 Alpha-ID-SE, **no** index phrase points at a retired ORPHAcode (0 of
    19,352), so dropping them removes 1,455 dead corpus documents without losing a
    single query. The live terminology server is no substitute here -- its ORPHA
    CodeSystem reports every one of the 11,239 concepts as active.
    """
    start_jvm(jar)
    from java.nio.file import Paths  # type: ignore  (available post-startJVM)

    OrphanetLoader = jpype.JClass(_ORPHANET_LOADER)
    nomenclature = OrphanetLoader.loadNomenclature(Paths.get(str(nomenclature_xml)))

    out: dict[str, Concept] = {}
    dropped = 0
    for disorder in nomenclature.getDisorderList().getDisorder():
        status = _element_text(disorder.getTotalstatus())
        if not keep_inactive and status.lower().startswith(_ORPHA_INACTIVE_PREFIX):
            dropped += 1
            continue

        preferred = _element_text(disorder.getName())
        synonym_list = disorder.getSynonymList()
        synonyms = (
            [norm(str(s.getValue())) for s in synonym_list.getSynonym()
             if s.getValue() is not None]
            if synonym_list is not None else []
        )
        disorder_type = disorder.getDisorderType()
        out[str(disorder.getOrphaCode())] = Concept(
            code=str(disorder.getOrphaCode()),
            preferred=preferred,
            synonyms=[s for s in dedup(synonyms) if s and s != preferred],
            kind=_element_text(disorder_type.getName()) if disorder_type is not None else None,
        )

    log.info("Orphanet: %d concepts loaded, %d retired ones dropped.", len(out), dropped)
    return out


def _element_text(element) -> str:
    """Normalized text of an Orphanet `<X lang="de">text</X>` element (or "")."""
    if element is None:
        return ""
    value = element.getValue()
    return norm(str(value)) if value is not None else ""
