# In-process ClaML loading via `tfc` (JPype bridge)

`src/retrieval_benchmark/tfc_bridge.py` loads BfArM ClaML terminologies by calling
the Java **tfc** (Terminology Format Converter) converter **in-process** through
JPype — no CLI, no FHIR `.tgz` on disk, no data round-trip.

```python
from retrieval_benchmark.tfc_bridge import load_claml

concepts = load_claml(
    "data/icd10gm2026syst-claml/Klassifikationsdateien/icd10gm2026syst_claml_20250912.xml",
    terminology="icd10gm",
)
# {code: Concept(code, preferred, inclusions, synonyms, kind)}
```

Under the hood it boots a JVM against the fat jar and runs exactly what tfc's
`Icd10Gm.processSystClaml` does internally:

```java
ClaML claml = ClamlLoader.load(path);
ClamlConverter conv = new ICD10GMClamlConverter(claml, ICD10GMClamlConverter.getDefaultConverterConfiguration());
Resources resources = conv.convert();                         // ModifiedBy already expanded
CodeSystem cs = (CodeSystem) resources.getCodeSystems().values().iterator().next();
```

The HAPI FHIR `CodeSystem` is then walked in Python.

## Why this over the CLI

The `tfc` CLI (`java -jar tfc.jar bfarm ...`) writes a FHIR package to disk that you'd
re-parse. Calling the converter directly hands back the live `CodeSystem` object — the
"direct in-process data transfer" we want — and lets us flip converter config flags
(e.g. re-enable inclusion terms, below) that the CLI's stock package bakes off.

## The fat jar

The **shaded release jar bundles every dependency**, so JPype loads it standalone. It
is git-ignored (`*.jar`) and expected at `vendor/tfc/tfc-1.3.0.jar`. Requirements: a
JRE/JDK 21 on PATH (JPype starts a real JVM in-process).

## What you get, mapped to the BEIR build

| BEIR field | Source in the FHIR CodeSystem |
|---|---|
| corpus title | `concept.display` (official preferred term) |
| **`synonym` queries** | property `code="inclusion"` (ClaML Inklusiva) |
| synonyms | `concept.designation[]` |
| corpus filter | property `code="classKind"` = `category` / `block` / `chapter` |

### Post-coordination is expanded

`ICD10GMClamlConverter` runs with `applyModifiers=true`, so codes whose 4th/5th
character comes from `ModifiedBy` templates (e.g. `E11.9`, `M54.99`, `E11.20`) become
**real `category` concepts** instead of silently collapsing to a coarser ancestor.
Verified: ICD-10-GM 2026 yields **17,177 concepts** (22 chapter / 250 block /
16,905 category).

### Inclusion terms are re-enabled

The BfArM default converter config lists `synonym` (plus exclusion/note/definition/
coding-hint/text) on `excludedRubricProperties` as a "simplification", so the stock
FHIR package omits them. The benchmark needs the Inklusiva as `synonym`-split queries, so
`load_claml` removes `synonym` from that exclusion set by default
(`keep_rubrics=("inclusion",)`; pass `()` to reproduce the stock package). Result for
ICD-10-GM 2026: **18,686 inclusion terms across 6,779 concepts**.

> Note: ICD-10-GM `designation[]` is empty — its real synonym thesaurus lives in the
> **Alpha-ID** file, not the ClaML (and Alpha-ID is not wired into tfc's CLI/converter;
> keep the lean Python Alpha-ID parser for the `lookup` split). ORPHA/LOINC synonyms come from
> their own parsers.

## Supported terminologies

`CONVERTERS` maps `icd10gm`, `icd10who`, `ops`, `icdo3`, `icf` (and `generic`) to their
tfc converter classes. Modifier expansion applies to `icd10gm` / `icd10who` / `ops`.
