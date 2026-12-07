"""Terminology sources — each adapter yields the shared `Concept` model.

- `claml`     BfArM ClaML (ICD-10-GM/WHO, OPS, ICD-O-3, ICF) via the in-process tfc bridge
- `orphanet`  Orphanet ORPHAcodes (rare diseases) via the same tfc bridge
- `alphaid`   BfArM Alpha-ID / alphabet index files -> `index` (code, phrase) query pairs
              (ICD-10-GM keys by default, the Orpha-Kennnummer with `target="orpha"`)
- `snomed`    SNOMED CT German edition -> `snomed.build(out)` builds the dataset in one call
- `loinc`     LOINC German linguistic variant, release-pinned -> `loinc.build(out)`, same shape
- `termzilla` the low-level FHIR `$expand` client behind `snomed` and `loinc`
"""
