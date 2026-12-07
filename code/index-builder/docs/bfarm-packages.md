# BfArM FHIR terminology packages

The Lucene index is built from **FHIR packages** (`bfarm.terminologien.*.tgz`)
served by the BfArM *Zentraler Terminologieserver* (ZTS),
<https://terminologien.bfarm.de>. These are **not** the ClaML/Alpha-ID ZIPs from
the BfArM Download-Center — those are the source format and cannot be fed to this
pipeline.

## How the download works

The package *metadata* is public, but downloading a protected package's tarball
requires a JWT ("Download-Token") that certifies you accepted its
Downloadbedingungen. It is **not** an account/login token — it is the API
equivalent of ticking the "I accept" box on the website
([API docs](https://terminologien.bfarm.de/fhirpackages.html)):

1. `POST /api/generate-token` with body `{"packages":[<names>]}` → returns `{"token": "<JWT>"}`
2. `GET /packages/<name>/<version>` with header `Authorization: Bearer <JWT>` → the `.tgz`

`download-fhir-packages.sh` in this folder does both steps for all packages below.

## Packages indexed (pinned versions)

| Terminology | Package | Version | Review conditions (clickable) |
|---|---|---|---|
| ICD-10-GM (diagnoses) | `bfarm.terminologien.icd10gm` | 2026.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.icd10gm-conditions.html> |
| ICD-10-WHO (diagnoses) | `bfarm.terminologien.icd10who` | 2019.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.icd10who-conditions.html> |
| ICD-O-3 (oncology) | `bfarm.terminologien.icdo3` | 2019.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.icdo3-conditions.html> |
| ICF (functioning) | `bfarm.terminologien.icf` | 2005.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.icf-conditions.html> |
| OPS (procedures) | `bfarm.terminologien.ops` | 2026.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.ops-conditions.html> |
| ORPHAcodes (rare disease) | `bfarm.terminologien.orphacodes` | 2025.0.0 | <https://terminologien.bfarm.de/bfarm.terminologien.orphacodes-conditions.html> |

> The ZTS packages are not the whole index. SNOMED CT and LOINC are in it too, but
> they come from the **termzilla terminology server** at build time, not from a
> `.tgz` in `input/` — see [Terminologies not from FHIR packages](#terminologies-not-from-fhir-packages).

## Terminologies not from FHIR packages

Two terminologies are pulled from termzilla (`ValueSet/$expand`) by the Python
stage and written into the same pipe-separated CSV interchange the Java exporter
produces, so embedding and indexing treat them like any other terminology. Both
are **build-time** sources — termzilla is never in a user request path.

| Terminology | Source | Scope | Skip flag |
|---|---|---|---|
| SNOMED CT (German edition) | termzilla `$expand`, `is-a 138875005`, release pinned to `20260515` | concepts with a German term; display + German synonyms in the CSV, the display only in the index (118,790 documents, since 2026-11-04) | `--no-snomed` |
| SNOMED CT, English (same edition, `snomed-ct-en.csv`, 0.2.8+) | the same `$expand` with `displayLanguage=en-US` | all 379,991 concepts; en-US display + English synonyms (en-US/en-GB/en, case-insensitively distinct), no FSNs -- 638,241 rows in the CSV, the 379,989 displays in the index (since 2026-11-04); their own lexical fields (`text_word@en`, `embedding.<model>.<variant>@en`) | dev: `--skip snomed-ct-en` |
| LOINC 2.82 (de-DE) | termzilla `$expand` of `http://loinc.org/vs` | active concepts with a German `LONG_COMMON_NAME` — 18,010 of 109,325 | `--no-loinc` |

Both are **on by default** and a fetch failure fails the build: an index that
silently lost a terminology must not ship as a green artifact. Both are also
**pinned** to an exact release (`--snomed-version`, `--loinc-version`) rather than
taking whatever the server currently serves — termzilla holds six German SNOMED
editions and seven LOINC releases, so an unpinned build could change content with
no code change. The releases land in `index-metadata.json` (`snomed_edition`,
`loinc_version`, and `terminologies`), so every build is attributable.

### Why LOINC is not a package

`bfarm.terminologien.loinc` exists on the ZTS, but it ships the de-DE *linguistic
variants* as CodeSystem **supplements** against `http://loinc.org` without the base
CodeSystem (BfArM cannot redistribute it). `FhirTermsResourceLoader` drops both
halves — it skips `http://loinc.org` by URL and skips `content: not-present` — so
there would be nothing for `CommonSupplementProcessor` to merge into. termzilla has
already joined the base release with the de-DE variant, which is why we read the
assembled result instead of re-implementing the join.

### Scope caveat

Only **17.1%** of LOINC 2.82 (18,712 of 109,325 concepts) carries a German label;
the German-only rule is deliberate (same as SNOMED), but "LOINC is in the index"
must not be read as "all of LOINC is in the index". The German
`FullySpecifiedName` (LOINC's six-axis colon string) is available for every German
concept and stays **off** — enable with `--loinc-include-fsn` if a benchmark run
justifies doubling LOINC's row count. Inactive concepts (702) are dropped.

### Licences

- **LOINC** is published by the Regenstrief Institute under the
  [LOINC License](https://loinc.org/license/) — free of charge, redistribution
  permitted with the required notice. The de-DE linguistic variant is distributed
  by BfArM. The produced index artifact contains LOINC content and therefore
  carries that notice; see [`NOTICE.md`](../NOTICE.md).
- **SNOMED CT** content is used under the German national affiliate licence
  (internal use on German territory); the produced index artifact contains
  licensed SNOMED content.

## Browse in the browser

All terminologies: <https://terminologien.bfarm.de/kodiersysteme.html>
(pick a package → accept conditions → download). The direct `.tgz` URLs
(`…/packages/<name>/<version>`) return **401** without the token, so they are
not click-to-download — use the website flow or `scripts/download-fhir-packages.sh`.

## Re-fetch

```bash
./scripts/download-fhir-packages.sh   # → input/*.tgz
```

The original build published each terminology as its own package in a private registry, at its own
BfArM version (`bfarm.terminologien.ops/2026.0.0`, …) — so the registry
listing reads as the input manifest, and bumping one terminology means one
upload and one changed line in the `Dockerfile`, not a re-cut of everything.
The versions above are the pins; the `Dockerfile` list is where they take
effect, and `index-metadata.json` records the sha256 of every file that was
actually consumed.
