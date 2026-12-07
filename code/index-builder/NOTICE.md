# Third-party terminology content

The Lucene index produced by this project contains content from the terminologies
below. The index artifact published to the GitLab Package Registry carries this
notice with it.

## LOINC

This material contains content from LOINC® (<https://loinc.org>). LOINC is
copyright © 1995–2026, Regenstrief Institute, Inc. and the Logical Observation
Identifiers Names and Codes (LOINC) Committee and is available at no cost under
the licence at <https://loinc.org/license/>. LOINC® is a registered United States
trademark of Regenstrief Institute, Inc.

The German (de-DE) linguistic variant is published as the
`bfarm.terminologien.loinc` package by the BfArM *Zentraler Terminologieserver*
(<https://terminologien.bfarm.de>) and is read here via the termzilla terminology
server, which joins it with the base LOINC release.

Indexed scope: LOINC 2.82, active concepts carrying a German `LONG_COMMON_NAME`
(18,010 of 109,325). This is a subset of LOINC, not the full release.

## SNOMED CT

Content is used under the German national SNOMED CT affiliate licence (internal
use on German territory). The produced index artifact therefore contains licensed
SNOMED CT content and must not be redistributed outside that licence.

Indexed scope: SNOMED CT German edition (module `11000274103`), concepts carrying
a German term; and, since 0.2.8, the English descriptions of the same edition
(the International content it contains): every concept's en-US display and its
English synonyms, no fully specified names.

## BfArM classifications

ICD-10-GM, ICD-10-WHO, ICD-O-3, ICF, OPS and ORPHAcodes are indexed from the FHIR
packages published by the BfArM *Zentraler Terminologieserver* under each
package's Downloadbedingungen — see
[`docs/bfarm-packages.md`](docs/bfarm-packages.md) for
the pinned versions and the links to each package's conditions.
