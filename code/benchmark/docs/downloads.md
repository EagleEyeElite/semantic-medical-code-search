# Downloading the source terminologies

All corpora + synonyms are **German**. Every file below is **licensed** — the
`downloaded/` and `data/` folders are git-ignored and must **never** be committed.

Workflow:

1. Download each archive into `downloaded/` (links below; most BfArM links open a
   page where you tick the licence box, then the ZIP downloads).
2. Unzip into `data/` with `scripts/extract_sources.sh` (or by hand).
3. Point the builder at the extracted files.

```sh
# after placing the archives in downloaded/
bash scripts/extract_sources.sh        # downloaded/*.zip -> data/<name>/
```

---

## BfArM classifications (ClaML + Alpha-ID)

Download-Center: <https://www.bfarm.de/DE/Kodiersysteme/Services/Downloads/_node.html>.
FHIR variants (not needed for either split): <https://terminologien.bfarm.de/>.

| File | Terminology | Split | Download page |
|---|---|---|---|
| `icd10gm2026syst-claml.zip` | ICD-10-GM 2026 Systematik (ClaML) | index + inclusion | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/icd-10-gm/version2026/icd10gm2026syst-claml_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `alphaidse2026.zip` | Alpha-ID-SE 2026 (ICD-10-GM lookup split) | index | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/alpha-id/version2026/alphaidse2026_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `ops2026syst-claml.zip` | OPS 2026 Systematik (ClaML) | inclusion | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/ops/version2026/ops2026syst-claml_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `ops2026alpha-txt.zip` | OPS 2026 Alphabet (OPS lookup split) | index | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/ops/version2026/ops2026alpha-txt_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `icd10who2019syst-claml.zip` | ICD-10-WHO 2019 Systematik (ClaML) | inclusion | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/icd-10-who/version2019/icd10who2019syst-claml_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `icd10who2019alpha-txt.zip` | ICD-10-WHO 2019 Alphabet (WHO lookup split) | index | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/icd-10-who/version2019/icd10who2019alpha-txt_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `icdo3rev2-2019syst-claml-20210129.zip` | ICD-O-3 (2nd rev. 2019, ClaML) | inclusion | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/icd-o-3/revision2019/icdo3rev2-2019syst-claml-20210129_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |
| `icf2005syst-claml.zip` | ICF (Systematik, ClaML) | inclusion | [link](https://www.bfarm.de/SharedDocs/Downloads/DE/Kodiersysteme/klassifikationen/icf/icf2005syst-claml_zip.html?nn=841246&dlConfirm=true&calledFromDoc=841246) |

> For the `tfc` in-process ClaML loader, ICD-10-GM also wants the sibling
> `icd10gm2026syst-meta*.zip` and `icd10gm2026syst-ueberl*.zip` archives if you
> use the full `Icd10Gm` converter (metadata + transition maps). The lean ClaML
> path (`ClamlLoader.load` -> `ICD10GMClamlConverter`) needs only the `-claml` zip.

## External (not BfArM)

| File | Terminology | Source | Licence |
|---|---|---|---|
| `Loinc_2.82.zip` | LOINC 2.82 (German variant `deDE15` inside) | <https://loinc.org/downloads/> | Free account |
| `ORPHAnomenclature_de.xml` | Orphanet nomenclature, German | [raw file](https://raw.githubusercontent.com/orphanet-rare-diseases-issues/RD-CODE/master/ORPHAnomenclature/ORPHAnomenclature_de.xml) · [repo](https://github.com/orphanet-rare-diseases-issues/RD-CODE) | CC BY 4.0 |
| `ORPHAnomenclature_en_2025.xml` | Orphanet nomenclature, English, 2025 (the year of BfArM's `orphacodes` 2025.0.0 and of the German file) | [`Orphanet_Nomenclature_Pack_EN_2025.zip`](https://www.orphacode.org/data/previous_versions/Orphanet_Nomenclature_Pack_EN_2025.zip) (sha256 `200a2193…bdec31`) · [packs](https://www.orphacode.org/pack-nomenclature/) | CC BY 4.0 |

> `ORPHAnomenclature_de.xml` is a plain XML file, not a zip, so `extract_sources.sh`
> does not touch it — drop it straight into `data/orphanet/`. `build orpha` reads it
> in-process through tfc. Its `lookup` split additionally needs the BfArM
> **`alphaidse2026`** file above (same file ICD-10-GM uses; field 7 is the
> Orpha-Kennnummer). The English file comes out of the pack's zip
> (`unzip -j … Orphanet_Nomenclature_Pack_EN/ORPHAnomenclature_en_2025.xml -d
> data/orphanet/`); it is the file lucene-index-builder's `orphacodes-en.csv` is
> read from, so the English corpus is the index's English ORPHAcodes.

## SNOMED CT — licence-gated, handled separately

SNOMED is **not** an anonymous download. It is free **for use on German
territory** via an MLDS affiliate licence (<https://mlds.ihtsdotools.org/> — select
German; BfArM is the German National Release Center). The German edition ships
twice a year (May / Nov); grab the current release (e.g. `20260515`).

Release packages are archived in the `an internal SNOMED archive` repo (Git-LFS):
`Germany-Edition/<version>/input/SnomedCT_Germany-EditionRelease_PRODUCTION_*.zip`.
This benchmark does **not** parse RF2 itself — it scopes + reads SNOMED through the
`termzilla` FHIR server's `ValueSet/$expand`.

> Do **not** use the Austrian SNOMED edition — its licence is Austria-only.
