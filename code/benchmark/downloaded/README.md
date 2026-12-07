# `downloaded/` — raw licensed source archives (git-ignored)

Place the downloaded terminology archives here (ZIPs, the Orphanet XML, the SNOMED
release zip). **Everything in this folder except this README is git-ignored and
must never be committed** — the BfArM / LOINC / SNOMED files are licensed.

See [`../docs/downloads.md`](../docs/downloads.md) for every download link, then run
`bash ../scripts/extract_sources.sh` to unpack into `../data/`.
