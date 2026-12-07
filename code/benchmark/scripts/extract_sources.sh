#!/usr/bin/env bash
# Unzip the licensed source archives from downloaded/ into data/<name>/.
# Idempotent: re-running re-extracts. Non-zip sources (e.g. the Orphanet XML) are
# copied through. See docs/downloads.md for where to obtain each archive.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="downloaded"
DST="data"
mkdir -p "$DST"

shopt -s nullglob
found=0

for zip in "$SRC"/*.zip; do
  found=1
  name="$(basename "${zip%.zip}")"
  out="$DST/$name"
  echo ">> unzip $zip -> $out/"
  rm -rf "$out"
  mkdir -p "$out"
  unzip -q -o "$zip" -d "$out"
done

# Pass-through single-file sources (Orphanet nomenclature XML, etc.)
for f in "$SRC"/*.xml; do
  found=1
  echo ">> copy   $f -> $DST/"
  cp -f "$f" "$DST/"
done

if [ "$found" -eq 0 ]; then
  echo "No archives found in $SRC/. Download them first — see docs/downloads.md." >&2
  exit 1
fi

echo "Done. Extracted sources are under $DST/."
