#!/bin/bash
# Download the BfArM FHIR terminology packages this project indexes.
#
# The BfArM "Zentraler Terminologieserver" (terminologien.bfarm.de) serves the
# tarballs from an NPM-compatible package registry, but the *download* of a
# protected package requires a JWT that certifies you have read and accepted
# the package's Downloadbedingungen (download conditions). This script obtains
# that token via the public Token API and pulls every package into input/.
#
# Running this script therefore constitutes accepting BfArM's download
# conditions for the listed packages. Review them first (links below and in
# BFARM-PACKAGES.md). The codes themselves are free to use in the German
# healthcare context; the conditions are essentially attribution / no-warranty.
#
# Usage:
#   ./scripts/download-fhir-packages.sh            # into ./input
#   ./scripts/download-fhir-packages.sh /some/dir  # into /some/dir
#
set -euo pipefail

REGISTRY="https://terminologien.bfarm.de"
OUT_DIR="${1:-input}"

# name:version  — pinned to the versions this project's index is built from.
# 'latest' at time of writing; bump deliberately (a version bump = a new index).
PACKAGES=(
  "bfarm.terminologien.icd10gm:2026.0.0"
  "bfarm.terminologien.icd10who:2019.0.0"
  "bfarm.terminologien.icdo3:2019.0.0"
  "bfarm.terminologien.icf:2005.0.0"
  "bfarm.terminologien.ops:2026.0.0"
  "bfarm.terminologien.orphacodes:2025.0.0"
)

mkdir -p "$OUT_DIR"

# 1. One token covering every package (JSON body: {"packages":[...]}).
names_json=$(printf '"%s",' "${PACKAGES[@]%%:*}"); names_json="[${names_json%,}]"
echo "Requesting download token (accepts Downloadbedingungen for ${#PACKAGES[@]} packages)..."
TOKEN=$(curl -fsS -X POST "$REGISTRY/api/generate-token" \
  -H 'Content-Type: application/json' \
  -d "{\"packages\":$names_json}" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['token'])")

# 2. Pull each package/version with the token as a Bearer header.
for spec in "${PACKAGES[@]}"; do
  name="${spec%%:*}"; ver="${spec##*:}"; file="$OUT_DIR/${name}-${ver}.tgz"
  echo "  ↓ ${name} ${ver}"
  curl -fsS -H "Authorization: Bearer $TOKEN" \
    "$REGISTRY/packages/${name}/${ver}" -o "$file"
  # sanity: must be a real FHIR package (has package/package.json).
  # grep -c reads the whole listing, avoiding a SIGPIPE under `set -o pipefail`
  # that `grep -q` would trigger by closing the pipe on first match.
  if [ "$(tar -tzf "$file" 2>/dev/null | grep -c 'package/package.json' || true)" = "0" ]; then
    echo "    ✗ $file is not a valid FHIR package" >&2; exit 1
  fi
done

echo "✓ ${#PACKAGES[@]} FHIR packages in ${OUT_DIR}/"
