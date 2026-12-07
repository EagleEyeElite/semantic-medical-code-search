"""Alpha-ID / alphabet-index source — BfArM alphabet files -> `index` query pairs.

Parses the pipe-delimited BfArM alphabet ("Alphabetisches Verzeichnis") files
into ``(code, phrase)`` tuples. These phrases are colloquial/clinical index
entries pointing at a terminology code, which makes them the source of the
benchmark's primary `index` split: query material only, never corpus documents
(see ``retrieval_benchmark.concept``).

Nothing off-the-shelf handles Alpha-ID — not even the tfc ClaML converter,
which only covers the classification files proper — so this small Python
parser is migrated verbatim from the predecessor repo.

Four published layouts exist, all pipe-delimited and auto-detected by default:

  se       Alpha-ID-SE (ICD-10-GM; ~90k rows), 8 fields:
           0 valid  1 alphaId  2 primaryKey1  3 starKey  4 additionalKey
           5 primaryKey2  6 orphaCode  7 text
           The "SE" is *Seltene Erkrankungen*: field 6 carries the row's
           Orpha-Kennnummer where one exists (19,352 of 89,304 valid rows on the 2026
           file). `target="orpha"` reads that column instead of the ICD-10-GM keys,
           which is what makes an `index` split for the ORPHA dataset possible.
  classic  older ICD-10-GM alpha_edvtxt, 8 fields:
           0 codingType  1 id  2 printLabel  3 primaryKey1  4 starKey
           5 additionalKey  6 primaryKey2  7 text
  who      ICD-10-WHO alphabet (Band 3), 7 fields:
           0 valid  1 id  2 flag  3 code  4/5 keys  6 text
  ops      OPS alphabet, 5 fields:
           0 valid  1 id  2 code  3 sideCode  4 text

Rows whose code column is empty are pure "siehe"/see-also cross-references and
are skipped; trailing ``* ! † + #`` markers are stripped from codes. The ``#`` is
the OPS laterality marker ("Seitenangabe erforderlich") and is by far the most
consequential of them: 23,541 of the 48,539 OPS alphabet rows carry it, and if it
is left on the code, every one of those queries misses the corpus and is silently
remapped to a coarser ancestor.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..concept import norm

# Alpha-ID-SE ids look like I12345; their presence in field 1 marks the SE layout.
_ALPHAID_RE = re.compile(r"^I\d+$")

# Alpha-ID codes can carry dagger/star/exclamation markers (†/+ , * , !) and the OPS
# laterality marker (#); strip them to reach the base code that exists in the corpus.
_CODE_SUFFIX = re.compile(r"[*!†+#]+$")

# The four published BfArM alphabet layouts, all pipe-delimited. Each entry is
# min_fields, the code column ("code", fixed-column layouts only), the text column,
# and — where the layout has one — the Orpha-Kennnummer column. The code column being
# empty marks a pure "siehe"/see-also cross-reference row, which is skipped.
_ALPHA_LAYOUTS = {
    "se":      {"min": 8, "text": 7, "orpha": 6},
    "classic": {"min": 8, "text": 7},
    "who":     {"min": 7, "code": 3, "text": 6},
    "ops":     {"min": 5, "code": 2, "text": 4},
}


def _alpha_lines(path: Path) -> list[str]:
    """Read non-empty lines from an alphabet file, or all *edvtxt*.txt in a dir.

    The ICD-10-WHO alphabet ships split across teil1/teil2 files, so a directory
    is accepted and every part is concatenated (liesmich/readme files excluded).
    """
    if path.is_dir():
        files = sorted(p for p in path.glob("**/*edvtxt*.txt")
                       if "lies" not in p.name.lower() and "readme" not in p.name.lower())
        if not files:
            raise SystemExit(f"No *edvtxt*.txt alphabet files under {path}")
    else:
        files = [path]
    out: list[str] = []
    for fp in files:
        with fp.open(encoding="utf-8") as fh:
            out.extend(ln.rstrip("\n") for ln in fh if ln.strip())
    return out


def _detect_alphaid_format(lines: list[str]) -> str:
    """Guess the layout from the modal field count (and the SE alphaId marker)."""
    widths = Counter(ln.count("|") + 1 for ln in lines if ln.count("|") >= 4)
    width = widths.most_common(1)[0][0] if widths else 8
    if width >= 8:  # SE and classic are both 8-wide; SE carries an I-prefixed id.
        se = sum(1 for ln in lines if len(ln.split("|")) >= 8 and _ALPHAID_RE.match(ln.split("|")[1].strip()))
        return "se" if se >= max(1, len(lines) // 4) else "classic"
    return "who" if width == 7 else "ops"


def parse_alphaid(
    path: Path, fmt: str = "auto", *, target: str = "icd"
) -> list[tuple[str, str]]:
    """Return (code, phrase) pairs from a BfArM alphabet file (or directory).

    Handles all four published layouts (see ``_ALPHA_LAYOUTS``), auto-detected by
    default. For the fixed-column layouts (who/ops) an empty code column marks a
    "siehe" cross-reference and is skipped; for se/classic the codingType selects
    which key column holds the code. Trailing *, !, †, + and # markers are stripped
    to the base code, and text is re-joined so a stray '|' inside a phrase is preserved.

    ``target="orpha"`` (Alpha-ID-SE only) reads the Orpha-Kennnummer column instead of
    the ICD-10-GM keys, so the same file yields the `index` split for either dataset.
    Rows without an Orpha-Kennnummer are simply skipped, like any other empty code.
    """
    lines = _alpha_lines(path)
    if fmt == "auto":
        fmt = _detect_alphaid_format(lines[:2000])
    layout = _ALPHA_LAYOUTS[fmt]
    text_idx = layout["text"]
    if target not in ("icd", "orpha"):
        raise ValueError(f"unknown target {target!r}; one of 'icd', 'orpha'")
    if target == "orpha" and "orpha" not in layout:
        raise ValueError(
            f"the {fmt!r} alphabet layout carries no Orpha-Kennnummer column; "
            "only Alpha-ID-SE ('se') does"
        )

    pairs: list[tuple[str, str]] = []
    for line in lines:
        f = [x.strip() for x in line.split("|")]
        if len(f) < layout["min"]:
            continue
        if fmt == "se":
            if f[0] != "1":
                continue  # skip deprecated (historical) entries
            code = f[layout["orpha"]] if target == "orpha" else (f[2] or f[4])
        elif fmt == "classic":
            if f[0] == "1":
                code = f[3]
            elif f[0] == "5":
                code = f[5]
            else:
                continue
        else:  # who / ops: fixed code column, empty = cross-reference row
            code = f[layout["code"]]
        code = _CODE_SUFFIX.sub("", code).strip()
        text = norm("|".join(f[text_idx:]))
        if code and text:
            pairs.append((code, text))
    return pairs
