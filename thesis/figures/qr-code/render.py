#!/usr/bin/env python3
"""Convert the QR code for the demonstrator link to the PDF the thesis includes.

    qr-code.svg  (start)  ->  qr-code.pdf  (end)

qr-code.svg is generated, unmodified, by the QR notebook of the business-card repo
(github.com/EagleEyeElite/buisness-card, src/02-art/qr/qr_code.ipynb, 2026-12-05) with
CONTENT = "https://qr.conrad-klaus.de/xxxxxxxxxxxxxxxxxxxxxx" and FILL = "#000000". The
notebook scan-tests the code and asserts it has no seams. The thesis prints the same URL
in the caption (Ch. 6, fig:live-system-qr). If the link changes, regenerate the SVG there
and rerun this script.

No cropping, on purpose: the SVG's viewBox (62 62 1023 1023) already IS the symbol,
33 modules x 31 units, with the finder patterns touching all four edges. svglib maps it
1:1 to a 767.25 bp page (1 px = 0.75 bp), i.e. 23.25 bp per module. Running it through
the shared `pdf_crop` (pdfCropMargins) rounded that box to whole/half points and shaved
0.25-0.5 bp off three edges, which cut into the outer modules. The check below makes
sure the page stays exactly the module grid. The quiet zone is left to the layout (the
figure sits on white page space).

Run:  uv run python qr-code/render.py
The PDF is copied by hand into thesis/thesis/assets/figures/.
"""
from __future__ import annotations

import re
from pathlib import Path

from svg_to_pdf import to_pdf

HERE = Path(__file__).parent
MODULES = 33  # QR version 4: 17 + 4*4


def main() -> None:
    svg = HERE / "qr-code.svg"
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg.read_text()).group(1).split()]
    side = vb[2]
    assert vb[2] == vb[3], f"viewBox not square: {vb}"
    assert side % MODULES == 0, f"viewBox side {side} is not a whole number of {MODULES} modules"

    out = to_pdf(svg, HERE / "qr-code.pdf", crop=False)

    # reportlab writes the page box uncompressed: /MediaBox [ 0 0 w h ]
    m = re.search(rb"/MediaBox\s*\[\s*([^\]]+)\]", out.read_bytes())
    box = [float(v) for v in m.group(1).split()]
    expected = [0.0, 0.0, side * 0.75, side * 0.75]
    assert box == expected, f"page box {box} != module grid {expected}"
    print(f"converted {svg.name} -> {out.name}: {box[2]} bp, "
          f"{MODULES} modules of {side / MODULES * 0.75} bp, no crop")


if __name__ == "__main__":
    main()
