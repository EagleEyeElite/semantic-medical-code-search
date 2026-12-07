"""Convert an SVG to a vector PDF with svglib (pure Python, no system libraries).

Shared by every figure that exports SVG -> PDF (cover logos, static diagrams), so the
conversion is identical everywhere. matplotlib-generated figures should instead save
PDF directly (``fig.savefig(..., format="pdf")``) rather than round-tripping via SVG.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from pdf_crop import crop_to_content
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

__all__ = ["to_pdf"]


def to_pdf(svg: str | Path, out_path: str | Path, *, crop: bool = False) -> Path:
    """Render `svg` to a vector PDF at `out_path`.

    `svg` may be a file path, or raw SVG markup (a string containing ``<svg``).
    With crop=True the result is cropped tightly to its content (round-outward
    Ghostscript bbox, shared `pdf_crop`) — e.g. to trim the padding baked into a
    static SVG. Returns the output path. Raises if svglib cannot parse the SVG.
    """
    is_markup = isinstance(svg, str) and "<svg" in svg[:1024]
    if is_markup:
        with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
            f.write(svg)
            source = f.name
    else:
        source = str(svg)
    try:
        drawing = svg2rlg(source)
    finally:
        if is_markup:
            Path(source).unlink(missing_ok=True)
    if drawing is None:
        raise ValueError("svglib could not parse the SVG.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderPDF.drawToFile(drawing, str(out_path))
    if crop:
        out_path.write_bytes(crop_to_content(out_path.read_bytes()))
    return out_path
