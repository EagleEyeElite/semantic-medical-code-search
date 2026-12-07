"""Render Mermaid source to a vector PDF via self-hosted mermaid.ink (no browser).

The service it talks to is the pinned docker-compose colocated in this package:

    cd src/mermaid_to_pdf && docker compose up -d
"""
from __future__ import annotations

import base64
import json
import urllib.request
import zlib

import fitz  # PyMuPDF — to set the PDF /Title (mermaid.ink stamps it "mermaid")
from pdf_crop import crop_to_content

DEFAULT_SERVER = "http://localhost:3000"

__all__ = ["render", "DEFAULT_SERVER"]


def render(
    mermaid_source: str,
    *,
    server: str = DEFAULT_SERVER,
    background: str = "white",
    crop: bool = True,
    title: str = "",
) -> bytes:
    """Mermaid source -> vector PDF bytes via the mermaid.ink /pdf endpoint.

    Only the bare {"code": ...} state is sent, so an in-line %%{init}%% directive in
    the source (the wide diagram sets fontSize/edgeLabelBackground) is respected
    without clashing with a separate mermaid config.

    mermaid.ink's /pdf?fit leaves a fixed page margin (it sizes the page as
    clip.width + clip.x*2; no query option removes it, and mermaid's diagramPadding
    only shrinks the SVG-internal margin). With crop=True (default) the page is cropped
    tightly to the diagram with pdfCropMargins using Ghostscript's vector bounding box;
    output stays vector.

    `title` overwrites the PDF /Title metadata — mermaid.ink renders the diagram in an
    HTML page titled "mermaid", which headless Chrome stamps onto the PDF, so without
    this the title bar reads "mermaid". "" clears it.
    """
    state = json.dumps({"code": mermaid_source}, separators=(",", ":")).encode()
    token = base64.urlsafe_b64encode(zlib.compress(state, 9)).decode().rstrip("=")
    url = f"{server}/pdf/pako:{token}?fit&bgColor={background}"
    with urllib.request.urlopen(url, timeout=60) as response:
        pdf = response.read()
    if crop:
        pdf = crop_to_content(pdf)  # Ghostscript vector bbox (shared pdf_crop)
    return _set_title(pdf, title)


def _set_title(pdf: bytes, title: str) -> bytes:
    """Overwrite the PDF /Title metadata (vector content untouched)."""
    doc = fitz.open(stream=pdf, filetype="pdf")
    metadata = doc.metadata or {}
    metadata["title"] = title
    doc.set_metadata(metadata)
    return doc.tobytes(garbage=4, deflate=True)
