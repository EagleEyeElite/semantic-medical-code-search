"""Crop a PDF tightly to its content with Ghostscript's vector bounding box.

Shared by everything that crops a PDF (mermaid figures, optionally SVG exports).
`--gsBbox` reads the actual vector drawing operations, so the box rounds *outward* and
keeps every stroke whole (a box border flush against the edge is not bisected) — unlike
a raster bbox that rounds inward.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from pdfCropMargins import crop as _crop_margins

__all__ = ["crop_to_content", "require_ghostscript"]


def require_ghostscript() -> None:
    """Fail loudly if Ghostscript is not on PATH (needed for --gsBbox cropping).

    Note: Ghostscript is a system dependency — it cannot be pinned via pip/uv.lock
    (the `ghostscript` PyPI package is only a binding to a system libgs). The Python
    side is pinned in the lockfile, but the gs version is not (the committed figures
    were built with gs 10.07.1); to lock it fully, pin it via Docker / conda / your
    system package manager. This check turns a missing gs into an immediate, clear
    error instead of a silent skip.
    """
    if not any(shutil.which(name) for name in ("gs", "gswin64c", "gswin32c")):
        raise RuntimeError(
            "Ghostscript not found on PATH — required to crop the PDF "
            "(pdfCropMargins --gsBbox). Install it, e.g. `brew install ghostscript`."
        )


def crop_to_content(pdf: bytes, *, margin: float = 0.0) -> bytes:
    """Crop PDF bytes tightly to their content (round-outward, vector-preserving).

    margin: bp of breathing room added on every side (0 = flush to the ink). Use a
    small value when content sits at the very edge — e.g. bottom text whose round
    letters (e, c) would otherwise be shaved by a flush crop.

    Raises on a missing Ghostscript or a failed crop — never returns an uncropped PDF.
    """
    require_ghostscript()
    args = ["-p", "0", "--gsBbox"]
    if margin:
        args += ["-a", str(-float(margin))]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.pdf", Path(tmp) / "out.pdf"
        src.write_bytes(pdf)
        out_path, exit_code, _, _ = _crop_margins(
            args + ["-o", str(dst), str(src)], quiet=True
        )
        if out_path is None or not dst.exists():
            raise RuntimeError(f"pdfCropMargins --gsBbox failed to crop the PDF (exit code {exit_code}).")
        return dst.read_bytes()
