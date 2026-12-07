#!/usr/bin/env python3
"""Render the system-architecture diagrams to vector PDF via self-hosted mermaid.ink.

Start the service first, then run this — it writes both PDFs into this folder:

    cd ../src/mermaid_to_pdf && docker compose up -d     # start mermaid.ink on :3000
    uv run python system-architecture/render.py          # write the PDFs

    system-architecture-wide.pdf       <- arch-lr.mmd   (horizontal; 20px font)
    system-architecture-portrait.pdf   <- arch-tb.mmd   (vertical)
"""
from __future__ import annotations

import sys
import urllib.error
from pathlib import Path

from mermaid_to_pdf import render

HERE = Path(__file__).parent

# (source .mmd, output filename, PDF title) — same filename is used in the thesis
FIGURES = [
    ("arch-lr.mmd", "system-architecture-wide.pdf",
     "System architecture (horizontal layout)"),
    ("arch-tb.mmd", "system-architecture-portrait.pdf",
     "System architecture (vertical layout)"),
]


def main() -> None:
    for src, out_name, title in FIGURES:
        try:
            pdf = render((HERE / src).read_text(), title=title)
        except urllib.error.URLError as exc:
            sys.exit(
                f"Could not reach mermaid.ink ({exc}).\n"
                "Start it first:  cd ../src/mermaid_to_pdf && docker compose up -d"
            )
        (HERE / out_name).write_bytes(pdf)
        print(f"wrote {out_name}  ({len(pdf) / 1000:.1f} KB)")


if __name__ == "__main__":
    main()
