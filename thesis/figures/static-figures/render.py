#!/usr/bin/env python3
"""Crop the raw SBERT figure to the final tight figure (written into this folder).

    sbert-architecture-raw.pdf  (start)  ->  sbert-architecture.pdf  (end)

The raw was extracted by hand from the Sentence-BERT paper (Reimers & Gurevych, EMNLP
2019, Fig. 2 — the inference figure) so its TEXT stays selectable. Provenance, page 2:

    pdftocairo -pdf -f 3 -l 3 -x 342 -y 73 -W 156 -H 168 <paper.pdf> sbert-architecture-raw.pdf

This script only does the touch-up — the crop. The 2 bp margin keeps the bottom labels
("Sentence A/B"), whose round letters overshoot the baseline, from being shaved by a
flush crop. Cite the paper wherever the figure is used.

Run:  uv run python static-figures/render.py
"""
from __future__ import annotations

from pathlib import Path

from pdf_crop import crop_to_content

HERE = Path(__file__).parent


def main() -> None:
    raw = (HERE / "sbert-architecture-raw.pdf").read_bytes()
    out = HERE / "sbert-architecture.pdf"
    out.write_bytes(crop_to_content(raw, margin=2))
    print(f"cropped sbert-architecture-raw.pdf -> {out.name}")


if __name__ == "__main__":
    main()
