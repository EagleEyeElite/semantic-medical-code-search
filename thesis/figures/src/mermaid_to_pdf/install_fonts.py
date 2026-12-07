"""Copy the thesis font into fonts/, which docker-compose mounts into mermaid.ink.

Chrome in the container reads its font list at start, so run this BEFORE
`docker compose up -d` (or recreate the container afterwards):

    direnv exec <thesis repo> uv run python -m mermaid_to_pdf.install_fonts

The OTF files come from the local TeX Live (kpsewhich) and are not committed.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from thesis_style import pagella_fonts

FONTS_DIR = Path(__file__).parent / "fonts"


def main() -> None:
    FONTS_DIR.mkdir(exist_ok=True)
    for path in pagella_fonts():
        shutil.copy(path, FONTS_DIR / path.name)
        print(f"copied {path.name}")


if __name__ == "__main__":
    main()
