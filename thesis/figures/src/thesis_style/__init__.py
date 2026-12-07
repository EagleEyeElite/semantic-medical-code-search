"""The thesis typography, for every generated figure.

Figures carry the thesis font baked into the exported PDF (TeX Gyre Pagella, the
body font of cklthesis.cls), and are drawn at the width they are included at, so
LaTeX includes them 1:1 and a figure's 8-9 pt text stays 8-9 pt on the page.

The font is taken from TeX Live via `kpsewhich`, so run generators inside the
thesis dev shell (direnv). Outside it, `pagella_fonts()` raises instead of letting
matplotlib or Chrome fall back to another font silently.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

__all__ = ["FONT_FAMILY", "TEXTWIDTH_IN", "pagella_fonts", "use_thesis_font",
           "INK", "MUTED", "GRID", "RULE", "BAND",
           "BLUE", "BLUE_DARK", "BLUE_LIGHT", "BLUE_PALE", "CATEGORICAL"]

FONT_FAMILY = "TeX Gyre Pagella"
TEXTWIDTH_IN = 140 / 25.4  # the text measure of cklthesis.cls

# The shared palette: every generated figure takes its neutrals and blues from here.
# Colours that identify a retriever live in src/retrievers. Mermaid can't import this, so
# system-architecture/*.mmd repeats INK by hand.
# The LaTeX side mirrors MUTED (thesisgray, beirgray), RULE (thesisrule), BAND[0] (thesisband)
# and BLUE_DARK (beirquery) for the data listings: change both sides together.
INK = "#000000"     # all text, pure black like the body text
MUTED = "#737373"   # secondary text and reference lines; = thesisgray (gray 0.45, thesis.tex) and beirgray (cklthesis.cls)
GRID = "#e0e0e0"    # grid lines
RULE = "#bdbdbd"    # dividers (phase lines) and listing frames; axis lines are INK
BAND = ("#f5f5f5", "#ffffff")  # background bands, alternating with white (phases, row groups); = thesisband
# One blue hue, light -> dark (validated ordinal ramp, dataviz validate_palette.js).
BLUE = "#2a78d6"        # primary: lines, the main series
BLUE_DARK = "#1c5cab"   # filled bars
BLUE_LIGHT = "#86b6ef"  # secondary: highlighted bars, second fill
BLUE_PALE = "#cde2fb"   # area fills
# Categorical slots 1-8, fixed order (validated: dataviz validate_palette.js, light).
# Slot 1 is BLUE, which stays the colour of general (non-retriever) data; src/retrievers
# takes slots 2, 3 and 7 for the dense models, so no retriever is blue.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#6250d6", "#e34948"]

_STYLES = ("regular", "bold", "italic", "bolditalic")


def pagella_fonts() -> list[Path]:
    """Paths of the TeX Gyre Pagella OTF files in the local TeX Live."""
    if not shutil.which("kpsewhich"):
        raise RuntimeError(
            "kpsewhich not found: run inside the thesis dev shell "
            "(direnv exec <thesis repo> uv run python ...)"
        )
    paths = []
    for style in _STYLES:
        found = subprocess.run(
            ["kpsewhich", f"texgyrepagella-{style}.otf"], capture_output=True, text=True
        ).stdout.strip()
        if not found:
            raise RuntimeError(f"texgyrepagella-{style}.otf not found by kpsewhich")
        paths.append(Path(found))
    return paths


def use_thesis_font(size: float = 9) -> None:
    """Make matplotlib typeset with the thesis font at `size` pt."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for path in pagella_fonts():
        font_manager.fontManager.addfont(str(path))
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["font.size"] = size
    plt.rcParams["pdf.fonttype"] = 42  # embed as TrueType/OpenType, not Type 3 outlines

