"""A small SVG renderer for thesis figures, with the thesis font as real, selectable text.

Figures are written as plain SVG (so the same file can be opened in a browser or
diffed), then turned into a vector PDF by `svg_to_pdf` (svglib / reportlab) for
\\includegraphics. reportlab can only embed TrueType outlines, and TeX Gyre Pagella
ships as OpenType with CFF outlines; so the OTF files of the local TeX Live
(`thesis_style.pagella_fonts`) are converted once to TrueType (fontTools cu2qu, cached
by the source file's sha256) and registered with svglib under the family name the SVG
uses. The text stays text in the PDF: selectable, searchable, copyable. Text widths for
the layout come from the same font's advance widths (no kerning, like reportlab).

Units are PostScript points: an Svg of width TEXTWIDTH_PT is included 1:1 at
\\textwidth, so a 7.5 pt label stays 7.5 pt on the page.

    s = Svg(TEXTWIDTH_PT, 200)
    s.line(0, 10, 100, 10, stroke="#e6e6e6")
    s.text("ICD-10-GM", 0, 20, size=8, weight="bold")
    s.save("figure.svg"); s.save_pdf("figure.pdf")
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

import hashlib
import tempfile

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

from thesis_style import INK, TEXTWIDTH_IN, pagella_fonts

__all__ = ["Svg", "TEXTWIDTH_PT", "text_width"]

TEXTWIDTH_PT = TEXTWIDTH_IN * 72
_STYLES = ("regular", "bold", "italic", "bolditalic")
FAMILY = "TeX Gyre Pagella"
_SVG_WEIGHT = {"regular": ("normal", "normal"), "bold": ("bold", "normal"),
               "italic": ("normal", "italic"), "bolditalic": ("bold", "italic")}
_CACHE = Path(tempfile.gettempdir()) / "thesis-svg-figure-fonts"


def _otf_to_ttf(src: Path, dst: Path) -> None:
    """CFF -> TrueType outlines (the fontTools otf2ttf recipe); metrics and cmap kept."""
    font = TTFont(str(src))
    assert font.sfntVersion == "OTTO" and "CFF " in font
    order = font.getGlyphOrder()
    glyphs = font.getGlyphSet()
    quad = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        quad[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = quad
    del font["CFF "]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs",
              "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions",
              "maxComponentElements"):
        setattr(maxp, k, 1 if k == "maxZones" else 0)
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\000\001\000\000"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    font.save(str(tmp))
    tmp.replace(dst)


@lru_cache(maxsize=None)
def _register_fonts() -> None:
    """Make FAMILY (all four styles) available to svglib as embeddable TrueType."""
    from svglib.fonts import register_font
    for style, src in zip(_STYLES, pagella_fonts()):
        sha = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        ttf = _CACHE / f"texgyrepagella-{style}-{sha}.ttf"
        if not ttf.exists():
            _otf_to_ttf(src, ttf)
        weight, fstyle = _SVG_WEIGHT[style]
        name, ok = register_font(FAMILY, str(ttf), weight=weight, style=fstyle,
                                 rlgFontName=f"TeXGyrePagella-{style}")
        assert ok, f"svglib could not register {ttf}"


@lru_cache(maxsize=None)
def _font(weight: str = "regular"):
    font = TTFont(str(pagella_fonts()[_STYLES.index(weight)]))
    return font, font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm


def text_width(s: str, size: float, weight: str = "regular") -> float:
    font, _, cmap, upem = _font(weight)
    hmtx = font["hmtx"]
    return sum(hmtx[cmap.get(ord(ch), ".notdef")][0] for ch in s) * size / upem


def _num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _attrs(**kw) -> str:
    return "".join(f' {k.rstrip("_").replace("_", "-")}="{escape(str(v))}"'
                   for k, v in kw.items() if v is not None)


def _opacity(o):
    return None if o is None else _num(o)


class Svg:
    def __init__(self, width: float, height: float):
        self.width, self.height = width, height
        self.parts: list[str] = []

    # --- primitives (all coordinates in pt, y downwards) ---
    def line(self, x1, y1, x2, y2, stroke="#000", width=0.5, dash=None, cap="butt"):
        self.parts.append(f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}"'
                          + _attrs(stroke=stroke, stroke_width=_num(width), stroke_dasharray=dash,
                                   stroke_linecap=cap) + "/>")

    def rect(self, x, y, w, h, fill="#000", rx=None):
        self.parts.append(f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}"'
                          + _attrs(fill=fill, rx=None if rx is None else _num(rx)) + "/>")

    def circle(self, cx, cy, r, fill="#000", stroke=None, width=None, opacity=None):
        self.parts.append(f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(r)}"'
                          + _attrs(fill=fill, stroke=stroke,
                                   stroke_width=None if width is None else _num(width),
                                   fill_opacity=_opacity(opacity),
                                   stroke_opacity=_opacity(opacity)) + "/>")

    def polygon(self, points, fill="#000", stroke=None, width=None, opacity=None):
        pts = " ".join(f"{_num(x)},{_num(y)}" for x, y in points)
        self.parts.append(f'<polygon points="{pts}"'
                          + _attrs(fill=fill, stroke=stroke,
                                   stroke_width=None if width is None else _num(width),
                                   fill_opacity=_opacity(opacity),
                                   stroke_opacity=_opacity(opacity)) + "/>")

    def marker(self, kind, x, y, size, fill, ring="#fff", ring_width=0.6, opacity=None):
        """A data marker of about the same visual area for every kind, with a surface ring.

        opacity < 1 lets a marker that is drawn on top of another one show the one below."""
        r = size / 2
        if kind == "o":
            self.circle(x, y, r, fill=fill, stroke=ring, width=ring_width, opacity=opacity)
        elif kind == "s":
            a = r * 0.89
            self.polygon([(x - a, y - a), (x + a, y - a), (x + a, y + a), (x - a, y + a)],
                         fill=fill, stroke=ring, width=ring_width, opacity=opacity)
        elif kind == "^":
            a = r * 1.25
            self.polygon([(x, y - a), (x + a * 0.95, y + a * 0.62), (x - a * 0.95, y + a * 0.62)],
                         fill=fill, stroke=ring, width=ring_width, opacity=opacity)
        elif kind == "D":
            a = r * 1.2
            self.polygon([(x, y - a), (x + a, y), (x, y + a), (x - a, y)],
                         fill=fill, stroke=ring, width=ring_width, opacity=opacity)
        else:
            raise ValueError(kind)

    def text(self, s, x, y, size=8, fill=INK, anchor="start", weight="regular"):
        """`s` with its baseline at y; anchor start | middle | end. Returns its width."""
        # the family is quoted: svglib splits an unquoted font-family at spaces (shlex)
        fw, fs = _SVG_WEIGHT[weight]
        self.parts.append(f'<text x="{_num(x)}" y="{_num(y)}"'
                          + _attrs(font_family=f"'{FAMILY}'", font_size=_num(size), font_weight=fw,
                                   font_style=fs, text_anchor=anchor, fill=fill)
                          + f">{escape(s)}</text>")
        return text_width(s, size, weight)

    # --- output ---
    def to_string(self) -> str:
        w, h = _num(self.width), _num(self.height)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" '
                f'viewBox="0 0 {w} {h}">\n' + "\n".join(self.parts) + "\n</svg>\n")

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.to_string())
        return path

    def save_pdf(self, path) -> Path:
        from svg_to_pdf import to_pdf
        _register_fonts()
        return to_pdf(self.to_string(), path)
