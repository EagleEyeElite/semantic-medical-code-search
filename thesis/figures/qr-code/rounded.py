#!/usr/bin/env python3
"""Second QR code for the demonstrator link: square modules with rounded corners.

    qr-code.pdf (module grid)  ->  qr-code-rounded.svg  ->  qr-code-rounded.pdf

Same QR as qr-code.pdf, module for module: the grid is read back from that PDF instead of
being encoded anew. A fresh encode (segno) gives an equally valid but DIFFERENT symbol:
QRCode Monkey picked mask 3, segno mask 6, and even with mask 3 forced 166 data modules
differ (the two encoders lay out the data differently). Reading the grid keeps the two
figures interchangeable. The three finder patterns are fixed by the standard and are set
directly (QRCode Monkey's frame13 rounds their corner modules away from the sample point).

Style (modelled on a printed poster code, photos of 2026-11-07): modules are squares,
outer (convex) corners get radius RV, inner (concave) corners a fillet of radius RC, and
modules that touch only diagonally stay apart (both corners round off, leaving a gap).

Unlike qr-code.svg (QRCode Monkey sprites, merged afterwards in the business-card
notebook), nothing is merged here: the outline of every 4-connected group of modules is
traced once on the module grid, so each group IS one closed path from the start (plus
its holes, one <path> per group). Corners are exact quarter circles (one cubic each,
kappa = 0.5523). Because every grid edge between ink and white belongs to exactly one
traced loop, two shapes can never abut along an edge (no seams).

Checks: groups == 4-connected components of the module matrix, and the PDF (rendered
with a quiet zone) decodes back to URL with OpenCV.

Run:  uv run python qr-code/rounded.py
The PDF is copied by hand into thesis/thesis/assets/figures/.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import fitz  # pymupdf
import numpy as np

from svg_to_pdf import to_pdf

HERE = Path(__file__).parent
URL = "https://qr.conrad-klaus.de/xxxxxxxxxxxxxxxxxxxxxx"
RV = 0.20     # convex corner radius, in modules
RC = 0.20     # concave fillet radius, in modules (measured on the poster: equal to RV, ~0.22 after correcting for its 1.4 % thinner print)
UNIT = 31     # SVG units per module: 33 modules -> 1023, the same page size as qr-code.pdf
FILL = "#000000"
KAPPA = 0.5522847498

Vec = tuple[int, int]


MODULES = 33  # version 4


def matrix(pdf: Path) -> list[list[bool]]:
    """Module grid of the existing QR: sample each module centre (the PDF page is exactly the
    33-module grid, see render.py), then set the three finder patterns + separators."""
    pix = fitz.open(pdf)[0].get_pixmap(dpi=288, colorspace=fitz.csGRAY)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    s = pix.width / MODULES
    m = [[bool(a[int((y + .5) * s), int((x + .5) * s)] < 128) for x in range(MODULES)]
         for y in range(MODULES)]
    finder = lambda i, j: max(abs(i - 3), abs(j - 3)) in (0, 1, 3)   # 7x7: ring, gap, 3x3 core
    for oy, ox in ((0, 0), (0, MODULES - 7), (MODULES - 7, 0)):
        for i in range(-1, 8):
            for j in range(-1, 8):
                y, x = oy + i, ox + j
                if 0 <= y < MODULES and 0 <= x < MODULES:
                    m[y][x] = 0 <= i < 7 and 0 <= j < 7 and finder(i, j)
    return m


def trace(m: list[list[bool]]) -> list[list[tuple[Vec, Vec]]]:
    """All boundary loops, walked with the ink on the right (y down), as (vertex, dir) lists.
    At a diagonal contact two loops leave the vertex; turning right keeps them apart."""
    n = len(m)
    ink = lambda x, y: 0 <= x < n and 0 <= y < n and m[y][x]
    out: dict[Vec, list[Vec]] = {}
    for y in range(n):
        for x in range(n):
            if not ink(x, y):
                continue
            if not ink(x, y - 1): out.setdefault((x, y), []).append((1, 0))
            if not ink(x + 1, y): out.setdefault((x + 1, y), []).append((0, 1))
            if not ink(x, y + 1): out.setdefault((x + 1, y + 1), []).append((-1, 0))
            if not ink(x - 1, y): out.setdefault((x, y + 1), []).append((0, -1))
    loops = []
    while out:
        v0 = next(iter(out))
        d0 = d = out[v0][0]
        loop, v = [], v0
        while True:
            out[v].remove(d)
            if not out[v]:
                del out[v]
            loop.append((v, d))
            v = (v[0] + d[0], v[1] + d[1])
            # the first edge counts as still open, so the loop closes exactly where the
            # right-first rule would take it again (matters when v0 is a diagonal contact)
            free = out.get(v, []) + ([d0] if v == v0 else [])
            right, left = (-d[1], d[0]), (d[1], -d[0])
            d = next(c for c in (right, d, left) if c in free)
            if v == v0 and d == d0:
                break
        loops.append(loop)
    return loops


def corners(loop):
    """(vertex, in-dir, out-dir) at every turn; straight vertices dropped."""
    k = len(loop)
    res = []
    for i in range(k):
        v, d_out = loop[i]
        d_in = loop[i - 1][1]
        if d_in != d_out:
            res.append((v, d_in, d_out))
    return res


def path_d(loop) -> str:
    cs = corners(loop)
    f = lambda p: f"{p[0] * UNIT:.3f},{p[1] * UNIT:.3f}"
    seg = []
    for i, (v, a, b) in enumerate(cs + cs[:1]):
        convex = (-a[1], a[0]) == b             # turned right, towards the ink
        r = RV if convex else RC
        p1 = (v[0] - a[0] * r, v[1] - a[1] * r)
        p2 = (v[0] + b[0] * r, v[1] + b[1] * r)
        c1 = (p1[0] + a[0] * r * KAPPA, p1[1] + a[1] * r * KAPPA)
        c2 = (p2[0] - b[0] * r * KAPPA, p2[1] - b[1] * r * KAPPA)
        if i == 0:
            seg.append(f"M{f(p2)}")
        else:
            seg.append(f"L{f(p1)}C{f(c1)} {f(c2)} {f(p2)}")
    return "".join(seg) + "Z"


def area(loop) -> float:
    pts = [v for v, _ in loop]
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1])) / 2


def inside(pt, loop) -> bool:
    pts = [v for v, _ in loop]
    x, y = pt
    hit = False
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def groups(loops):
    """Outer loops (clockwise on screen, area > 0) with the holes they directly enclose."""
    outers = [l for l in loops if area(l) > 0]
    holes = [l for l in loops if area(l) < 0]
    res = {id(o): [o] for o in outers}
    for h in holes:
        (v, d) = h[0]
        probe = (v[0] + d[0] / 2 + (-d[1]) / 2, v[1] + d[1] / 2 + d[0] / 2)  # centre of the ink cell beside the hole
        owner = min((o for o in outers if inside(probe, o)), key=area)
        res[id(owner)].append(h)
    return list(res.values())


def components(m) -> int:
    n, seen, count = len(m), set(), 0
    for y in range(n):
        for x in range(n):
            if m[y][x] and (x, y) not in seen:
                count += 1
                stack = [(x, y)]
                seen.add((x, y))
                while stack:
                    cx, cy = stack.pop()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < n and 0 <= ny < n and m[ny][nx] and (nx, ny) not in seen:
                            seen.add((nx, ny))
                            stack.append((nx, ny))
    return count


def scan(pdf: Path) -> str:
    pix = fitz.open(pdf)[0].get_pixmap(dpi=144, colorspace=fitz.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    q = pix.width // 8                                     # quiet zone (4 modules ~ 1/8)
    img = cv2.copyMakeBorder(img, q, q, q, q, cv2.BORDER_CONSTANT, value=255)
    return cv2.QRCodeDetector().detectAndDecode(img)[0]


def main() -> None:
    m = matrix(HERE / "qr-code.pdf")
    n = len(m)
    gs = groups(trace(m))
    assert len(gs) == components(m), f"{len(gs)} paths != {components(m)} connected groups"
    side = n * UNIT
    paths = "\n".join(f'<path fill="{FILL}" fill-rule="nonzero" d="{"".join(path_d(l) for l in g)}"/>'
                      for g in gs)
    svg = HERE / "qr-code-rounded.svg"
    svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}">\n'
                   f"{paths}\n</svg>\n")
    pdf = to_pdf(svg, HERE / "qr-code-rounded.pdf", crop=False)
    decoded = scan(pdf)
    assert decoded == URL, f"scan: {decoded!r}"
    print(f"{n} modules, {len(gs)} paths (= connected groups), RV={RV} RC={RC}; scans -> {decoded}")


if __name__ == "__main__":
    main()
