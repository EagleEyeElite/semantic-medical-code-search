"""One resource-utilisation figure from a job's raw resmon samples.

Shared by index-utilisation/plot.py and benchmark-utilisation/plot.py, so both
figures show the SAME metrics, in the same order, on the same scales:

  CPU cores | RAM | GPU compute | GPU memory

All the drawing lives here: loading and checking the data (`load`), the phase
marks (`phases`) and the figure itself (`draw`, same size and style for both).
A plot.py only names its data directory, turns its phases into bands, and gives
its output path and title.

(Disk, I/O stall and the sweep's per-service work were drawn until 2026-11-05 and
dropped by Conrad's decision: the thesis text uses none of them.)

Input is what cluster-tools `resmon` writes (samples.jsonl: one meta row, then one
sample row per ~2 s, all scoped to the job's own cgroup) -- the same files the CI's
monitor/resplot.py draws its utilisation.svg from. Every legend sits to the right
of its panel, so no legend covers data; each GPU has its own colour (categorical
slots 1-8 of the validated default palette), named GPU 1..8 once, beside the GPU
panels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Patch, Rectangle
from thesis_style import (BAND, BLUE, BLUE_LIGHT, BLUE_PALE, CATEGORICAL, GRID, INK, MUTED, RULE,
                          TEXTWIDTH_IN, use_thesis_font)

__all__ = ["load", "phases", "draw"]

GPU_COLORS = CATEGORICAL  # colours from thesis_style

# Shared scales, so the two figures can be read against each other.
MEM_MAX_GIB = 100
# Same size for both figures; only the data and the bands differ.
HEIGHT_IN = 4.6


def _check_source(data: Path) -> dict:
    """SOURCE.json's sha256 against the files in `data`; refuse on any mismatch."""
    src = json.loads((data / "SOURCE.json").read_text())
    for name, digest in src["sha256"].items():
        actual = hashlib.sha256((data / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: sha256 {actual} is not the recorded {digest}"
    return src


def load(data: Path):
    """The checked resmon samples and events of one job: (meta, samples, events)."""
    src = _check_source(data)
    rows = [json.loads(l) for l in open(data / "samples.jsonl")]
    meta = next(r for r in rows if r["type"] == "meta")
    assert meta["slurm_job"] == src["slurm_job"], "samples are from another SLURM job"
    samples = [r for r in rows if r["type"] == "s"]
    events = [json.loads(l) for l in open(data / "events.jsonl")]
    return meta, samples, events


def phases(events):
    """Closed phases in time order: [(label, t_start, t_end)]."""
    open_, out = {}, []
    for e in sorted(events, key=lambda e: e["t"]):
        if e["kind"] == "phase-start":
            open_[e["label"]] = e["t"]
        elif e["kind"] == "phase-end" and e["label"] in open_:
            out.append((e["label"], open_.pop(e["label"]), e["t"]))
    return out


def _style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)  # axes in black, like the text; the grid stays light
        ax.spines[s].set_linewidth(0.5)
    ax.tick_params(colors=INK, length=2, width=0.5)


class _CardStripes:
    """Legend key: one box, one stripe per card, in card order."""
    def __init__(self, colors, alpha=1.0):
        self.colors = colors
        self.alpha = alpha


class _CardStripesHandler(HandlerBase):
    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        # xd, yd are the drawing area's descents: the box starts at (-xd, -yd), like
        # matplotlib's own HandlerPatch (at +yd it sat 2*yd too high next to its label)
        # Each stripe runs to the right end of the box and the next one is drawn over
        # it, so no two stripes merely touch: abutting edges leave a light hairline
        # in anti-aliasing PDF viewers. The stripes are opaque, the lines' alpha
        # pre-mixed onto white, so that the overlaps do not blend.
        w = width / len(orig.colors)
        mix = [tuple(orig.alpha * v + (1 - orig.alpha) for v in to_rgb(c)) for c in orig.colors]
        return [Rectangle((-xd + i * w, -yd), width - i * w, height, facecolor=c,
                          edgecolor="none", transform=trans) for i, c in enumerate(mix)]


def _side_legend(ax, handles, y=0.5):
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, y),
              frameon=False, fontsize=7, labelcolor=INK, handlelength=1.4,
              handletextpad=0.5, labelspacing=0.3, borderaxespad=0)


def _note(ax, text, y, va):
    ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"),
                ha="right", va=va, fontsize=7, color=INK)


def draw(meta, ss, bands, out: Path, *, title: str):
    """bands: [(name, t_start, t_end)] in unix seconds, shaded across every panel and
    named above the first one when wide enough."""
    t0 = min([r["t"] for r in ss] + [s for _, s, _ in bands])
    x = [(r["t"] - t0) / 60 for r in ss]
    # The bands tile the run: a short unnamed step between two bands (e.g. "write
    # embedded CSVs" before the Lucene build) joins the band after it, so every band
    # runs right up to the divider of the next one.
    bands = sorted(bands, key=lambda b: b[1])
    bands = [(n, bands[i - 1][2] if i else s, e) for i, (n, s, e) in enumerate(bands)]
    # The axis ends with the last band: what follows (the job idling after its last
    # phase) carries no work.
    span = min(x[-1], (bands[-1][2] - t0) / 60)

    use_thesis_font(8)
    ratios = [1.2, 1.0, 1.2, 1.0]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(TEXTWIDTH_IN, HEIGHT_IN), sharex=True,
                             gridspec_kw={"height_ratios": ratios, "hspace": 0.2})
    fig.subplots_adjust(right=0.85)
    cpu, mem, gpu, gmem = axes

    for i, (name, s, e) in enumerate(bands):
        s, e = (s - t0) / 60, (e - t0) / 60
        for ax in axes:
            ax.axvspan(s, e, color=BAND[i % 2], lw=0, zorder=0)
            ax.axvline(s, color=RULE, lw=0.5, zorder=0)
            if i == len(bands) - 1 and e < span:
                ax.axvline(e, color=RULE, lw=0.5, zorder=0)
        if e - s >= 0.03 * span:  # a narrower band cannot hold its name
            cpu.annotate(name, xy=((s + e) / 2, 1.03), xycoords=("data", "axes fraction"),
                         ha="center", va="bottom", fontsize=7, color=INK)

    # 1. CPU of this job's cgroup, against the allocation.
    ncpu = meta["ncpu_alloc"]
    cores = [r["cpu_cores"] for r in ss]
    cpu.fill_between(x, cores, color=BLUE, alpha=0.15, lw=0)
    cpu.plot(x, cores, color=BLUE, lw=0.7)
    cpu.axhline(ncpu, color=MUTED, lw=0.6, ls=(0, (4, 3)))
    _note(cpu, f"{ncpu} cores allocated", ncpu, "bottom")
    cpu.set_ylim(0, ncpu * 1.2)
    _style(cpu, "CPU cores")

    # 2. Host memory: allocated (anonymous) and the page cache the job caused.
    anon = [(r.get("mem_anon") or 0) / 2**30 for r in ss]
    total = [(r.get("mem_bytes") or 0) / 2**30 for r in ss]
    mem.fill_between(x, anon, color=BLUE_LIGHT, lw=0)
    mem.fill_between(x, anon, total, color=BLUE_PALE, lw=0)
    mem.plot(x, total, color=BLUE, lw=0.6)
    assert max(total) < MEM_MAX_GIB
    mem.set_ylim(0, MEM_MAX_GIB)
    _style(mem, "RAM (GiB)")
    _side_legend(mem, [Patch(color=BLUE_LIGHT, label="allocated"),
                       Patch(color=BLUE_PALE, label="page cache")])

    # 3./4. Per card: compute and memory, one colour per GPU.
    cards = sorted({k for r in ss for k in (r.get("gpu") or {})}, key=int)
    def card(r, k, field):
        return ((r.get("gpu") or {}).get(k) or {}).get(field) or 0
    # Several cards: each semi-transparent, their mean in full theme blue on top.
    # A single card is drawn in full colour, with no mean (the mean of one card is
    # that card).
    alpha = 0.5 if len(cards) > 1 else 1.0
    util = {k: [card(r, k, "util") for r in ss] for k in cards}
    vram = {k: [card(r, k, "mem_mb") / 1024 for r in ss] for k in cards}
    for i, k in enumerate(cards):
        gpu.plot(x, util[k], color=GPU_COLORS[i], lw=0.5, alpha=alpha)
        gmem.plot(x, vram[k], color=GPU_COLORS[i], lw=0.6, alpha=alpha)
    if len(cards) > 1:
        for ax, per_card in ((gpu, util), (gmem, vram)):
            ax.plot(x, [sum(v) / len(v) for v in zip(*per_card.values())],
                    color=BLUE, lw=0.9)
    gpu.set_ylim(0, 105)
    _style(gpu, "GPU compute (%)")
    cap = next(v["mem_total_mb"] for r in ss for v in (r.get("gpu") or {}).values()
               if v.get("mem_total_mb")) / 1024
    gmem.axhline(cap, color=MUTED, lw=0.6, ls=(0, (4, 3)))
    _note(gmem, f"{cap:.0f} GiB per card", cap, "top")
    gmem.set_ylim(0, cap * 1.1)
    _style(gmem, "GPU memory\n(GiB)")
    # One legend entry for both GPU panels: a box split into the cards' colours,
    # GPU 1 on the left, labelled "GPU 1-n".
    n = len(cards)
    handles = [_CardStripes(GPU_COLORS[:n], 0.7 if n > 1 else 1.0)]  # paler stripes, a full single card
    labels = ["GPU 1" if n == 1 else f"GPU 1\u2013{n}"]
    if n > 1:
        handles.append(Line2D([], [], color=BLUE, lw=1.2))
        labels.append("mean")
    gpu.legend(handles=handles, labels=labels, labelspacing=0.5,
               handler_map={_CardStripes: _CardStripesHandler()},
               loc="center left", bbox_to_anchor=(1.01, -0.1), frameon=False,
               fontsize=7, labelcolor=INK, handlelength=3.2, handleheight=1.1, handletextpad=0.5,
               borderaxespad=0)

    last = axes[-1]
    last.set_xlim(0, span)
    step = 5 if span <= 60 else 10  # minutes; about ten ticks either way
    ticks = list(range(0, int(span) + 1, step))
    last.set_xticks(ticks)
    last.set_xticklabels([f"{t // 60}:{t % 60:02d}" for t in ticks])  # h:mm
    last.set_xlabel("elapsed time (h:mm)", color=INK)
    fig.align_ylabels(axes)

    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.01,
                metadata={"Title": title, "CreationDate": None})
    print("wrote", out, f"({span:.1f} min, {len(ss)} samples, {len(cards)} GPU)")
