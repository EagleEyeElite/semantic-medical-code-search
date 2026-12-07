"""Attention-heatmap figure: mean multi-head self-attention of one DistilBERT layer.

A single sentence is run through the pretrained DistilBERT SST-2 sentiment model.
For one encoder layer we average the self-attention probabilities over all 12
heads and render the (query token x key token) matrix as a heatmap.

The model weights are pulled from Hugging Face and cached by `transformers` on
first run, so nothing large is committed. The original course notebook instead
downloaded a 267 MB `distilbert.pt`; that file is exactly this model's weights.

Run:
    uv run python attention-heatmap/plot.py
"""

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from thesis_style import BLUE, BLUE_DARK, BLUE_LIGHT, BLUE_PALE, TEXTWIDTH_IN, use_thesis_font

# Sequential ramp from the thesis blues, so the heatmap matches the other figures. It
# starts at a visible pale blue, not at white, and reaches full BLUE early: most weights
# here lie below 0.4, and a ramp that only gets saturated near 1 washes them out.
OVERLAP = 0.04    # how far a cell reaches under its right and lower neighbour (cells)
CBAR_BANDS = 256  # vector bands of the colour bar
BLUES = LinearSegmentedColormap.from_list("thesis_blues", [
    (0.0, BLUE_PALE), (0.12, BLUE_LIGHT), (0.3, BLUE), (0.6, BLUE_DARK), (1.0, "#0a2a55")])

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SENTENCE = "This was one of the best movies I have ever seen."
LAYER = 4  # 0-indexed encoder layer to visualise (matches the original export)
# The thesis includes this figure at width=0.55\textwidth; drawing it at that width
# means it is included 1:1 and its 8 pt text stays 8 pt on the page.
WIDTH_IN = 0.55 * TEXTWIDTH_IN
# Export PDF directly (matplotlib native, vector) — no SVG -> PDF round-trip needed.
OUT = Path(__file__).parent / "attention-heatmap.pdf"

# Use the GPU if one is available (CUDA on the Linux box, MPS on Apple silicon),
# otherwise CPU. The workload is tiny, so this is about portability, not speed.
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def main():
    torch.manual_seed(0)

    # Load the model (downloaded once, then cached).
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, output_attentions=True)
    model = model.to(DEVICE).eval()

    # Run the sentence through the model and pull out the attention for one layer.
    inputs = tokenizer(SENTENCE, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        attentions = model(**inputs).attentions

    labels = tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze())
    # attentions: tuple of (batch, n_heads, seq, seq) per layer; average over heads.
    attn = attentions[LAYER].squeeze(0).mean(dim=0).cpu().numpy()
    n = len(labels)

    use_thesis_font(8)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 3.9 / 4.39))
    # Vector cells without seams. Cells that only touch show thin light lines in PDF
    # viewers, because each shape's edge is anti-aliased on its own; stroking every
    # cell in its own colour (edgecolors="face") hides them but pokes small corner
    # squares into the neighbours. Instead every cell reaches OVERLAP of a cell into
    # its right and lower neighbour, which are drawn after it and cover the sliver, so
    # each edge is anti-aliased over the true neighbour colour. The sliver stays small:
    # a cell that ran on under a whole row (tried) piles several half-covered edges
    # onto one boundary, which shows as lines again. Checked with macOS Quartz (Skim,
    # Preview) and poppler at several zoom levels.
    norm = Normalize(vmin=0, vmax=1)
    for i in range(n):          # rows top -> bottom (y is inverted below)
        for j in range(n):      # columns left -> right
            w = 1 + (OVERLAP if j < n - 1 else 0)
            h = 1 + (OVERLAP if i < n - 1 else 0)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), w, h, linewidth=0,
                                   edgecolor="none", facecolor=BLUES(norm(attn[i, j]))))
    mesh = ScalarMappable(norm=norm, cmap=BLUES)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)  # invert y so row 0 is at the top
    ax.set_aspect("equal")
    ax.set_xticks(range(n))
    # rotation_mode="anchor": the END of each word is pinned under its tick. The
    # default aligns the rotated bounding box instead, which shifts every label by
    # an amount that depends on its length, so the spacing looks uneven.
    ax.set_xticklabels(labels, rotation=45, ha="right", va="center",
                       rotation_mode="anchor")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Key Tokens")
    ax.set_ylabel("Query Tokens")
    # No in-figure title: the descriptive title lives in the LaTeX \caption so it
    # matches the document font and the float/\listoffigures machinery.

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(mesh, cax=cax)
    # The colour bar's own fill is many abutting quads (seams again): draw it as bands
    # bottom -> top instead, each running to the top of the bar, so each band's lower
    # edge is anti-aliased over the band just below. In one dimension this long overlap
    # is safe: every boundary has exactly one edge on it. (A short sliver is not: the
    # bands are thinner than a pixel.)
    cbar.solids.remove()
    for k in range(CBAR_BANDS):
        lo = k / CBAR_BANDS
        h = 1 - lo
        cax.add_patch(Rectangle((0, lo), 1, h, transform=cax.transAxes, linewidth=0,
                                edgecolor="none", facecolor=BLUES((k + 0.5) / CBAR_BANDS)))
    fig.tight_layout()

    # bbox_inches="tight" computes the bounding box of all artists (rotated tick
    # labels, axis labels, colorbar); pad_inches=0 then crops with no extra margin.
    fig.savefig(OUT, format="pdf", bbox_inches="tight", pad_inches=0)
    print(f"wrote {OUT} (device: {DEVICE})")


if __name__ == "__main__":
    main()
