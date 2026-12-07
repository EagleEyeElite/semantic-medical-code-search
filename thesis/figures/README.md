# figures/

Code that **generates** the thesis artifacts: figures, tables and computed values.

## Layout

One flat folder per artifact. Each folder is self-contained: the generating code, a
short `README.md` stating where the artifact comes from, its input data under `data/`
(with sha256 pins in `SOURCE.json`), and the **exported output committed right next to it**.

```
figures/
  pyproject.toml      # one pinned environment for all artifacts (uv.lock is the anchor)
  results/            # the reported benchmark run: results.jsonl + manifest.json
  src/                # shared code: thesis style and palette, retriever look, PDF helpers
  attention-heatmap/
    plot.py                 # the generator
    attention-heatmap.pdf   # the export, committed
    README.md               # source + how to run
  ...
```

`results/` holds the run every number in Chapter 6 comes from
(`idbbaef96-b39b15768-sc23592c6-r6301c102`). `model-comparison` and `presentation-figures`
read it from there; the scripts refuse to plot if a file's sha256 does not match.

## Environment (uv)

A single [uv](https://docs.astral.sh/uv/) project, pinned via `uv.lock`:

```bash
cd thesis/figures
uv sync                                  # build the exact environment
uv run python attention-heatmap/plot.py  # regenerate one artifact
```

The figures use the thesis font (TeX Gyre Pagella), found through `kpsewhich`, so run
them inside the thesis Nix shell (`nix develop ..` or `direnv exec ..`).

## Handoff to the thesis

Each generator writes its export as PDF (or a `.tex` table body), named after the
artifact. Copying it into `../thesis/assets/figures/` (or `assets/tables/`) is done
**by hand**, so nothing in here writes into the LaTeX project.

## Retriever look

Every figure that compares retrievers imports `src/retrievers`: one fixed order
(BM25 words, BM25 3-grams, e5, Arctic, BioLORD), colour, marker and line style each.
