# thesis/

Sources of the master's thesis *Semantic Search for German Medical Terminology: A
Zero-Shot Benchmark* (TU Berlin, MSc Computer Engineering, 2026), its exposé, the final
presentation, and the code that draws every figure and table.

| Path | Contents |
|------|----------|
| `thesis/` | LaTeX source of the thesis (LuaLaTeX, biber, bib2gls) |
| `expose/` | LaTeX source of the accepted exposé and its `expose.pdf` (frozen; builds with pdfLaTeX) |
| `presentation/` | Beamer slides of the final talk and `Abschlusspraesentation.pdf` |
| `figures/` | Python code that generates the figures and tables, with its input data and the reported benchmark run (`figures/results/`) |
| `reading-list.md` | The papers the thesis draws on, by topic (no PDFs) |
| `flake.nix`, `bin/` | Pinned Nix toolchain and build wrappers |

## Building

The toolchain is pinned with Nix (TeX Live, latexmk, biber, bib2gls and a Java runtime
for bib2gls):

```sh
nix build                          # → result/ with the thesis PDF
nix develop                        # or: a shell with the toolchain on PATH
cd thesis && latexmk thesis.tex    # → draft_Abschlussarbeit.pdf
```

`bin/latexmk-nix thesis/thesis.tex` runs latexmk inside the flake from any shell (it
`cd`s into the document's folder, because latexmk reads only the current folder's
`.latexmkrc`). Build output goes to `out/`. With `THESIS_FINAL=1` the build writes
`Abschlussarbeit.pdf` without the draft watermark. PDF dates are fixed by
`SOURCE_DATE_EPOCH`, so the same source gives the same bytes.

No Inkscape and no shell escape are needed: every figure is committed as a PDF. To
regenerate one, see [`figures/README.md`](figures/README.md).

<sub>Nix flake adapted from [Leixb/latex-template](https://github.com/Leixb/latex-template).</sub>
