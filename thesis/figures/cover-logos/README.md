# cover-logos

The three logos on the thesis title page. The two partner logos are recoloured into
the muted variants the cover includes; the TU Berlin logo is used unmodified and only
converted. The originals here are the unmodified brand SVGs; the PDF exports are what
LaTeX shows.

| original (brand)              | export (used on cover)              | treatment |
| ----------------------------- | ----------------------------------- | --------- |
| `fraunhofer-fokus-logo.svg`   | `fraunhofer-fokus-logo-muted.pdf`   | green wave kept but less intense; black wordmark → gray (matches the gray cover text, lifted slightly for its bolder strokes); the white wave stripes become transparent |
| `gematik-logo.svg`            | `gematik-logo-muted.pdf`            | all brand colours kept, every fill mixed toward white to the same muted key |
| `tu-berlin-logo.svg`          | `tu-berlin-logo.pdf`                | none (SVG → PDF only) |

## Source of the originals

The brand SVGs as supplied (TU Berlin, Fraunhofer FOKUS, gematik). They are committed
unchanged for provenance; `recolor.py` only reads them.

## Regenerate

```bash
cd generate
uv run python cover-logos/recolor.py     # writes the three *.pdf logos next to the code
```

The recolouring is plain string substitution on the SVGs, done in memory; the PDF
conversion uses the shared `svg_to_pdf` package (svglib). No intermediate
`*-muted.svg` is written. Tune the look by editing the constants at the top of
`recolor.py`:

- `FRAUNHOFER_GREEN` — intensity of the green wave (lighter hex = more muted).
- `FRAUNHOFER_WORDMARK_GRAY` — wordmark gray (cover text is `#737373` = 0.45).
- `GEMATIK_BLACK_GRAY` — the gray the black flag bar should become; it sets how far
  every gematik fill is lightened (the red/gold/blue lighten by the same amount the
  black did). Lighter gray = more washed out.

## Use in the thesis

Copy the three exports by hand into the thesis repo (kept manual on purpose — nothing
here writes into that repo):

```bash
cp fraunhofer-fokus-logo-muted.pdf gematik-logo-muted.pdf tu-berlin-logo.pdf \
   ../../thesis/assets/figures/
```

The cover (`thesis/thesis/front/cover.tex`) includes them with `\includegraphics` and
**no** `\transparent` — the muting is baked into the PDFs.
