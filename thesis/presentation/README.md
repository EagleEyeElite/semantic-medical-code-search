# Slides: final presentation (ODS Research Seminar, 2026-12-01)

`presentation.tex` is the talk. `tubslides.cls` rebuilds the official TU Berlin
PowerPoint master *Verlauf Orange_Rot* (corporate design 2021) as a Beamer class: same
page size, positions, fonts (Arial, must be installed), colours and gradient.

## Assets

- `assets/tu/`: TU Berlin logos (vector) and the title photo from the master.
- `assets/partners/`: the Fraunhofer FOKUS and gematik logos on the title slide
  (`\tubpartners`), converted from the brand SVGs in `../figures/cover-logos/`.
- `assets/photos/`: CC0 photos: the title photo (StockSnap, "Stethoscope Medical" by
  Negative Space) and one slide photo (rawpixel); both credited on the last slide.
- `assets/figures/`: figures drawn at slide size by `../figures/presentation-figures/`,
  plus `vector-space.tex`, a TikZ picture that slide 2 inputs.

The logos are trademarks of their owners and are not covered by the repository licence.

## Build

```sh
../bin/latexmk-nix presentation.tex    # → out/presentation.pdf
```

Every build also writes `Abschlusspraesentation.pdf` (committed). The PDF dates are
pinned to the day of the talk (`SOURCE_DATE_EPOCH` in `.latexmkrc`), so the same source
always gives the same bytes.
