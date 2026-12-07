# Figure: System Architecture

The semantic-search system-architecture diagram (deployment, model-registry,
lucene-index-builder, search-service, gpu-service (embed + rerank), core-lib,
Lucene index).

NOTE: only `arch-tb.mmd` (portrait) matches the system: a `gpu-service` (embed +
rerank), the `deployment` repo, no `model-trainer`. `arch-lr.mmd` (wide) does not
(it shows a separate `embed-service`, `rerank-service` and `model-trainer`); the
thesis includes only the portrait figure.

It is a **Mermaid** `flowchart`. The canonical source lives in the **core-lib** repo
(`core-lib/systemArchitecture.md`); the two sources here are the thesis copies so the
figure is reproducible from this repo alone.

## Sources

| File | Direction | Shape | Used as |
|---|---|---|---|
| `arch-lr.mmd` | `flowchart LR` | wide / horizontal | `system-architecture-wide.pdf` (not included in the thesis) |
| `arch-tb.mmd` | `flowchart TB` | tall / vertical | `system-architecture-portrait.pdf` → thesis `assets/figures/` (Ch. 4) |

Apart from the content difference above, the flowchart direction differs; the inner `subgraph`s keep
`direction TB` in both so each service box stacks its API node above its `core-lib`
node. The wide source carries an `%%{init}%%` directive setting `fontSize: 20px`
(matches the PowerPoint slide) and `edgeLabelBackground: #fff`.

## Render

Start the self-hosted mermaid.ink service, then run the figure script — it writes both
PDFs into this folder; copy the portrait one into `thesis/thesis/assets/figures/` by hand:

```bash
cd ../src/mermaid_to_pdf && docker compose up -d  # mermaid.ink on :3000 (once)
cd ..                                            # thesis/figures
uv run python system-architecture/render.py
```

Outputs: `system-architecture-wide.pdf` and `system-architecture-portrait.pdf`
(vector, via mermaid.ink `/pdf` — no browser). See `../src/mermaid_to_pdf/README.md` for
the service.

## Font

Both diagrams set `fontFamily` to TeX Gyre Pagella, the thesis body font, so the
labels match the text. The font has to be installed in the mermaid.ink container:
run `uv run python -m mermaid_to_pdf.install_fonts` inside the thesis dev shell
before `docker compose up -d` (see `src/mermaid_to_pdf/docker-compose.yml`).
Chrome embeds it as a Type 3 font; the text stays selectable.
