# mermaid_to_pdf

Renders Mermaid `.mmd` sources to **vector** PDF via **self-hosted mermaid.ink
(v15.0.0) + the `/pdf` endpoint** (no browser): `Skia/PDF`, embedded fonts, labels
uncut, reproducible (pinned image tag), independent of any public website.

This package is both the **renderer** (`__init__.py`, the `render()` function) and the
**service** it talks to (`docker-compose.yml`). Installed editable via `uv sync`, so
the import name is `mermaid_to_pdf` (the dist name is `mermaid-to-pdf`).

## Start the service

```bash
cd thesis/figures/src/mermaid_to_pdf
docker compose up -d            # ghcr.io/jihchi/mermaid.ink:v15.0.0 on :3000
```

Notes:
- The image is amd64-only; on Apple Silicon it runs under emulation (fine for
  occasional figure builds, a bit slow).
- `cap_add: SYS_ADMIN` lets the bundled Chromium start its sandbox in the
  container (otherwise it crashes with "No usable sandbox!").

## Render figures

The renderer is one importable function:

```python
from mermaid_to_pdf import render   # render(mermaid_source, *, server=..., background=...) -> PDF bytes
```

Each figure folder's `render.py` imports it, reads its `.mmd` source(s), and writes
the PDF(s). For the system-architecture diagrams:

```bash
cd thesis/figures
uv run python system-architecture/render.py
```

It posts the deflate/pako-encoded source to
`http://localhost:3000/pdf/pako:<code>?fit&bgColor=white` and writes the vector PDFs
into the figure folder (copy them into `thesis/thesis/assets/figures/` by hand). The encoding is done locally in
Python — the mermaid.live website is never involved.
