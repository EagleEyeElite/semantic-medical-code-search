"""Resource utilisation of the index build, drawn from its raw samples (fig:index-utilisation).

Reads the resmon samples that the lucene-index-builder CI job `build-and-run` kept as
job artifacts (data/SOURCE.json, README.md) and writes index-utilisation.pdf through
the shared `utilisation_plot` module -- the same panels and scales as
benchmark-utilisation. One band per embedded model, then the Lucene build.

Run (inside the thesis dev shell, for the font):
    direnv exec <thesis repo> uv run python index-utilisation/plot.py
"""

from pathlib import Path

from utilisation_plot import draw, load, phases

HERE = Path(__file__).parent
DATA = HERE / "data"

# Outer phases worth a band, by their label in events.jsonl -> the name printed above it.
BANDS = {
    "embed: FremyCompany-BioLORD-2023-M": "BioLORD",
    "embed: intfloat-multilingual-e5-large-instruct": "e5-instruct",
    "embed: Snowflake-snowflake-arctic-embed-l-v2.0": "Arctic",
    "lucene: build index": "Lucene index",
    "tar + gzip the index": "archive",
}


def main():
    meta, samples, events = load(DATA)
    ph = {label: (s, e) for label, s, e in phases(events)}
    bands = [(name, *ph[label]) for label, name in BANDS.items()]
    draw(meta, samples, bands, HERE / "index-utilisation.pdf",
         title="Resource utilisation of the index build")


if __name__ == "__main__":
    main()
