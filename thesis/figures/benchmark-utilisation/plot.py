"""Resource utilisation of the benchmark sweep, drawn from its raw samples (fig:benchmark-utilisation).

Reads the resmon samples and the sweep's phase marks,
which the retrieval-benchmark CI job `benchmark-slurm` kept as job artifacts
(data/SOURCE.json, README.md), and writes benchmark-utilisation.pdf through the
shared `utilisation_plot` module -- the same four panels and scales as
index-utilisation. The 20 dataset
splits are grouped into one band per terminology.

Run (inside the thesis dev shell, for the font):
    direnv exec <thesis repo> uv run python benchmark-utilisation/plot.py
"""

from pathlib import Path

from utilisation_plot import draw, load, phases

HERE = Path(__file__).parent
DATA = HERE / "data"

TERMINOLOGY = {
    "icd10gm": "ICD-10-GM", "icdo3": "ICD-O-3", "icf": "ICF", "loinc": "LOINC",
    "ops": "OPS", "orpha": "Orphanet", "snomed": "SNOMED CT",
}


def terminology_bands(events):
    """Consecutive dataset phases of one terminology -> one [name, start, end] band."""
    bands = []
    for label, s, e in phases(events):
        name = TERMINOLOGY[label.split("-", 1)[0]]
        if bands and bands[-1][0] == name:
            bands[-1][2] = e
        else:
            bands.append([name, s, e])
    return bands


def main():
    meta, samples, events = load(DATA)
    draw(meta, samples, terminology_bands(events), HERE / "benchmark-utilisation.pdf",
         title="Resource utilisation of the benchmark sweep")


if __name__ == "__main__":
    main()
