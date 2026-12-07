# benchmark-utilisation

Resource utilisation of the benchmark sweep through the deployed
search-service (CPU, RAM, GPU compute, GPU memory; one band per
terminology). Shown in the thesis at `fig:benchmark-utilisation`
(Ch. 5, `subsec:execution-paths`).

## Where the data comes from

`data/` holds the **raw resmon samples** of the sweep of the reported run
`idbbaef96-b39b15768-sc23592c6-r6301c102` (v0.2.11 pins, index `dbbaef96`), kept by
the retrieval-benchmark CI job `benchmark-slurm` as job artifacts
(`results/resources/` plus `results/manifest.json`):

- project 13207 (`semantic-search/model-quality/retrieval-benchmark`), commit
  `39b15768`, pipeline 642907, CI job 1767494
- SLURM job 14657 on gpu-node-1, 64 cores, 1x GTX 1080 Ti, 113.3 min drawn
- fetched 2026-11-21 from the CI job's artifacts
  (on the dev machine). The artifacts expire 2027-02-16.

`data/SOURCE.json` records the provenance and the sha256 of every file;
`plot.py` refuses to draw when a file does not match.

## Why our own plot, not the published utilisation.svg

The run package also contains a `utilisation.svg`. This figure is drawn here
instead, in the thesis font at the text width, with the CI header (host, SLURM
job, cgroup note) moved into the caption. Deliberate differences:

- drawn by the shared `src/utilisation_plot` module: the same four panels and
  scales as index-utilisation (CPU, RAM, GPU compute, GPU memory). Disk,
  I/O stall and the per-service work are in `data/` but not drawn. Summed over the sweep, 98.2% of the service time is
  search-service retrieval (173,782 s), 1.3% GPU-service embedding batches,
  0.6% query embedding (from series.jsonl, total_ms differenced)

- the 20 dataset-split phases are grouped into one band per terminology
  (ICD-O-3 and ICF are too short to carry their name)
- only this job's CPU

## Regenerate

```bash
cd generate
direnv exec <thesis repo> uv run python benchmark-utilisation/plot.py
```

Then copy `benchmark-utilisation.pdf` into
`thesis/thesis/assets/figures/` by hand.
