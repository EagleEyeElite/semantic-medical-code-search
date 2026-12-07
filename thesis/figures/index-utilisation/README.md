# index-utilisation

Resource utilisation of the production Lucene index build (CPU, memory, GPU
compute and memory per card; one embedding phase per served model).
Shown in the thesis at `fig:index-utilisation` (Ch. 5, `subsec:execution-paths`).

## Where the data comes from

`data/` holds the **raw resmon samples** of the index build of the reported
run's index (lucene-index `dbbaef96`, release v0.2.11), kept by the lucene-index-builder CI job
`build-and-run` as job artifacts:

- project 12618 (`semantic-search/deployment/lucene-index-builder`), commit
  `89f8bd36`, pipeline 632613, CI job 1747715
- SLURM job 14421 on gpu-node-1, 64 cores, 8x GTX 1080 Ti, 1:50 h sampled
- fetched 2026-11-21 from the CI job's artifacts
  (on the dev machine). The artifacts expire 2026-12-10, which is why they are committed here.

`data/SOURCE.json` records the provenance and the sha256 of every file;
`plot.py` refuses to draw when a file does not match.

## Why our own plot, not the published utilisation.svg

The CI job also draws its own `utilisation.svg` (cluster-tools
`monitor/resplot.py`). This figure is drawn here instead, in the thesis
font at the text width, and moves the header the CI printed (host, SLURM job,
"sampled from this job's own cgroup") into the caption. Same data, same
reading of `samples.jsonl` / `events.jsonl`. Deliberate differences:

- drawn by the shared `src/utilisation_plot` module, so this figure and
  benchmark-utilisation show the same four panels on the same scales: CPU,
  RAM, GPU compute, GPU memory. Disk and I/O stall are recorded in `data/`
  but not drawn (the text uses neither)
- only this job's CPU (no "other jobs" / IRQ lines); the cgroup scope is
  stated in the caption
- one colour per GPU (palette slots 1-8); one legend key beside the GPU
  panels: a box of 8 stripes (GPU 1 left) labelled "GPU 1–8"; the cards are
  drawn semi-transparent (alpha 0.5) with their mean in full theme blue on top
- time as h:mm (0:10, 1:30, ...)

## Regenerate

```bash
cd generate
direnv exec <thesis repo> uv run python index-utilisation/plot.py
```

Then copy `index-utilisation.pdf` into
`thesis/thesis/assets/figures/` by hand (repo convention).
For a new release: download the new `build-and-run` job's artifacts
(`lucene-index-output/{samples,events}.jsonl`, `performance.json`,
`summary.txt`) before they expire, replace `data/`, update `SOURCE.json`.
