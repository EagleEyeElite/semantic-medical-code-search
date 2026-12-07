# Why torch is pinned to a CUDA 12.6 build

The benchmark has to run in two places: the SLURM cluster (where a full sweep
gets a GPU for an hour) and a dev compute node (where it gets iterated
on). For a while it could only run in one, and the way it failed is the
interesting part.

## The failure

Every dense row on the cluster died with:

```
RuntimeError: The NVIDIA driver on your system is too old (found version 12070)
```

while BM25 succeeded. A sweep that keeps going and records each failure is
right to do so — but the artifact it produces is a results file that looks like
a run and is half a run, and the half that is missing is the half the whole
benchmark exists to measure.

## The cause

PyPI's plain `torch` wheel is now a **CUDA 13** build (`2.13.0+cu130`). NVIDIA
drivers are backward compatible but **not forward** compatible:

| machine | driver | CUDA | cu130 | cu126 |
|---|---|---|---|---|
| dev node | 580.159.03 | 13.0 | works | works |
| SLURM node gpu-node-1 | — | 12.7 (`12070`) | **fails** | works |
| SLURM login node | — | 12.3 (`12030`) | **fails** | works |

So the pin has to be chosen for the **older** of the two machines. That is the
only choice under which "runs on both" is a fact rather than an aspiration.

`torch==2.13.0+cu126` is the same torch *version* — only a different CUDA
build. It is pinned via `[tool.uv.sources]`, which required declaring torch as
a direct dependency: it arrives transitively through beir either way, and
`tool.uv.sources` applies to direct dependencies only, so without that line the
index pin resolved to nothing and PyPI's default wheel won silently.

## The numbers did not move

Repinning torch changes the kernels that produce the vectors, so it is exactly
the kind of change that can move a metric — and the rule this benchmark exists
to serve is that "I did not break anything" should be a check rather than a
claim. So it was measured, not assumed.

**Same machine, both builds.** Full runs (no query sampling), `--no-cache` on
both sides so the vectors were recomputed on the GPU under each build rather
than reused from an embedding cache — which would have made the comparison
agree with itself and prove nothing.

| dataset / system | metric | cu130 | cu126 |
|---|---|---|---|
| icdo3-de / BM25 | nDCG@10 | 0.2469 | 0.2469 |
| icdo3-de / BioLORD-2023-M | nDCG@10 | 0.6077 | 0.6077 |
| icdo3-de / BioLORD-2023-M | Recall@10 | 0.8049 | 0.8049 |
| icf-de / BM25 | nDCG@10 | 0.2039 | 0.2039 |
| icf-de / BioLORD-2023-M | nDCG@10 | 0.3594 | 0.3594 |
| icf-de / BioLORD-2023-M | Recall@10 | 0.7033 | 0.7033 |

    16 metrics compared, 0 differ, largest absolute difference 0.00e+00

**Both machines, the same build.** First measured on icf-de with 100 sampled
queries — 8 metrics, 0 differences — and that sample was too small to support
the conclusion drawn from it. The first full 44-measurement sweep, run on both
machines, says something more useful:

| model | metrics that moved (of 44) |
|---|---|
| intfloat/multilingual-e5-large-instruct | **35** |
| FremyCompany/BioLORD-2023-M | 6 |
| intfloat/multilingual-e5-small | 1 |
| BM25 | 0 |

    176 metrics compared, 134 identical to four decimal places, 42 moved
    largest 0.0021, median 0.0002

**Cross-machine reproducibility is model-dependent, and it is not a property of
the pin.** Both runs used the same `torch==2.13.0+cu126` and the same datasets;
the only difference is the GPU. Different architectures select different matmul
kernels and reduce in a different order, the last bits of a similarity score
differ, and near-tied candidates at the top-10 boundary swap places. BM25 never
touches the GPU and is exact, which is the control that makes the explanation
credible.

The largest movement is on `ops-de/synonym` (recall@10, 0.0021) — the split
where every score is low and candidates cluster, so the fewest bits are needed
to flip a rank. That is the shape you would predict, which is the other reason
to believe this is numerics rather than a defect.

### What this means for comparing runs

Compare runs from the SAME machine. A diff between a cluster run and a
workstation run will show roughly a quarter of its metrics as "moved", almost
all of it e5-large-instruct, none of it a real change. The manifest records
`machine.gpus`, and /benchmark says so when two runs being compared did not
share hardware.

Same GPU, different CUDA build: 0 of 16 moved. Different GPU, same build: 42 of
176 moved. The pin is reproducible; the hardware is the variable.

## What this does not cover

Both runs were in-process against local corpora. Nothing here says anything
about the deployed search-service's own retrieval path, which is a different
measurement that the compatibility check currently refuses to make because the
datasets do not record which terminology snapshot they were built from.
