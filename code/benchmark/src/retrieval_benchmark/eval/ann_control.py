"""The ANN control: does the graph walk answer what the exhaustive scan answers?

A sweep measures the ``*_exact`` retrievers -- the exhaustive scan over every
vector the filter admits -- because those numbers are a property of the
embedding alone. They are deterministic, and they are what one run is compared
with the next on (docs/releases.md in the deployment repository: every
exhaustive row of v0.2.4 equals the run before it to four decimals).

What a visitor gets, though, is the HNSW graph, and the graph is not a property
of the embedding: it is rebuilt with every index, walked with whatever beam the
search-service asks for, and it loses recall exactly where the beam is narrow
and the population large. Measuring every model's ANN twin on every dataset
doubled the sweep's CPU time (the 2026-09-21 run held 64 cores for 30 minutes)
to say, on eight datasets of ten, that the pair was identical.

So the ANN retrievers are measured as a control, on the datasets where the
graph can actually miss something: each ANN retriever beside its ``_exact`` twin, on the same
sampled queries, at the same depth. The pair's delta is the ANN recall loss at
that depth on that field, and this module turns it into a verdict: within the
tolerance the graph works; outside it, the beam (or the graph, or the
substitution rule in the search-service) has changed, and a run that says so
must not be published as a description of the deployment.

Row selection lives in ``scripts/sweep.py``; this module only reads the rows a
sweep produced. The verdict is recorded in the manifest (``ann_control``) and
enforced by ``scripts/check-ann-control.py`` in CI, before the run is uploaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The metrics a pair is compared on. All of them: a beam that loses recall at
#: depth 100 and not at depth 10 shows in recall@100 alone, and a gate that
#: read only the headline would have passed it.
METRICS = ("ndcg@10", "ndcg@100", "recall@10", "recall@100", "mrr@10", "map@10")

#: How far an ANN row may sit from its exhaustive twin, on any metric.
#:
#: 0.01 since 2026-11-10, when the control grew from one pair to every ANN
#: retriever: the local sweep of that day (index 4e88c742, every ANN retriever
#: beside its twin on all 16 datasets, 180 pairs, 5,000 queries per split) had
#: 161 pairs identical to four decimals and the widest at 0.0044 (e5_large on
#: snomed-de2en, the graph ABOVE the scan) -- within 0.005, but the graph is
#: rebuilt with every index and the widest of nine fields sits nearer the
#: bound than the widest of one. 0.01 still fails the beam of 40 (0.019, below)
#: by half its size. The figure before that:
#:
#: Sized from the 2026-09-21 run (search-service 813b1073, beam max(1000,
#: 4 x 400) at limit 100): biolord_bare against biolord_bare_exact differed by
#: at most 0.0011 (recall@100 on ops-de/synonym) and by 0.0000 on eight of the
#: ten dataset/splits. The failure this guards against is the beam of 40 that
#: dd5e5f50 replaced, which lost 0.019 of recall@10 against the scan; and
#: e5_small on ops-de, the loosest pair in that run, sat 0.018 off. 0.005 is a
#: four-fold margin on both sides. e5_small left the index on 2026-09-23, so
#: the loosest pair now measured is a different one -- the figure it sized is
#: still the one being defended, and a rebuilt margin would only be looser.
DEFAULT_TOLERANCE = 0.01

#: The control: every ANN retriever the deployment serves by default. Until
#: 2026-11-10 it was BioLORD bare alone (the default pipeline); since the
#: frontend offers the ANN retrievers only (the ``_exact`` twins are served
#: but not listed), each of them is a path a visitor's query takes, and each
#: is held to its scan.
DEFAULT_CONTROL = (
    "biolord_bare", "biolord_label", "biolord",
    "arctic_bare", "arctic_label", "arctic",
    "e5_large_bare", "e5_large_label", "e5_large",
)

#: Where the control is measured: the corpora big enough for the beam to miss
#: something. On 2026-11-10 every ANN retriever on all 16 datasets differed
#: from its scan only on ops-de (0.0026), orpha-de (0.0002), snomed-de2en
#: (0.0044) and snomed-en (0.0004); the rest were identical for every field,
#: as on the 2026-09-21 run (where only ops-de and snomed-de differed). The
#: four SNOMED directions, LOINC's English ones and those two are the large
#: filtered populations; the eight left out took about a fifth of that
#: sweep's time (410 of 1,920 s) and have never differed.
DEFAULT_CONTROL_DATASETS = (
    "snomed-de", "snomed-en", "snomed-de2en", "snomed-en2de",
    "ops-de", "orpha-de", "loinc-en", "loinc-de2en",
)


def exact_twin(system: str) -> str:
    return system if system.endswith("_exact") else f"{system}_exact"


def is_exact(system: str) -> bool:
    return system.endswith("_exact")


@dataclass
class Pair:
    dataset: str
    split: str
    ann: str
    exact: str
    deltas: dict[str, float] = field(default_factory=dict)
    ann_values: dict[str, float] = field(default_factory=dict)
    exact_values: dict[str, float] = field(default_factory=dict)

    @property
    def max_abs_delta(self) -> float:
        return max((abs(d) for d in self.deltas.values()), default=0.0)

    def within(self, tolerance: float) -> bool:
        return self.max_abs_delta <= tolerance

    def record(self, tolerance: float) -> dict:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "ann": self.ann,
            "exact": self.exact,
            "ann_values": dict(self.ann_values),
            "exact_values": dict(self.exact_values),
            # ann - exact: negative is the recall the graph lost.
            "deltas": {m: round(d, 4) for m, d in self.deltas.items()},
            "max_abs_delta": round(self.max_abs_delta, 4),
            "ok": self.within(tolerance),
        }


def pairs_of(rows: list[dict]) -> list[Pair]:
    """Every (dataset, split) where an ANN row and its ``_exact`` twin were both scored.

    Rows that carry an error are not scored and form no pair; a control whose
    twin failed is a missing control, which :func:`check` reports as such.
    """
    scored = {
        (r["dataset"], r["split"], r["system"]): r
        for r in rows
        if not r.get("error") and r.get("ndcg@10") is not None
    }
    pairs = []
    for (dataset, split, system), row in sorted(scored.items()):
        if is_exact(system):
            continue
        twin = scored.get((dataset, split, exact_twin(system)))
        if twin is None:
            continue
        pair = Pair(dataset, split, system, exact_twin(system))
        for m in METRICS:
            a, e = row.get(m), twin.get(m)
            if a is None or e is None:
                continue
            pair.ann_values[m] = a
            pair.exact_values[m] = e
            pair.deltas[m] = a - e
        pairs.append(pair)
    return pairs


def check(
    rows: list[dict],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    expected: dict[str, list[str]] | None = None,
) -> dict:
    """The verdict on a run's rows, as the record the manifest carries.

    ``expected`` names the pairs the sweep was asked for, ``{retriever:
    [dataset, ...]}``. Those are the control and decide the verdict: one
    outside the tolerance fails it, and one that is absent fails it too,
    because a control that did not run is not a control that passed. Every
    other pair the rows contain (a ``--vector-rows all`` run has fifty) is
    recorded beside them with its own ``ok``, but does not decide anything:
    e5_small on ops-de sat 0.018 off its scan, and that was a finding about
    that field, not a broken graph (it left the index on 2026-09-23; the shape
    of the rule outlives the example). Without ``expected`` every pair is the
    control and at least one must exist.
    """
    pairs = pairs_of(rows)
    have = {(p.ann, p.dataset) for p in pairs}
    missing = []
    for retriever, datasets in (expected or {}).items():
        for dataset in datasets:
            if (retriever, dataset) not in have:
                missing.append({"ann": retriever, "dataset": dataset})
    records = []
    for p in pairs:
        r = p.record(tolerance)
        r["control"] = expected is None or p.dataset in (expected.get(p.ann) or [])
        records.append(r)
    control = [r for r in records if r["control"]]
    return {
        "tolerance": tolerance,
        "metrics": list(METRICS),
        "pairs": records,
        "missing": missing,
        "ok": bool(control) and all(r["ok"] for r in control) and not missing,
    }


def explain(record: dict) -> str:
    """The record as the lines a CI log should show."""
    lines = []
    tol = record["tolerance"]
    for p in record["pairs"]:
        worst = max(p["deltas"], key=lambda m: abs(p["deltas"][m])) if p["deltas"] else None
        if p.get("control", True):
            verdict = "ok" if p["ok"] else "FAIL"
        else:
            # Measured, not judged: a pair the run carries beyond its control.
            verdict = "note" if p["ok"] else "off"
        detail = (
            f"largest |delta| {p['max_abs_delta']:.4f} on {worst} "
            f"(ann {p['ann_values'][worst]:.4f}, exact {p['exact_values'][worst]:.4f})"
            if worst else "no metric in common"
        )
        lines.append(f"  {verdict:4s} {p['dataset']}/{p['split']}: {p['ann']} vs {p['exact']} -- {detail}")
    for m in record["missing"]:
        lines.append(f"  FAIL {m['dataset']}: {m['ann']} and {exact_twin(m['ann'])} were not both measured")
    if not any(p.get("control", True) for p in record["pairs"]) and not record["missing"]:
        lines.append("  FAIL no ANN retriever was measured beside its _exact twin")
    head = (f"ANN control: {'passed' if record['ok'] else 'FAILED'} "
            f"(tolerance {tol} on {', '.join(record['metrics'])})")
    return "\n".join([head, *lines])
