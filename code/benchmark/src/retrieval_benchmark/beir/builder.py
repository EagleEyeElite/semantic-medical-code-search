"""Turn `Concept`s into a BEIR-format retrieval benchmark — source-agnostic.

The builder never knows where the concepts came from (ClaML/tfc, SNOMED/LOINC via
termzilla, ...). It applies one mechanical rule set:

  corpus.jsonl        one doc per corpus concept: {_id: code, title: preferred, text: ...}
  queries.jsonl       one query per intrinsic synonym and per alphabetic-index phrase,
                      each carrying its query<->answer lexical `overlap`
  qrels/<split>.tsv   query -> code relevance, derived mechanically (no annotation)
  qrels/test.tsv      the PRIMARY split (see below), so the BEIR default loads it
  stats.json          counts, rel/query, exact-title, ancestor-mapped, dropped, overlap hist

Two query splits, named for their provenance rather than numbered:

  `lookup`      the official alphabetic index (BfArM Alpha-ID / Alphabetisches
               Verzeichnis) — phrases written the way a coder writes a diagnosis.
               This is what the terminology publishes *for* text -> code lookup, so
               it is the PRIMARY split and the one `test.tsv` aliases.
  `synonym`  the classification's own inclusion rubrics (ClaML Inklusiva) and
               designations — human-curated, but written in classification notation
               (lead-term colons, "o.n.A.", parenthetical modifiers). Broader
               terminology coverage and richer in Latin/German pairs, so it is kept
               as a SECONDARY, diagnostic split.

They are deliberately NOT numbered tiers: the two differ in kind (register and
provenance), not in degree, and neither is reliably "harder" than the other. The
ordinal axis that does hold is per-query lexical overlap, which every query carries
in its metadata and which `eval.stratify_by_overlap` bins (Ngo et al.).

The query strings are held OUT of the corpus documents (a doc carries only its
official preferred label, plus optional ancestor context), and queries that merely
restate their target's preferred label are dropped, so a hit is never a trivial
exact match — the whole point of the evaluation (adapts Ngo et al.).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..concept import Concept, norm, overlap

# The two query splits, primary first. `test.tsv` aliases the first one that is
# non-empty, so `GenericDataLoader(split="test")` gets the intended headline set
# rather than a lopsided union of both.
LOOKUP = "lookup"
SYNONYM = "synonym"
SPLITS = (LOOKUP, SYNONYM)

# split -> the query provenance recorded in queries.jsonl metadata.
_SPLIT_SOURCE = {LOOKUP: "alphaid", SYNONYM: "synonym"}
_SPLIT_LABEL = {LOOKUP: "alphabetical index", SYNONYM: "synonyms and inclusion rubrics"}


@dataclass
class BuildStats:
    corpus: int = 0
    primary_split: str | None = None
    queries: dict[str, int] = field(default_factory=dict)
    rel_per_query: dict[str, float] = field(default_factory=dict)
    exact_title_dropped: dict[str, int] = field(default_factory=dict)
    ancestor_mapped: dict[str, int] = field(default_factory=dict)
    dropped_no_target: dict[str, int] = field(default_factory=dict)
    overlap_hist: dict[str, dict[str, int]] = field(default_factory=dict)
    codes_covered: dict[str, int] = field(default_factory=dict)
    shared_query_strings: int = 0

    def to_dict(self) -> dict:
        return {
            "corpus": self.corpus,
            "primary_split": self.primary_split,
            "queries": self.queries,
            "rel_per_query": self.rel_per_query,
            "exact_title_dropped": self.exact_title_dropped,
            "ancestor_mapped": self.ancestor_mapped,
            "dropped_no_target": self.dropped_no_target,
            "overlap_hist": self.overlap_hist,
            "codes_covered": self.codes_covered,
            "shared_query_strings": self.shared_query_strings,
        }


def _bucket(ov: float) -> str:
    if ov == 0.0:
        return "0.0 (no lexical overlap)"
    if ov < 0.5:
        return "(0,0.5)"
    if ov < 1.0:
        return "[0.5,1)"
    return "1.0 (full overlap)"


def _ancestors(code: str, concepts: dict[str, Concept], depth: int) -> list[str]:
    """Preferred labels of the `depth` nearest ancestors, outermost first.

    Uses `Concept.parent` when the source recorded it (the tfc walk does), and
    falls back to trimming trailing characters off hierarchical codes (ICD/OPS)
    otherwise. Ancestors are looked up in the FULL concept map, not the corpus:
    a leaf's parent is usually a block, which the corpus filter excludes.
    """
    chain: list[str] = []
    seen = {code}
    cur = code
    while len(chain) < depth:
        nxt = concepts[cur].parent if cur in concepts else None
        if not nxt:
            nxt = cur
            while nxt:
                nxt = nxt[:-1].rstrip(".-")
                if len(nxt) < 3:
                    nxt = None
                    break
                if nxt in concepts:
                    break
        if not nxt or nxt in seen or nxt not in concepts:
            break
        seen.add(nxt)
        label = norm(concepts[nxt].preferred)
        if label:
            chain.append(label)
        cur = nxt
    return list(reversed(chain))


def build_dataset(
    concepts: dict[str, Concept],
    out: Path | str,
    *,
    corpus_kinds: set[str] | None = None,
    index_pairs: Iterable[tuple[str, str]] | None = None,
    ancestor_fallback: bool = False,
    keep_trivial: bool = False,
    context: int = 0,
) -> BuildStats:
    """Build a BEIR dataset from `concepts` (+ optional alphabetic-index pairs).

    corpus_kinds: keep only concepts whose `kind` is in this set (e.g. {"category"});
        None keeps every concept that has a preferred label.
    index_pairs: alphabetic-index (code, phrase) pairs -> `lookup` split queries. The
        codes may be post-coordinated / absent from the corpus.
    ancestor_fallback: for hierarchical char-codes (ICD-10-GM/OPS), map a query's
        target code to its nearest in-corpus ancestor by trimming trailing chars
        (e.g. E11.01 -> E11.0). Leave False for flat code systems (SNOMED/LOINC),
        where an absent target is simply dropped.
    keep_trivial: keep queries whose text merely restates the preferred label of one
        of their target codes. Off by default: such queries are free hits for a
        lexical baseline and contradict the held-out design of the benchmark.
    context: how many ancestor labels to write into each corpus document's `text`
        field (0 = none, the doc is its preferred label alone). Needed for
        terminologies whose leaf labels are context-free fragments — an OPS leaf
        reads "Mit primaerem Wundverschluss" or "2 Segmente", which no model can
        represent without its parent.
    """
    out = Path(out)
    corpus = {
        code: c
        for code, c in concepts.items()
        if c.preferred and (corpus_kinds is None or c.kind in corpus_kinds)
    }

    def resolve(code: str) -> str | None:
        """Map a query's target code to a code present in the corpus (or None)."""
        if code in corpus:
            return code
        if not ancestor_fallback:
            return None
        c = code
        while c and c not in corpus:
            c = c[:-1].rstrip(".")
            if len(c) < 3:  # ICD/OPS terminal codes are >= 3 chars (e.g. "I20")
                return None
        return c if c in corpus else None

    # Collect candidate queries per split: lower(text) -> {resolved codes}, plus a
    # display form. Counters are per split.
    groups: dict[str, dict[str, set[str]]] = {s: defaultdict(set) for s in SPLITS}
    display: dict[str, dict[str, str]] = {s: {} for s in SPLITS}
    dropped = {s: 0 for s in SPLITS}
    ancestor = {s: 0 for s in SPLITS}

    def add(split: str, text: str, code: str) -> None:
        if not text:
            return
        resolved = resolve(code)
        if resolved is None:
            dropped[split] += 1
            return
        if resolved != code:
            ancestor[split] += 1
        key = text.lower()
        groups[split][key].add(resolved)
        display[split].setdefault(key, text)

    # `lookup`: alphabetic-index phrases. `synonym`: intrinsic synonyms of the corpus.
    for code, text in index_pairs or ():
        add(LOOKUP, text, code)
    for code, c in corpus.items():
        for syn in c.synonyms:
            add(SYNONYM, syn, code)

    # Drop queries that merely restate a target's preferred label — they are trivial
    # exact matches and would inflate the lexical baseline.
    trivial = {s: 0 for s in SPLITS}
    if not keep_trivial:
        for split in SPLITS:
            for key in list(groups[split]):
                if any(key == corpus[code].preferred.lower() for code in groups[split][key]):
                    del groups[split][key]
                    display[split].pop(key, None)
                    trivial[split] += 1

    # --- emit ---
    out.mkdir(parents=True, exist_ok=True)
    (out / "qrels").mkdir(exist_ok=True)

    with (out / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for code, c in sorted(corpus.items()):
            text = " > ".join(_ancestors(code, concepts, context)) if context else ""
            rec = {"_id": code, "title": c.preferred, "text": text,
                   "metadata": {"kind": c.kind}}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = BuildStats(corpus=len(corpus))
    stats.dropped_no_target = dropped
    stats.ancestor_mapped = ancestor
    # TODO(conrad, 2026-09-22): revisit dropping exact-title queries -- the wish is to
    # INCLUDE them in the benchmark (they are counted here and restorable via
    # --keep-trivial). Before flipping the default: rebuilding the datasets breaks
    # comparability with the published sweep (freeze note in the thesis plan,
    # structure/05-methodology.md). Matching TODO in the thesis 05-methodology.tex §5.3.
    stats.exact_title_dropped = trivial
    stats.primary_split = next((s for s in SPLITS if groups[s]), None)

    queries_out = (out / "queries.jsonl").open("w", encoding="utf-8")
    qrels = {name: (out / "qrels" / f"{name}.tsv").open("w", encoding="utf-8")
             for name in (*SPLITS, "test")}
    for fh in qrels.values():
        fh.write("query-id\tcorpus-id\tscore\n")

    for split in SPLITS:
        qcount = rel = 0
        hist: dict[str, int] = defaultdict(int)
        covered: set[str] = set()
        for i, (key, codes) in enumerate(sorted(groups[split].items()), 1):
            qid = f"{split[:3]}-{i:06d}"
            text = display[split][key]
            best_title = corpus[sorted(codes)[0]].preferred
            ov = overlap(text, best_title)
            queries_out.write(json.dumps(
                {"_id": qid, "text": text,
                 "metadata": {"split": split, "source": _SPLIT_SOURCE[split], "overlap": ov}},
                ensure_ascii=False) + "\n")
            for code in sorted(codes):
                row = f"{qid}\t{code}\t1\n"
                qrels[split].write(row)
                if split == stats.primary_split:
                    qrels["test"].write(row)
                rel += 1
                covered.add(code)
            qcount += 1
            hist[_bucket(ov)] += 1
        stats.queries[split] = qcount
        stats.rel_per_query[split] = round(rel / qcount, 3) if qcount else 0.0
        stats.overlap_hist[split] = dict(hist)
        stats.codes_covered[split] = len(covered)

    # The splits are not disjoint: many lookup phrases restate an inclusion rubric
    # verbatim. Report the intersection instead of implying independence.
    # TODO(conrad, 2026-09-22): is this metric needed at all? Undecided; deliberately not
    # discussed in the thesis text for now. Matching TODO in 05-methodology.tex §5.3.
    stats.shared_query_strings = len(set(groups[LOOKUP]) & set(groups[SYNONYM]))

    queries_out.close()
    for fh in qrels.values():
        fh.close()

    # Drop empty split files so the dataset advertises exactly the splits it has.
    for split in SPLITS:
        if not stats.queries.get(split):
            (out / "qrels" / f"{split}.tsv").unlink(missing_ok=True)
    if stats.primary_split is None:
        (out / "qrels" / "test.tsv").unlink(missing_ok=True)

    (out / "stats.json").write_text(
        json.dumps(stats.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def format_stats(stats: BuildStats, out: Path | str) -> str:
    """Human-readable build summary (for the CLI)."""
    lines = ["=" * 64, f"  BEIR dataset written to: {out}", "=" * 64,
             f"  corpus documents (codes): {stats.corpus}"]
    for split in SPLITS:
        q = stats.queries.get(split, 0)
        if not q:
            continue
        primary = "  [PRIMARY -> test.tsv]" if split == stats.primary_split else ""
        pct = stats.codes_covered[split] / stats.corpus if stats.corpus else 0.0
        lines.append(f"  {split} ({_SPLIT_LABEL[split]}): {q} queries{primary}")
        lines.append(
            f"          {stats.rel_per_query[split]} rel/query"
            f" | {stats.codes_covered[split]} codes covered ({pct:.1%})"
            f" | {stats.exact_title_dropped[split]} trivial dropped"
            f" | {stats.ancestor_mapped[split]} ancestor-mapped"
            f" | {stats.dropped_no_target[split]} dropped")
        lines.append(f"          overlap: {stats.overlap_hist[split]}")
    if stats.shared_query_strings:
        lines.append(f"  shared query strings across splits: {stats.shared_query_strings}")
    lines.append("=" * 64)
    return "\n".join(lines)
