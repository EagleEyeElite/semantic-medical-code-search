# Semantic Medical Code Search

AI-based semantic search for medical codes, from the master's thesis
**"Semantic Search for German Medical Terminology: A Zero-Shot Benchmark"**
(Conrad Klaus, TU Berlin, MSc Computer Engineering, 2026; in cooperation with Fraunhofer
FOKUS and gematik). The thesis: [`draft_Abschlussarbeit.pdf`](draft_Abschlussarbeit.pdf).

Keyword search (BM25) fails when the searcher's words differ from the official code title:
synonyms, everyday language, or another language ("Bluthochdruck" → `I10` *Essentielle
(primäre) Hypertonie*, "back pain" → `M54` *Rückenschmerzen*). The thesis

- builds a **benchmark** in BEIR format from expert-written terminology structure (BfArM
  alphabetical indexes, ClaML inclusion rubrics, SNOMED CT and LOINC designations), with
  no LLM-generated queries: 20 splits over ICD-10-GM, OPS, Orphanet, ICD-O-3, ICF, LOINC
  and SNOMED CT, in German, English and cross-lingually;
- measures three dense embedding models **zero-shot** against two BM25 baselines, through
  the deployed search system: BioLORD-2023-M, multilingual-e5-large-instruct and
  Snowflake Arctic Embed L v2.0.

## Results

**Dense retrieval beats keyword search.** A dense model is best on 19 of 20 splits (the
exception is OPS lookup, whose queries are nearly the titles). Mean nDCG@10 over the 20
splits: BioLORD .681, Arctic .628, e5 .604, against .502 (BM25 on character 3-grams) and
.336 (BM25 on words). The medical model BioLORD is best on 15 of 20 splits.

<p align="center"><img src=".github/readme/rq1-ndcg-all-splits.png" width="720" alt="nDCG@10 of the five retrievers on all 20 splits"></p>

**The less a query shares with the title, the larger the gap.** Each query is placed by how
many of its character 3-grams also occur in the code's title. Where query and title share no
3-gram, BM25 cannot find the code, while BioLORD still finds 40 % in its top 10; where
they share no word, BioLORD finds 62 % and word BM25 none (ICD-10-GM lookup queries).

<p align="center"><img src=".github/readme/rq2-hits-by-overlap.png" width="720" alt="Hits@10 by lexical overlap on ICD-10-GM lookup queries"></p>

## Two examples from the live system

ICD-10-GM; ✅ marks a correct code, ❌ a wrong one.

**Similar words, different diseases.** "Grauer Star" is a cataract, "Grüner Star" a
glaucoma (BioLORD):

| Rank | "Grauer Star" (cataract) | "Grüner Star" (glaucoma) |
|---|---|---|
| 1 | ✅ **H26.9** Katarakt, nicht näher bezeichnet | ✅ **H40.9** Glaukom, nicht näher bezeichnet |
| 2 | ✅ **H25.2** Cataracta senilis, Morgagni-Typ | ✅ **H40-H42** Glaukom |
| 3 | ✅ **H26.88** Sonstige näher bezeichnete Kataraktformen | ✅ **H40** Glaukom |

**One word, two meanings.** "Bruch" is a fracture or a hernia; "Bruch in der
Leistengegend" means an inguinal hernia (*Hernia inguinalis*), a title with no word in
common with the query:

| Rank | BM25 (3-grams) | Arctic | BioLORD |
|---|---|---|---|
| 1 | ❌ U83.21 Candida auris mit Resistenz gegen Antimykotika … | ❌ S83.53 Verstauchung und Zerrung des Kniegelenkes … | ✅ **K40** Hernia inguinalis |

## Data and licence

The source terminologies are **not** redistributed; each can be downloaded from its
publisher (BfArM, Orphadata, Regenstrief; SNOMED CT needs a national licence). The run
results contain a small number of example queries.

The code and thesis sources are licensed under the [GNU General Public License v3.0](LICENSE).
The TU Berlin, Fraunhofer FOKUS and gematik logos are trademarks of their owners and are
not covered by this licence.
