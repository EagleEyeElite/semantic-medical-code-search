# Paper Links

## Read [x]

- **[x] Ngo et al. 2022 — Semantic Search for Large Scale Clinical Ontologies (AMIA)**
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8861757/

- **[x] Bressem et al. 2023 — medBERT.de German Medical BERT**
  https://arxiv.org/abs/2303.08179

- **[x] Reimers & Gurevych 2019 — Sentence-BERT (EMNLP)**
  https://arxiv.org/abs/1908.10084

- **[x] Nogueira & Cho 2019 — monoBERT Passage Re-ranking with BERT**
  https://arxiv.org/abs/1901.04085

- **[x] Rahmani et al. 2024 — LLMJudge Challenge Proposal (LLM4Eval @ SIGIR, CEUR)**
  https://ceur-ws.org/Vol-3752/paper8.pdf

- **[x] Rahmani et al. 2025 — Judging the Judges: A Collection of LLM-Generated Relevance Judgements (arXiv, cited)**
  https://arxiv.org/abs/2502.13908

- **[x] Thakur et al. 2021 — BEIR Benchmark for Zero-Shot IR (NeurIPS)**
  https://arxiv.org/abs/2104.08663

- **[x] SNOMED CT in LLMs 2024 — Scoping Review (PMC)**
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11494256/

- **[x] FHIR EHR 2024 — Systematic Review (JMIR)**
  https://www.jmir.org/2024/1/e45209


## Unread — Medical Coding / Dense Retrieval

- **Huang et al. 2022 — PLM-ICD Transformer ICD Coding (NAACL)**
  https://aclanthology.org/2022.clinicalnlp-1.2/

- **Jin et al. 2023 — MedCPT Bi-Encoder Cross-Encoder on PubMed (Bioinformatics)**
  https://arxiv.org/abs/2307.00589

- **2024 — Embedding Models for ICD-10-CM Code Mapping**
  https://bioresscientia.com/article/enhancing-automated-medical-coding-evaluating-embedding-models-for-icd-10-cm-code-mapping

- **2021 — ICD Coding Systematic Review**
  https://arxiv.org/abs/2107.10652


## Unread — Bi-Encoders / Sentence Transformers

- **Liu et al. 2021 — SapBERT UMLS Synonym Metric Learning (NAACL)**
  https://aclanthology.org/2021.naacl-main.334/

- **Gu et al. 2021 — PubMedBERT Domain-Specific Pretraining**
  https://arxiv.org/abs/2007.15779

- **Lee et al. 2019 — BioBERT Biomedical Language Model**
  https://arxiv.org/abs/1901.08746

- **Muennighoff et al. 2023 — MTEB Massive Text Embedding Benchmark (EACL)**
  https://arxiv.org/abs/2210.07316


## Unread — Cross-Encoder / Reranking

- **Wang et al. 2022 — GPL Generative Pseudo Labeling (NAACL)**
  https://aclanthology.org/2022.naacl-main.168/

- **2025 — KG-Enhanced Cross-Encoders for Medical Entity Linking**
  https://www.sciencedirect.com/science/article/pii/S0950705125002588


## Unread — Hybrid Retrieval

- **Bruch et al. 2023 — Fusion Functions for Hybrid Retrieval (ACM TOIS)**
  https://arxiv.org/abs/2210.11934

- **Formal et al. 2021 — SPLADE Learned Sparse Retrieval (SIGIR)**
  https://arxiv.org/abs/2107.05720

- **Lin et al. 2021 — Pyserini Toolkit for Reproducible IR (SIGIR)**
  https://dl.acm.org/doi/10.1145/3404835.3463238

- **Thakur et al. 2023 — SPRINT Zero-shot Neural Sparse Retrieval (SIGIR)**
  https://arxiv.org/abs/2307.10488

- **Khattab & Zaharia 2020 — ColBERT Late Interaction (SIGIR)**
  https://arxiv.org/abs/2004.12832

- **Santhanam et al. 2022 — ColBERTv2 Effective Efficient Late Interaction (NAACL)**
  https://arxiv.org/abs/2112.01488

- **Faysse et al. 2024 — ColPali: Efficient Document Retrieval with Vision Language Models (ICLR 2025)**
  https://arxiv.org/abs/2407.01449
  Late interaction (ColBERT-style MaxSim) applied to MULTIMODAL / visual document retrieval: embed a page as image patches via a VLM, match a text query against the patch vectors. Cited in the thesis background (`\autocite{faysse2024colpali}`, §2.1.3) for "late interaction shines in multimodal (visual document) retrieval".


## Unread — Evaluation

- **2024 — LLMs-as-Judges Survey**
  https://arxiv.org/abs/2412.05579


## Unread — German Medical NLP

- **Idrissi-Yaghir et al. 2024 — Comprehensive German Medical LM Study (LREC-COLING)**
  https://arxiv.org/abs/2404.05694

- **Lentzen et al. 2022 — BioGottBERT German Biomedical BERT (JAMIA Open)**
  https://academic.oup.com/jamiaopen/article/5/4/ooac087/6827559

- **2024 — German ICD-10 Coding from MRI Reports**
  https://pubmed.ncbi.nlm.nih.gov/39120724/

- **2024 — Instruction-tuning LLMs for German ICD-OPS**
  https://arxiv.org/abs/2510.13624

- **2024 — German Ophthalmology ICD-10 Retrieval Word2Vec Baseline**
  https://www.nature.com/articles/s41598-024-59926-3


## Unread — FHIR and Medical Ontologies

- **2022 — FHIR plus SNOMED Proof of Concept (PMC)**
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9147872/


## Unread — Base Model Candidates (primary model selection)

- **Snowflake 2024 — Arctic Embed 2.0 Multilingual Retrieval Embeddings**
  https://arxiv.org/abs/2412.04506
  568M params, encoder, 74 langs (incl. German), BEIR nDCG@10 55.6, Apache 2.0, Matryoshka

- **Remy et al. 2024 — BioLORD-2023 Semantic Textual Representations (JAMIA)**
  https://arxiv.org/abs/2311.16075
  278M params (BioLORD-2023-M, XLM-R base body; 110M is the English BioLORD-2023), encoder, multilingual (DE official), medical (UMLS/SNOMED), only model with all 4 boxes

- **Qwen 2025 — Qwen3-Embedding Advancing Text Embedding Through Foundation Models**
  https://arxiv.org/abs/2506.05176
  600M params, decoder, 100+ langs, instruction-aware, Apache 2.0, MTEB #1 multilingual (8B variant)

- **deepset / mixedbread 2024 — mxbai-embed-de-large-v1 German Embedding Model**
  https://huggingface.co/deepset/deepset-mxbai-embed-de-large-v1
  ~560M params, encoder, DE+EN only, 30M+ German text pairs, Apache 2.0 (no paper, blog release)


## Unread — Foundation / Architecture Papers

- **Robertson & Zaragoza 2009 — The Probabilistic Relevance Framework: BM25 and Beyond (FnTIR)**
  http://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf

- **Gormley & Tong 2015 — Elasticsearch: The Definitive Guide (O'Reilly)** — cited for one language per field (mixed languages give incorrect IDF). Ch. 18 of the 2015 print edition saved as PDF from O'Reilly Learning (TU Berlin licence, 2026-11-04) -- personal research copy, licensed content; plus the three matching pages of the free online edition (ES 2.x)
  https://www.elastic.co/guide/en/elasticsearch/guide/current/language-pitfalls.html
  https://www.elastic.co/guide/en/elasticsearch/guide/current/one-lang-fields.html

- **Devlin et al. 2019 — BERT Pre-training of Deep Bidirectional Transformers**
  https://arxiv.org/abs/1810.04805

- **Vaswani et al. 2017 — Attention Is All You Need (NeurIPS)**
  https://arxiv.org/abs/1706.03762

- **Liu et al. 2019 — RoBERTa A Robustly Optimized BERT**
  https://arxiv.org/abs/1907.11692

- **Conneau et al. 2020 — XLM-RoBERTa Cross-lingual Representation Learning (ACL)**
  https://arxiv.org/abs/1911.02116

- **BAAI 2024 — BGE-M3 Multi-Linguality Multi-Functionality Embeddings**
  https://arxiv.org/abs/2402.03216

- **Wang et al. 2022 — E5 Text Embeddings by Weakly-Supervised Contrastive Pre-training**
  https://arxiv.org/abs/2212.03533

- **Wang et al. 2024 — E5 Multilingual Text Embeddings Technical Report**
  https://arxiv.org/abs/2402.05672

- **Wang et al. 2024 — E5-Mistral Improving Text Embeddings with LLMs**
  https://arxiv.org/abs/2401.00368

- **Alibaba 2023 — GTE Multi-stage Contrastive Text Embeddings**
  https://arxiv.org/abs/2308.03281

- **Alibaba 2024 — mGTE Generalized Long-Context Multilingual Embeddings**
  https://arxiv.org/abs/2407.19669

- **Raffel et al. 2020 — T5 Exploring Limits of Transfer Learning**
  https://arxiv.org/abs/1910.10683

- **Ni et al. 2022 — Sentence-T5 Scalable Sentence Encoders (ACL)**
  https://arxiv.org/abs/2108.08877

- **Ni et al. 2022 — GTR Large Dual Encoders Are Generalizable Retrievers (EMNLP)**
  https://arxiv.org/abs/2112.07899

- **Lewis et al. 2019 — BART Denoising Sequence-to-Sequence Pre-training**
  https://arxiv.org/abs/1910.13461

- **Karpukhin et al. 2020 — DPR Dense Passage Retrieval**
  https://arxiv.org/abs/2004.04906

- **Lewis et al. 2020 — RAG Retrieval-Augmented Generation for Knowledge-Intensive NLP (NeurIPS)**
  https://arxiv.org/abs/2005.11401
  Cited in the thesis introduction (`\citep{lewis2020rag}`): a strong domain retriever is the retrieval stage of a RAG system.

- **Luan et al. 2021 — Sparse, Dense, and Attentional Representations for Text Retrieval (TACL)**
  https://aclanthology.org/2021.tacl-1.20/ (arXiv 2005.00181)
  The fixed-length bottleneck: dual-encoder (dense) capacity is limited by document length — dense loses to sparse on LONG documents, but is fine on SHORT ones. Cited in the thesis background (`\autocite{luan2021sparse}`, §2.1.3) for "short documents lose little detail to compression".


## Related Work — Ch. 3 additions (downloaded 2026-07, PDFs in this folder)

- **Guillen-Ramirez et al. 2026 — MAP-CARE Cross-Lingual Mapping of Medical Procedure Terms (Sci Reports)**
  https://www.nature.com/articles/s41598-025-34778-7

- **Alickovic et al. 2026 — To RAG, or Not to RAG? ICD Coding of German Tumor Diagnoses (medRxiv)**
  https://www.medrxiv.org/content/10.64898/2026.05.27.26353695

- **Rey-Blanco & Cruz 2026 — Small Data but Specific: Task-Aligned Embeddings for Clinical Code Retrieval (arXiv)**
  https://arxiv.org/abs/2605.30529

- **Borchert et al. 2025 — xMEN Cross-Lingual Medical Entity Normalization (JAMIA Open)**
  https://doi.org/10.1093/jamiaopen/ooae147 (arXiv https://arxiv.org/abs/2310.11275)

- **Kittner et al. 2021 — BRONCO150 German Oncological Corpus (JAMIA Open)**
  https://doi.org/10.1093/jamiaopen/ooab025 (PMC https://pmc.ncbi.nlm.nih.gov/articles/PMC8054032/)

- **Wang et al. 2023 — WikiMed-DE German Biomedical Entity Linking (CEUR, Wikidata Workshop)**
  https://ceur-ws.org/Vol-3640/paper16.pdf

- **Lan et al. 2026 — BioHiCL Hierarchical Multi-Label Contrastive Learning for Biomedical Retrieval (arXiv)**
  https://arxiv.org/abs/2604.15591

- **Kim et al. 2025 — ANGEL Learning from Negative Samples in Biomedical Generative Entity Linking (ACL Findings)**
  https://arxiv.org/abs/2408.16493

- **Jeronymo et al. 2023 — InPars-v2 LLMs as Efficient Dataset Generators for IR (arXiv)**
  https://arxiv.org/abs/2301.01820

- **Balog et al. 2025 — Rankers, Judges, and Assistants: LLMs in IR Evaluation (SIGIR)**
  https://arxiv.org/abs/2503.19092

- **Neves et al. 2019 — CLEF eHealth 2019 Multilingual Information Extraction: German ICD-10 Coding (CEUR)**
  https://ceur-ws.org/Vol-2380/paper_251.pdf

- **Miranda-Escalada et al. 2020 — CANTEMIST Cancer Text Mining in Spanish (CEUR / IberLEF)**
  https://ceur-ws.org/Vol-2664/cantemist_overview.pdf

- **Kreuzthaler et al. 2024 — Secondary Use of Clinical Problem List Descriptions for Bi-Encoder Based ICD-10 Classification (AMIA Annu Symp Proc)**
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12099355/ (PMID 40417589)
  Closest German-language dense query→code work. 20.5M code–description pairs from the Austrian
  KAGes hospital network; bi-encoder + Faiss k-NN; medBERT.de vs SapBERT-UMLS. Catalogue-only
  embedding index → weighted F1 0.55/0.61; adding real clinical routine text → 0.86/0.87.
  No BM25/lexical baseline, private data, Austrian ICD-10 (BMSGPK), nothing released.
