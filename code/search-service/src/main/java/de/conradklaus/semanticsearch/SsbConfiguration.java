package de.conradklaus.semanticsearch;

import lombok.Getter;
import lombok.Setter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

@Component
@Getter
@Setter
public class SsbConfiguration {

  @Value("${ssb.hostname}")
  private String hostName;

  /**
   * Origins allowed to call the API from a browser. Comma-separated; "*" allows any.
   *
   * <p>Configurable rather than the hardcoded wildcard it replaces, so a deployment can narrow it
   * without a code change. The default stays permissive because the current consumers are
   * server-side and no origin list would be right for all of them.
   */
  @Value("${ssb.cors-allowed-origins:*}")
  private String corsAllowedOrigins;

  @Value("${ssb.working-dir}")
  private String workingDir;

  @Value("${ssb.embed-generation-url}")
  private String embedGenerationUrl;

  /**
   * HTTP version this service speaks to the embed service: "1.1" (default) or "2".
   *
   * <p>1.1, deliberately, and the chart says so too. "2" is h2c by the {@code Upgrade} dance —
   * the only cleartext form java.net.http has — and it was measured (2026-09-05, the full
   * benchmark sweep on both wires: 34.1 min against 33.7, identical results on all 230 rows) to
   * buy nothing here: the callers are two services exchanging query batches over kept-alive
   * connections, which is what HTTP/1.1 does well. The tunnel in front of slurm-proxy does not do
   * the Upgrade dance anyway, so "2" would be answered as 1.1 there regardless.
   *
   * <p>Kept as a property so that a deployment which does measure connection overhead can flip
   * it without a code change. Any value other than "2" means 1.1, because a typo should not
   * silently turn the negotiation on. The whole path, hop by hop, and the measurement:
   * {@code docs/http2.md} in the deployment repository.
   */
  @Value("${ssb.embed-http-version:1.1}")
  private String embedHttpVersion;

  @Value("${ssb.tx-url}")
  private String txUrl;

  /**
   * Parallelität der Batch-Suche (Threads, die die Terme eines Batches gleichzeitig suchen).
   * 0 = automatisch: verfügbare Kerne minus 4, mindestens 2.
   */
  @Value("${ssb.batch-parallelism:0}")
  private int batchParallelism;

  /**
   * The least number of candidates an ANN (HNSW) vector search collects, whatever the caller's
   * limit. Lucene's {@code KnnFloatVectorQuery} has no search-time beam width of its own: {@code k}
   * IS the beam, so a search that collects 40 candidates walks each segment's graph with a queue of
   * 40 and misses what a wider walk would find. Measured on the 2026-08-31 index (300,176
   * documents, 24 segments) with 1,000 real alphabetic-index queries, recall@10 against an
   * exhaustive scan of the same vectors, BioLORD bare (the default field):
   *
   * <pre>
   *   k =   40 (limit 10 x overfetch 4)   0.9812    top-1 differs in 2.4% of queries    2.3 ms
   *   k =  100                            0.9918                                        3.8 ms
   *   k =  200                            0.9963                                        6.5 ms
   *   k =  400                            0.9991    top-1 differs in 1.0%              11.5 ms
   *   k = 1000                            1.0000                                       24.6 ms
   * </pre>
   *
   * The exhaustive scan is ~390 ms on the same index. And the field matters as much as the beam:
   * the templated e5-small field (384 dimensions, every vector of a code system sharing the
   * template's preamble) measured 0.957 at depth 10 and beam 400, 0.991 at 800, 0.993 at 1,600
   * (filtered to OPS, 150 queries), where BioLORD bare is 1.000 at 400. 1,000 is the floor at
   * which every field the index carries reaches 0.99 at the depths the UI asks for. What remains
   * is bit-identical twin vectors (the same display in several terminologies) that the graph
   * links to one copy of; see {@code ConceptRepository#annRecall}.
   */
  @Value("${ssb.ann-min-k:1000}")
  private int annMinK = 1000;

  /**
   * How many times deeper than the depth asked for the graph is walked: the beam is {@code
   * max(annMinK, annBeamFactor x fetchLimit)}. Recall at a depth falls as the depth approaches
   * the beam -- the sweep at limit 100 asked for 400 documents at a beam of 400 and got recall
   * 0.899 of them on e5-small/OPS (0.962 at 800, 0.984 at 1,600), which read as nDCG@10 0.7785
   * becoming 0.6820 and recall@100 0.974 becoming 0.853 in a run meant to be identical. Four
   * is the smallest factor that measured above 0.98 at every depth.
   */
  @Value("${ssb.ann-beam-factor:4}")
  private int annBeamFactor = 4;

  /**
   * Whether an ANN retriever under a system filter is switched to the exhaustive scan whatever
   * the depth. It was, unconditionally, from 74bbe8f: at a beam of 40 the filtered graph search
   * lost bit-identical twins across terminologies. Off, the rule is by depth
   * (SearchService.effectiveMode): the graph is walked under a filter only where its beam is at
   * least annBeamFactor times the depth asked for -- the UI's limits -- and the scan answers the
   * rest, which is the benchmark at limit 100 and a reranker's candidate pool, where the numbers
   * have to be exact and the scan over a filtered population costs about what a beam that
   * reaches exactness would. Here so the old behaviour is a property rather than a revert.
   */
  @Value("${ssb.filtered-vector-exact:false}")
  private boolean filteredVectorExact;

  /**
   * The whole default pipeline for a request that names no retrievers -- retrieval AND reranking,
   * not just a retriever:
   *
   * <pre>
   *   biolord                       retrieve only, no reranker
   *   biolord&gt;qwen3_reranker@200    retrieve, then rerank over 200 candidates
   * </pre>
   *
   * Empty means there is no default and a request must name one.
   *
   * <p>Deployment policy, not index content. Which pipeline an environment leads with can differ
   * between two deployments of the SAME index -- stage may lead with BioLORD while dev leads with
   * SapBERT -- so naming a default inside the index would bake a per-environment decision into an
   * 8 GB artifact and make changing it a rebuild. The index states what is possible; this states
   * what is preferred.
   */
  @Value("${ssb.default-pipeline:}")
  private String defaultPipeline = "";
}
