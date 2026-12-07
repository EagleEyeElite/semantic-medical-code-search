package de.conradklaus.semanticsearch.api;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedBatchResponse;
import de.conradklaus.semanticsearch.clients.embedclient.RerankResult;
import de.conradklaus.semanticsearch.clients.embedclient.SingleResult;
import de.conradklaus.semanticsearch.model.rest.MatchCandidate;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.model.rest.SearchResponse;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import de.conradklaus.semanticsearch.tools.VectorHelper;
import jakarta.annotation.PreDestroy;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicInteger;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

/**
 * Runs a {@link SearchRequest}: resolves pipelines, embeds what needs embedding, executes, and
 * assembles the response.
 *
 * <p>One code path serves both the batch POST and the convenience GET, because the GET is a batch
 * of one. The previous API had two independent implementations and they drifted — most visibly in
 * what {@code limit} counted (documents on one, concepts on the other), which meant the same
 * number produced different result sizes depending on which endpoint a caller reached for.
 */
@Slf4j
@Service
public class SearchService {

  /** Parsed {@code ssb.default-pipeline}; null when the deployment configures none. */
  private final PipelineSpec defaultPipeline;

  /**
   * The index holds one document per designation, so a fetch of N documents groups to fewer than N
   * concepts. Over-fetching by this factor and cutting back after grouping is what lets {@code
   * limit} mean concepts. It was a request parameter before ({@code designationOverfetch}), which
   * asked callers to compensate for our storage layout; the value that the batch endpoint
   * defaulted to is kept here.
   */
  private static final int DESIGNATION_OVERFETCH = 4;

  /** Candidate pool when a reranker is requested but no size given. */
  private static final int DEFAULT_CANDIDATES = 100;

  /**
   * The embed calls of one request, one per model, in flight together (see {@link #embed}). Sized
   * for the models an index can carry times a few concurrent batches; a request never waits here
   * for longer than the embed service takes.
   */
  private static final java.util.concurrent.ExecutorService embedPool =
      java.util.concurrent.Executors.newCachedThreadPool(
          r -> {
            Thread t = new Thread(r, "embed-per-model");
            t.setDaemon(true);
            return t;
          });

  /**
   * Ceiling on the candidate pool. Cross-encoder cost is linear in pool size and the reranker runs
   * on a shared GPU, so an unbounded value is a one-line way for one caller to stall every other.
   */
  private static final int MAX_CANDIDATES = 1000;

  private final ConceptRepository index;
  private final RetrieverRegistry registry;
  private final EmbedAndRerankClient embedClient;
  private final ExecutorService executor;
  private final SsbConfiguration properties;
  public SearchService(
      ConceptRepository index,
      RetrieverRegistry registry,
      EmbedAndRerankClient embedClient,
      SsbConfiguration properties) {
    this.index = index;
    this.registry = registry;
    this.embedClient = embedClient;
    this.properties = properties;
    this.defaultPipeline = PipelineSpec.parse(properties.getDefaultPipeline());
    if (defaultPipeline != null) {
      log.info("Default pipeline when a request names none: {}", properties.getDefaultPipeline());
    }

    // Per-query search is read-only (IndexSearcher, analyzers and StoredFields are built for
    // concurrent use, the QueryParser is created per call), so a batch scales across cores rather
    // than pinning one. Four are left for Tomcat, GC and neighbours.
    //
    // Watch the reservation on a small container. availableProcessors() reports the cgroup
    // CPU LIMIT, so a pod limited to 4 gets max(2, 0) = 2 threads and the subtraction has
    // eaten the pool rather than protected it. The benchmark environment ran that way for
    // its whole life: 23 retrievers over 256 queries took 57.7 s at two threads and 25.7 s
    // at sixteen, and nothing said why. Hence the count AND what it was derived from.
    int cores = Runtime.getRuntime().availableProcessors();
    int parallelism = properties.getBatchParallelism();
    if (parallelism <= 0) {
      parallelism = Math.max(2, cores - 4);
    }
    ThreadFactory factory =
        new ThreadFactory() {
          private final AtomicInteger n = new AtomicInteger();

          @Override
          public Thread newThread(Runnable r) {
            Thread thread = new Thread(r, "search-" + n.incrementAndGet());
            thread.setDaemon(true);
            return thread;
          }
        };
    this.executor = Executors.newFixedThreadPool(parallelism, factory);
    log.info(
        "Search parallelism: {} threads (availableProcessors={}, ssb.batch-parallelism={})",
        parallelism, cores, properties.getBatchParallelism());
  }

  @PreDestroy
  void shutdown() {
    executor.shutdownNow();
  }

  // ================================================================================================

  public SearchResults search(SearchRequest request) {
    long started = System.nanoTime();
    // One recorder for the whole request. Phases are summed into it from several threads (the
    // per-query tasks below run on the batch pool), which is why it synchronises internally
    // rather than being handed around per thread and merged.
    Phases phases = new Phases();

    List<String> queries = validateQueries(request);
    int limit = validateLimit(request);
    List<SystemFilter> systems = parseSystems(request.systems());
    List<String> languages = validateLanguages(request);
    request.validateVectorMode();
    request.validateLeaveOneOut();
    boolean asNamed = request.asNamed();
    List<ResolvedPipeline> pipelines = resolve(request.retrievers(), limit);

    // One embed call per distinct model, for every query at once. Per-term embedding does not
    // survive evaluation-sized workloads: a benchmark split is tens of thousands of queries.
    Map<String, List<float[]>> vectorsByModel =
        phases.time(Phases.EMBED, () -> embed(queries, pipelines, systems));

    List<Callable<SearchResults.QueryResults>> tasks = new ArrayList<>(queries.size());
    for (int i = 0; i < queries.size(); i++) {
      final int position = i;
      final String query = queries.get(i);
      final java.util.Set<String> ownCodes = request.ownCodes(i);
      tasks.add(
          () ->
              runQuery(
                  query, position, pipelines, systems, languages, limit, asNamed, ownCodes,
                  vectorsByModel, phases));
    }

    List<SearchResults.QueryResults> results = new ArrayList<>(queries.size());
    try {
      // invokeAll returns futures in task order, so the response stays positionally aligned
      // with the request — the benchmark relies on zipping the two together.
      for (Future<SearchResults.QueryResults> future : executor.invokeAll(tasks)) {
        results.add(future.get());
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new ApiException("Search interrupted", "the request was interrupted before completing");
    } catch (java.util.concurrent.ExecutionException e) {
      // Unreachable: runQuery catches per query and returns an error entry.
      throw new IllegalStateException(e);
    }

    phases.record(Phases.TOTAL, System.nanoTime() - started);
    return new SearchResults(results, indexProvenance(), phases.millis());
  }

  // ================================================================================================
  // Validation and resolution
  // ================================================================================================

  private List<String> validateQueries(SearchRequest request) {
    List<String> queries = request.queries();
    if (queries == null || queries.isEmpty()) {
      throw new ApiException("No queries", "'queries' must contain at least one search term");
    }
    if (queries.stream().anyMatch(q -> q == null || q.isBlank())) {
      throw new ApiException("Empty query", "'queries' must not contain empty terms");
    }
    return queries;
  }

  /** The request's languages, each one the index holds documents in. */
  private List<String> validateLanguages(SearchRequest request) {
    List<String> languages = request.languagesOrDefault();
    java.util.Set<String> held = index.languages();
    for (String language : languages) {
      if (!held.contains(language)) {
        throw new ApiException(
            "Invalid languages",
            "the index holds no '" + language + "' documents; it holds " + held);
      }
    }
    return languages;
  }

  private int validateLimit(SearchRequest request) {
    int limit = request.limitOrDefault();
    if (limit < 1 || limit > SearchRequest.MAX_LIMIT) {
      throw new ApiException(
          "Invalid limit", "'limit' must be between 1 and " + SearchRequest.MAX_LIMIT);
    }
    return limit;
  }

  List<SystemFilter> parseSystems(List<String> systems) {
    if (systems == null || systems.isEmpty()) {
      return List.of();
    }
    List<SystemFilter> parsed = new ArrayList<>(systems.size());
    for (String canonical : systems) {
      try {
        parsed.add(SystemFilter.parse(canonical));
      } catch (IllegalArgumentException e) {
        throw new ApiException("Invalid system filter", e.getMessage());
      }
    }
    return parsed;
  }

  List<ResolvedPipeline> resolve(List<PipelineSpec> specs, int limit) {
    if (specs == null || specs.isEmpty()) {
      // A configured default is a deployment's answer to "what should this environment lead with".
      // Without one the request stays an error rather than picking something on the caller's
      // behalf: a benchmark that forgot the field would otherwise silently measure whatever this
      // environment happens to prefer and report it under the pipeline label it never set.
      if (defaultPipeline == null) {
        throw new ApiException(
            "No retrievers",
            "'retrievers' must name at least one pipeline, and this deployment configures no "
                + "default (ssb.default-pipeline). Available: "
                + registry.availableRetrieverIds());
      }
      specs = List.of(defaultPipeline);
    }

    List<ResolvedPipeline> resolved = new ArrayList<>(specs.size());
    for (PipelineSpec spec : specs) {
      if (spec.retrieve() == null || spec.retrieve().isBlank()) {
        throw new ApiException("No retriever", "every pipeline needs a 'retrieve' stage");
      }

      Retriever retriever =
          registry
              .retriever(spec.retrieve())
              .orElseThrow(
                  () ->
                      new ApiException(
                          "Unknown retriever",
                          "no retriever '"
                              + spec.retrieve()
                              + "'. Available: "
                              + registry.availableRetrieverIds()));
      if (!retriever.available()) {
        throw new ApiException(
            "Retriever unavailable", "'" + retriever.id() + "' cannot serve requests: "
                + retriever.reason());
      }

      if (spec.expand() != null && !registry.hasExpander(spec.expand())) {
        throw new ApiException(
            "Expander unavailable",
            registry
                .expander(spec.expand())
                .map(s -> "'" + spec.expand() + "' cannot serve requests: " + s.reason())
                .orElse("no expander '" + spec.expand() + "'"));
      }

      String rerankerId = spec.rerank() == null ? null : spec.rerank().id();
      if (rerankerId != null && !registry.hasReranker(rerankerId)) {
        throw new ApiException(
            "Reranker unavailable",
            registry
                .reranker(rerankerId)
                .map(s -> "'" + rerankerId + "' cannot serve requests: " + s.reason())
                .orElse(
                    "no reranker '"
                        + rerankerId
                        + "'. Available: "
                        + registry.availableRerankerIds()));
      }
      // Which MODEL that stage runs. The id is derived from the name for the API's sake; the
      // embed service is asked by name, and a deployment serving two rerankers would otherwise
      // get whichever one it defaults to while the result claimed the other.
      String rerankerModel =
          rerankerId == null
              ? null
              : registry
                  .reranker(rerankerId)
                  .map(st -> st.details() == null ? null : st.details().get("reranker"))
                  .map(String::valueOf)
                  .orElse(null);

      // No "candidates without a reranker" check to make: the field lives inside the rerank
      // stage, so the invalid combination cannot be expressed in the first place.
      int candidates = limit;
      if (spec.rerank() != null) {
        candidates =
            spec.rerank().candidates() == null ? DEFAULT_CANDIDATES : spec.rerank().candidates();
        if (candidates > MAX_CANDIDATES) {
          throw new ApiException(
              "Candidate pool too large", "'candidates' must not exceed " + MAX_CANDIDATES);
        }
        if (candidates < limit) {
          throw new ApiException(
              "Candidate pool smaller than limit",
              "'candidates' ("
                  + candidates
                  + ") must be at least 'limit' ("
                  + limit
                  + "): a reranker can only reorder what retrieval handed it");
        }
      }

      // A query template wraps the text a vector retriever embeds. Lexical retrievers match the
      // query's own tokens; padding them would only add tokens every document lacks or shares.
      // The template is core-lib's, rendered by the embed service (the same renderer as the
      // index's documents), so this service only names it: an unknown name is the embed
      // service's 400, raised as the request's error before anything is searched.
      String queryTemplate = null;
      if (spec.query() != null) {
        if (!retriever.isVector()) {
          throw new ApiException(
              "Query template on a lexical retriever",
              "'" + retriever.id() + "' is lexical; query templates apply to vector retrievers");
        }
        queryTemplate = "bare".equals(spec.query()) ? null : spec.query();
      }

      resolved.add(
          new ResolvedPipeline(
              spec.canonicalId(), retriever, rerankerId, rerankerModel, candidates,
              queryTemplate));
    }
    return resolved;
  }

  // ================================================================================================
  // Execution
  // ================================================================================================

  /**
   * Query vectors, keyed by the model that produced them.
   *
   * <p>Keyed by model rather than computed once because that is the shape multi-model search
   * needs: when the embed service can serve more than one model, this becomes one call per
   * distinct model in the request. Today the registry's fingerprint guard admits only the single
   * model the embed service serves, so the map has at most one entry.
   */
  private Map<String, List<float[]>> embed(
      List<String> queries, List<ResolvedPipeline> pipelines, List<SystemFilter> systems) {
    Map<String, List<float[]>> byModel = new HashMap<>();
    List<Retriever> vectorRetrievers =
        pipelines.stream()
            .map(ResolvedPipeline::retriever)
            .filter(Retriever::isVector)
            .toList();
    // One call per distinct model and query template (ResolvedPipeline.embedKey), not per
    // retriever: an ANN and an exhaustive retriever over the same field share a query vector, and
    // so do the two of them across several queries. Without templates the key is the model.
    Map<String, ResolvedPipeline> byKey = new java.util.LinkedHashMap<>();
    for (ResolvedPipeline p : pipelines) {
      if (p.retriever().isVector()) {
        byKey.putIfAbsent(p.embedKey(), p);
      }
    }

    // The models at once, not one after another. Each model is a worker process on a card of
    // its own in the embed service, so five sequential calls used one card at a time and left
    // the other four idle: the published benchmark run 2026.09.12-85ea6200 (five models on
    // five cards, gpu-node-2) shows the GPUs at 4.1% mean utilisation and idle in 73% of samples
    // while 930 s of the 37-minute sweep were spent embedding. A thread per model, joined
    // here; the first failure is the request's.
    List<java.util.concurrent.CompletableFuture<Map.Entry<String, List<float[]>>>> calls =
        new ArrayList<>(byKey.size());
    for (Map.Entry<String, ResolvedPipeline> entry : byKey.entrySet()) {
      ResolvedPipeline p = entry.getValue();
      String model = p.retriever().model();
      // Rendered by the embed service. The one system the request filters to, if one, is what
      // a template naming the code system fills in; filtered to none or several, such a
      // template is refused there (400) and that is the request's error.
      String template = p.queryTemplate();
      String system = systems != null && systems.size() == 1 ? systems.get(0).url() : null;
      calls.add(
          java.util.concurrent.CompletableFuture.supplyAsync(
              () ->
                  Map.entry(
                      entry.getKey(), embedOne(queries, vectorRetrievers, model, template, system)),
              embedPool));
    }
    for (var call : calls) {
      try {
        Map.Entry<String, List<float[]>> e = call.join();
        byModel.put(e.getKey(), e.getValue());
      } catch (java.util.concurrent.CompletionException e) {
        if (e.getCause() instanceof EmbedAndRerankClient.EmbedRefusedException refused) {
          throw new ApiException("Query template refused", refused.getMessage());
        }
        if (e.getCause() instanceof RuntimeException re) throw re;
        throw e;
      }
    }
    return byModel;
  }

  /** The vectors of every query for one model, as the embed service returns them. */
  private List<float[]> embedOne(
      List<String> queries,
      List<Retriever> vectorRetrievers,
      String model,
      String template,
      String system) {
    // findFirst() on the retriever, then map -- not map-then-findFirst, which throws on a null
    // element, and embedModel() is null for every retriever whenever the embed service is old
    // enough not to publish a model list.
    String embedModel =
        vectorRetrievers.stream()
            .filter(r -> model.equals(r.model()))
            .findFirst()
            .map(Retriever::embedModel)
            .orElse(null);
    EmbedBatchResponse embedded = embedClient.embedBatch(queries, embedModel, template, system);
    if (embedded == null || embedded.getEmbeddings() == null) {
      throw new ApiException(
          "Embedding failed",
          "the embed service did not return vectors for model '"
              + model
              + "'; vector retrievers cannot run");
    }
    if (embedded.getEmbeddings().size() != queries.size()) {
      throw new ApiException(
          "Embedding failed",
          "the embed service returned "
              + embedded.getEmbeddings().size()
              + " vectors for "
              + queries.size()
              + " queries");
    }
    return embedded.getEmbeddings().stream().map(VectorHelper::deriveVector).toList();
  }

  private SearchResults.QueryResults runQuery(
      String query,
      int position,
      List<ResolvedPipeline> pipelines,
      List<SystemFilter> systems,
      List<String> languages,
      int limit,
      boolean asNamed,
      java.util.Set<String> ownCodes,
      Map<String, List<float[]>> vectorsByModel,
      Phases phases) {

    List<SearchResults.PipelineResults> perPipeline = new ArrayList<>(pipelines.size());
    for (ResolvedPipeline pipeline : pipelines) {
      try {
        perPipeline.add(
            runPipeline(
                query, position, pipeline, systems, languages, limit, asNamed, ownCodes,
                vectorsByModel, phases));
      } catch (Exception e) {
        // One pipeline failing must not cost the caller the others, nor the rest of the batch.
        log.warn(
            "Pipeline '{}' failed for query '{}': {}", pipeline.id(), query, e.getMessage());
        perPipeline.add(
            new SearchResults.PipelineResults(
                pipeline.id(),
                pipeline.retriever().scoreType(),
                pipeline.provenance(),
                List.of(),
                e.getMessage()));
      }
    }
    return new SearchResults.QueryResults(query, perPipeline, null);
  }

  /**
   * The mode a pipeline actually runs in, which is not always the mode its retriever names.
   *
   * <p>An ANN retriever under a system filter is switched to its exhaustive twin. Measured on the
   * deployed index, {@code apnoe} filtered to OPS + ICD-10-GM at limit 5:
   *
   * <pre>
   *   biolord_bare        R09.2 0.9262 | P28.4 0.8346 | P28.3 0.8039 | ...
   *   biolord_bare_exact  G47.39 0.9392 | G47.3 0.9355 | R09.2 0.9262 | ...
   * </pre>
   *
   * <p>The ANN path misses the two highest-scoring concepts. Why: the corpus holds exact vector
   * duplicates across terminologies -- "Schlafapnoe" is one document in ICD-10-GM, one in
   * ICD-10-WHO and one in SNOMED, and the bare variant embeds the display directly, so all three
   * vectors are bit-identical. HNSW collects whichever twins its beam reaches; the filter then
   * deletes exactly those, and the surviving accepted twin was never collected. The effect is
   * invisible unfiltered, because the twins the graph did reach are returned and look right.
   *
   * <p>It costs nothing here. Filtered, limit 5, on the deployed index: ANN 0.34s / 0.30s,
   * exhaustive 0.39s / 0.30s. At 300k documents a full scan is as fast as a graph walk, so the
   * approximation is buying latency it does not need and paying for it in recall.
   *
   * <p>Revisit when the corpus is large enough for that to stop being true. The honest fix is
   * upstream -- see the TODO in lucene-index-builder about deduplicating identical vectors across
   * terminologies at index time, which removes the trap rather than routing around it.
   *
   * <p>REVISITED 2026-09-16, and off by default ({@code ssb.filtered-vector-exact}). The trap was
   * the beam: the graph was walked with k = limit x 4 = 40 candidates, and the accepted twin was
   * beyond it. At the 400 the service now asks for (ssb.ann-min-k), the filtered graph search
   * measured against the filtered exhaustive scan on the 2026-08-31 index, 250 real queries per
   * terminology, recall@10: ICD-10-GM 1.000 (17,177 docs), OPS 1.000 (39,270), SNOMED 1.000
   * (196,102), ORPHA 0.9996 (11,239; one tie); top-1 agreement 0.996-1.000; 9-18 ms a query. The
   * scan the substitution routed to cost the published benchmark run its whole wall time: 107,500
   * core-seconds of {@code retrieve} over 863,696 calls, 124 ms each, 47.6 cores busy on average
   * (run 2026.09.12-85ea6200). {@code GET /api/v1/index/ann-recall?systems=...} measures the
   * filtered case on the loaded index, and the gate asserts it.
   */
  private SearchMode effectiveMode(
      Retriever retriever, List<SystemFilter> systems, int candidates, boolean asNamed) {
    boolean filtered = systems != null && !systems.isEmpty();
    if (!filtered || retriever.mode() != SearchMode.SEMANTIC || asNamed) {
      // asNamed: the caller wants the graph's own answer at this depth, whatever it costs in
      // recall -- the benchmark measuring ANN beside exhaustive, which is the comparison the
      // `_exact` twins were published for and could never make while both were scanned.
      return retriever.mode();
    }
    if (properties.isFilteredVectorExact()) {
      return SearchMode.SEMANTIC_EXACT;
    }
    // By depth. fetchLimit is what searchModes asks Lucene for (candidates x overfetch); the
    // graph is walked only where the floor covers it annBeamFactor times over. A sweep at
    // limit 100 asks for 400 and is scanned; a console at limit 20 asks for 80 and walks.
    int fetchLimit = Math.max(1, candidates * DESIGNATION_OVERFETCH);
    if ((long) fetchLimit * properties.getAnnBeamFactor() > properties.getAnnMinK()) {
      return SearchMode.SEMANTIC_EXACT;
    }
    return retriever.mode();
  }

  private SearchResults.PipelineResults runPipeline(
      String query,
      int position,
      ResolvedPipeline pipeline,
      List<SystemFilter> systems,
      List<String> languages,
      int limit,
      boolean asNamed,
      java.util.Set<String> ownCodes,
      Map<String, List<float[]>> vectorsByModel,
      Phases phases)
      throws Exception {

    Retriever retriever = pipeline.retriever();
    float[] vector =
        retriever.isVector() ? vectorsByModel.get(pipeline.embedKey()).get(position) : null;

    SearchMode mode = effectiveMode(retriever, systems, pipeline.candidates(), asNamed);

    // Timed per pipeline and summed across them: a request that ran a lexical and a vector
    // pipeline spent time in Lucene twice, and the sum is what its wall time contains.
    List<SearchResponse> retrieved =
        phases.timeChecked(
            Phases.RETRIEVE,
            () ->
                index.searchModes(
                    systems,
                    query,
                    vector,
                    List.of(mode),
                    pipeline.candidates(),
                    DESIGNATION_OVERFETCH,
                    retriever.isVector() ? retriever.vectorField() : "embedding",
                    ownCodes,
                    languages));

    List<MatchCandidate> candidates = retrieved.get(0).getMatches();
    if (pipeline.rerankerId() != null) {
      List<MatchCandidate> pool = candidates;
      String rerankWith = pipeline.rerankerModel();
      candidates = phases.timeChecked(Phases.RERANK, () -> rerank(query, pool, rerankWith));
    }
    if (candidates.size() > limit) {
      candidates = candidates.subList(0, limit);
    }

    Map<String, Object> provenance = pipeline.provenance();
    if (mode != retriever.mode()) {
      provenance.put("mode", mode.name());
      provenance.put(
          "mode_substituted",
          "system filter present and the depth asked for is beyond the graph's beam — see "
              + "SearchService.effectiveMode");
    }

    return new SearchResults.PipelineResults(
        pipeline.id(),
        retriever.scoreType(),
        provenance,
        toMatches(candidates),
        null);
  }

  /**
   * Reorders candidates with the cross-encoder.
   *
   * <p>Reordering only — nothing is dropped. The predecessor of this path cut everything scoring
   * below a hardcoded 0.5, which silently shortened result sets and made recall numbers depend on
   * a constant nobody passed (the legacy {@code ResultProcessing}, removed on 2026-11-10).
   */
  private List<MatchCandidate> rerank(
      String query, List<MatchCandidate> candidates, String model) {
    if (candidates.isEmpty()) {
      return candidates;
    }
    RerankResult result =
        embedClient.rerank(
            query, candidates.stream().map(MatchCandidate::getDisplay).toList(), model);
    if (result == null || result.getRerankedResults() == null) {
      throw new IllegalStateException("the rerank service returned no result");
    }
    // The job serves a set, so the one that answered has to be the one asked for. It is a 400
    // there for a reranker the job does not serve, but a job that quietly answered with its
    // default would produce a ranked list under another reranker's name -- which is precisely the
    // comparison this exists to make.
    if (model != null && result.getModel() != null) {
      String answered = result.getModel().split("@")[0];
      if (!answered.equals(model.split("@")[0])) {
        throw new IllegalStateException(
            "asked the rerank service for " + model + " and it answered with " + result.getModel());
      }
    }

    // The rerank service answers by document text, not by position, so results are matched back
    // on the display string. Two designations of different concepts can share a display; keeping
    // the higher score is the same tie-break the concept grouping already uses.
    Map<String, Float> scoreByDisplay = new HashMap<>();
    for (SingleResult scored : result.getRerankedResults()) {
      scoreByDisplay.merge(scored.getDoc(), scored.getScore(), Math::max);
    }

    List<MatchCandidate> reordered = new ArrayList<>(candidates);
    for (MatchCandidate candidate : reordered) {
      Float score = scoreByDisplay.get(candidate.getDisplay());
      if (score != null) {
        candidate.setScore(score);
      }
    }
    reordered.sort(Comparator.comparing(MatchCandidate::getScore).reversed());
    return reordered;
  }

  private static List<SearchResults.Match> toMatches(List<MatchCandidate> candidates) {
    List<SearchResults.Match> matches = new ArrayList<>(candidates.size());
    for (int i = 0; i < candidates.size(); i++) {
      MatchCandidate candidate = candidates.get(i);
      matches.add(
          new SearchResults.Match(
              i + 1,
              candidate.getScore(),
              candidate.getSystem(),
              candidate.getVersion(),
              candidate.getCode(),
              candidate.getDisplay(),
              candidate.getLang()));
    }
    return matches;
  }

  /** The minimum a caller needs to attribute these numbers to an index later. */
  private Map<String, Object> indexProvenance() {
    Map<String, Object> provenance = new LinkedHashMap<>();
    Map<String, Object> metadata = index.indexMetadata();
    // core_lib rather than a fingerprint: a number is comparable to another one only
    // if the same embedding code produced both, and that is the fact the index states
    // once for the whole build. Model identity is per pipeline, in ResolvedPipeline.
    provenance.put("core_lib", metadata.get("core_lib"));
    provenance.put("builder", metadata.get("builder"));
    provenance.put("build_timestamp", metadata.get("build_timestamp"));
    return provenance;
  }
}
