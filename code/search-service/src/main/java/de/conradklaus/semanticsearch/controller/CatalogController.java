package de.conradklaus.semanticsearch.controller;

import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.api.ApiException;
import de.conradklaus.semanticsearch.api.RetrieverCatalog;
import de.conradklaus.semanticsearch.api.RetrieverRegistry;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.info.BuildProperties;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * Discovery: what can be searched, and what it was built from.
 *
 * <p>Both endpoints exist so callers stop guessing. Before, the only way to learn that a vector
 * field named {@code embedding.cambridgeltl-SapBERT-…-XLMR-large.bare} existed was to read the
 * raw index metadata and construct the string yourself — which is exactly how a client ends up
 * pointing at the wrong model's field.
 */
@RestController
@Tag(name = "Discovery", description = "What this deployment can run, and what it was built from.")
public class CatalogController {

  private final RetrieverRegistry registry;
  private final ConceptRepository index;
  private final BuildProperties build;
  private final String commit;
  private final String coreLibCommit;

  public CatalogController(
      RetrieverRegistry registry,
      ConceptRepository index,
      @org.springframework.beans.factory.annotation.Autowired(required = false)
          BuildProperties build,
      @Value("${ssb.commit:}") String commit,
      @Value("${ssb.core-lib-commit:${SSB_CORE_LIB_COMMIT:}}") String coreLibCommit) {
    this.registry = registry;
    this.index = index;
    // Optional: a jar built without the build-info goal (an IDE run, say) still
    // starts, and reports what it can rather than refusing to boot over a
    // provenance field.
    this.build = build;
    this.commit = commit;
    this.coreLibCommit = coreLibCommit;
  }

  /**
   * What this service IS, as opposed to what it has loaded.
   *
   * <p>Everything else here describes the index. That left a benchmark run able to say which index
   * and which model produced a number, and unable to say which build of the code served it — the
   * manifest recorded {@code service: {base_url: ...}} and nothing more, because there was nothing
   * more to record. slurm-proxy answers the same question at {@code /version} and it is the reason
   * a three-month drift between the deployed proxy and its source was finally visible.
   *
   * <p>{@code commit} is injected, because a jar cannot read the git tree it was built from. Unset,
   * it reports empty rather than guessing — which is itself the answer to "why is this behaving
   * oddly": someone is running an image that was not built by the pipeline.
   *
   * <p>{@code core_lib} is the core-lib THIS BUILD was compiled against (the Dockerfile's pin,
   * injected the same way), not the one the index records: the analyzers that parse a query live in
   * core-lib, so a service built against another core-lib than the index's tokenises queries with
   * other code than the documents were indexed with. The index's own is under {@code core_lib} of
   * /api/v1/index; the two are compared by whoever reads both (the frontend's /system).
   */
  private Map<String, Object> serviceInfo() {
    Map<String, Object> service = new LinkedHashMap<>();
    service.put("name", "search-service");
    service.put("version", build != null ? build.getVersion() : null);
    service.put("commit", commit == null || commit.isBlank() ? null : commit);
    Map<String, Object> coreLib = new LinkedHashMap<>();
    coreLib.put("commit", coreLibCommit == null || coreLibCommit.isBlank() ? null : coreLibCommit);
    service.put("core_lib", coreLib);
    service.put("built", build != null && build.getTime() != null ? build.getTime().toString() : null);
    return service;
  }

  @GetMapping(value = "/api/v1/version", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "What build of this service is running",
      description =
          "Name, version, commit, the core-lib it was built against, and build time of the "
              + "running artifact. Its own identity, not the index's: a caller comparing two "
              + "results needs to know whether the code that produced them was the same code.")
  public Map<String, Object> version() {
    return serviceInfo();
  }

  /**
   * What this process is costing, measured by this process.
   *
   * <p>WHY THE SERVICE HAS TO ANSWER THIS. A profiler outside the container sees a cgroup, and on a
   * shared SLURM node it sees a cgroup next to other people's. It cannot tell how much of a core
   * went into Lucene rather than into JSON, and it cannot see phases at all. The benchmark's own
   * sampler had exactly this problem from the other side: it recorded 1,957 samples of a GPU that
   * was doing the work of a DIFFERENT process, because it could only measure itself.
   *
   * <p>So each service reports its own, and a sweep polls all of them onto one time axis. What is
   * here is what the JVM already knows and costs nothing to read: heap, threads, uptime, process
   * CPU where the platform exposes it, plus the cumulative phase counters the search path fills in.
   * Counters are monotonic and never reset — a sampler differences them across its interval, and a
   * counter that resets cannot be differenced.
   *
   * <p>Deliberately not Prometheus. Adding a metrics stack to serve four numbers to one benchmark
   * would be a dependency, a port, a scrape config and a second thing to deploy; this is a JSON
   * object on an endpoint the caller already talks to.
   */
  @GetMapping(value = "/api/v1/metrics", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "What this process is costing, and where its time has gone",
      description =
          "Process-level resource use as the JVM reports it, plus cumulative per-phase timings "
              + "from the search path. Monotonic counters, meant to be polled and differenced. "
              + "Cheap: no allocation beyond the response, no locks on the search path.")
  public Map<String, Object> metrics() {
    Map<String, Object> out = new LinkedHashMap<>();
    out.put("service", serviceInfo());

    Runtime runtime = Runtime.getRuntime();
    Map<String, Object> memory = new LinkedHashMap<>();
    memory.put("heap_used_bytes", runtime.totalMemory() - runtime.freeMemory());
    memory.put("heap_total_bytes", runtime.totalMemory());
    memory.put("heap_max_bytes", runtime.maxMemory());
    out.put("memory", memory);

    Map<String, Object> process = new LinkedHashMap<>();
    process.put("threads", Thread.activeCount());
    process.put("available_processors", runtime.availableProcessors());
    process.put(
        "uptime_ms", java.lang.management.ManagementFactory.getRuntimeMXBean().getUptime());
    // The load average is what the platform will give every JVM; process CPU time needs the Sun
    // extension, which is present on every JDK this runs on but is not in the interface.
    java.lang.management.OperatingSystemMXBean os =
        java.lang.management.ManagementFactory.getOperatingSystemMXBean();
    process.put("load_average", os.getSystemLoadAverage());
    if (os instanceof com.sun.management.OperatingSystemMXBean sun) {
      process.put("cpu_ms", sun.getProcessCpuTime() / 1_000_000L);
      process.put("process_cpu_load", sun.getProcessCpuLoad());
      process.put("rss_bytes", sun.getCommittedVirtualMemorySize());
    }
    out.put("process", process);

    // The half a profiler cannot produce: which phases the time went into.
    out.put("phases", de.conradklaus.semanticsearch.api.Phases.cumulative());
    return out;
  }

  @GetMapping(value = "/api/v1/retrievers", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "List the pipeline stages this deployment can run",
      description =
          "Expanders, retrievers and rerankers, each with an availability flag. A stage that "
              + "cannot currently be served correctly is listed as unavailable with the reason "
              + "rather than omitted, so a caller can tell 'not built' from 'not working'.")
  public RetrieverCatalog retrievers() {
    return registry.catalog();
  }

  /**
   * Who is serving, and which index — and nothing that has to be asked of another service.
   *
   * <p>This exists because of what {@code /api/v1/index} costs. That endpoint ends with {@code
   * available_retrievers}, and resolving availability means asking the embed service which models
   * it serves; on this deployment the embed service is a SLURM job started on demand, so a caller
   * who only wanted to know which index is loaded submits a job to a shared cluster and allocates a
   * GPU. A frontend that checks on every page load would do that for every visitor, for a question
   * whose answer is almost always "the expected one".
   *
   * <p>So this answers the provenance half alone: the running artifact, the core-lib the index was
   * built against, the builder commit, the document and segment counts. Every field is read from
   * this process — the open Lucene reader and the metadata it carries — so the call is local, cheap
   * and wakes nothing. It is deliberately a subset of {@code /api/v1/index} with the same key names
   * and the same shapes, so a caller that already parses that one needs no second parser.
   */
  @GetMapping(value = "/api/v1/index/identity", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "Which index is loaded, without waking anything",
      description =
          "The provenance half of /api/v1/index — service build, core-lib, builder commit, "
              + "document and segment counts — and none of the retriever availability, which "
              + "cannot be answered without asking the embed service and, where that service is "
              + "started on demand, submitting a job. Safe to poll on every page load.")
  public Map<String, Object> identity() {
    Map<String, Object> info = new LinkedHashMap<>();
    Map<String, Object> metadata = index.indexMetadata();
    info.put("service", serviceInfo());
    info.put("core_lib", metadata.get("core_lib"));
    info.put("builder", metadata.get("builder"));
    info.put("build_timestamp", metadata.get("build_timestamp"));
    Map<String, Object> live = index.liveCounts();
    info.put("documents", live.get("num_docs"));
    info.put("segments", live.get("segments"));
    return info;
  }

  @GetMapping(value = "/api/v1/index/ann-recall", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "How well the ANN graph reproduces an exhaustive scan, measured on this index now",
      description =
          "Draws `queries` of the index's own vectors for `field` (`embedding`, the legacy "
              + "default field, when omitted), searches each through the HNSW graph collecting `k` candidates (the "
              + "service's own floor, ssb.ann-min-k, when omitted) and by an exhaustive scan, "
              + "and compares the top `top`: recall over documents, recall over distinct vectors "
              + "(bit-identical twins across terminologies collapsed), top-1 agreement, and the "
              + "mean time of each way. `systems` (repeatable, a CodeSystem URL) restricts both "
              + "sides and the sample to those systems -- the filtered case. Every language's "
              + "vectors share one field and one graph; `language` (`de`, `en`) restricts both "
              + "sides and the sample to that language's designations, the filter a search in "
              + "one language walks the graph with, and every language is searched when it is "
              + "omitted. Needs no embed "
              + "service; costs one exhaustive scan per query (~0.4 s on 300k documents), so keep "
              + "`queries` small on a live deployment.")
  public Map<String, Object> annRecall(
      @RequestParam(required = false) String field,
      @RequestParam(defaultValue = "50") int queries,
      @RequestParam(required = false) Integer k,
      @RequestParam(defaultValue = "10") int top,
      @RequestParam(defaultValue = "0") long seed,
      @RequestParam(required = false) List<String> systems,
      @RequestParam(required = false) String language)
      throws java.io.IOException {
    if (queries < 1 || queries > 2000) {
      throw new ApiException("invalid parameter", "queries must be between 1 and 2000");
    }
    if (top < 1 || top > 100) {
      throw new ApiException("invalid parameter", "top must be between 1 and 100");
    }
    // "embedding" is the legacy name every index carries: the default model's templated
    // field. A gate names the field it means, as the catalog states it (a retriever's
    // vector field). A field with a language (`<field>@en`, the name before 2026-11-04)
    // is that field in that language.
    String named =
        field == null || field.isBlank()
            ? ConceptField.baseOf(ConceptField.EMBEDDING.getFieldName(null))
            : field;
    String f = ConceptField.baseOf(named);
    String lang =
        ConceptField.languageOf(named) != null ? ConceptField.languageOf(named) : language;
    List<String> languages = lang == null || lang.isBlank() ? null : List.of(lang);
    int kk = k == null ? index.annMinK() : k;
    if (kk < top) {
      throw new ApiException("invalid parameter", "k must be at least top");
    }
    List<de.conradklaus.semanticsearch.api.SystemFilter> filters =
        systems == null
            ? List.of()
            : systems.stream()
                .filter(u -> u != null && !u.isBlank())
                .map(u -> new de.conradklaus.semanticsearch.api.SystemFilter(u, null))
                .toList();
    try {
      return index.annRecall(f, queries, kk, top, seed, filters, languages);
    } catch (IllegalArgumentException e) {
      throw new ApiException("unknown vector field", e.getMessage());
    }
  }

  @GetMapping(value = "/api/v1/index", produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "Provenance of the loaded index",
      description =
          "Index build metadata, document count, the CodeSystem versions actually present, and "
              + "the fingerprint the embed service currently reports. Benchmark runs record this "
              + "so a number stays attributable to an index and a model afterwards.")
  public Map<String, Object> index() {
    Map<String, Object> info = new LinkedHashMap<>();
    Map<String, Object> metadata = index.indexMetadata();

    // What produced this index. It carried embedding_fingerprint until the metadata
    // became structured, and then kept carrying it -- reporting null on every
    // request, because nothing writes that key any more. Nothing failed: a caller
    // recording provenance simply recorded nothing.
    // First, because it is the one thing on this endpoint that describes the
    // responder rather than the response.
    info.put("service", serviceInfo());
    info.put("core_lib", metadata.get("core_lib"));
    info.put("builder", metadata.get("builder"));
    // How the index was written -- currently the RAM buffer, which decides how many
    // HNSW graphs were built and how large each is, and is worth about 3.3 points of
    // ANN recall@10 across its range. Reported because a caller comparing ANN numbers
    // between two indexes needs it and cannot derive it: it exists only in the code
    // that wrote the index. The segment count it produced is NOT taken from here --
    // that one is counted live, below.
    info.put("lucene", metadata.get("lucene"));
    info.put("build_timestamp", metadata.get("build_timestamp"));
    Map<String, Object> live = index.liveCounts();
    info.put("documents", live.get("num_docs"));
    // Counted from the open index on every request, never read from metadata: a
    // segment count is recomputable, and a stored copy is a claim that can stop
    // being true with nothing to catch it.
    info.put("segments", live.get("segments"));
    // Documents per designation language, counted live: what the 'languages' of a search may
    // name. German alone on an index from before the lang field.
    info.put("languages", index.languageCounts());
    info.put("systems", index.systemVersions());
    info.put("vector_fields", index.listVectorFields());
    info.put("metadata", metadata);

    List<String> availableRetrievers = registry.availableRetrieverIds();
    info.put("available_retrievers", availableRetrievers);
    return info;
  }
}
