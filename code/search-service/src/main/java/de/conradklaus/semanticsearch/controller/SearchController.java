package de.conradklaus.semanticsearch.controller;

import de.conradklaus.semanticsearch.api.PipelineSpec;
import de.conradklaus.semanticsearch.api.RerankSpec;
import de.conradklaus.semanticsearch.api.SearchRequest;
import de.conradklaus.semanticsearch.api.SearchResults;
import de.conradklaus.semanticsearch.api.SearchService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.Parameter;
import io.swagger.v3.oas.annotations.tags.Tag;
import java.util.List;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * Search — one resource, two methods.
 *
 * <p>{@code POST} is canonical and takes any number of queries and pipelines. {@code GET} is a
 * convenience projection of it for a single query and a single pipeline, and returns the
 * <em>same</em> envelope, so a client written against one parses the other for free. Both run the
 * same {@link SearchService}: the two endpoints cannot drift the way the previous pair did.
 *
 * <p>TODO (not ours, but it shapes what users of this service actually see): the TERMzilla FHIR
 * facade in front of us, which exposes {@code CodeSystem/$semantic-search}, has two defects that
 * make this API look worse than it is. Both were verified against tx-dev on 2026-08-26 and both
 * live in another team's namespace, so they cannot be fixed from this repo -- they are recorded
 * here because this is where someone will come looking.
 *
 * <ol>
 *   <li><b>Any term containing a space, {@code [} or {@code "} fails with HTTP 500</b> before the
 *       request reaches us. The facade builds its outbound URI without percent-encoding, so HAPI
 *       rejects it: {@code HAPI-0389 ... IllegalArgumentException: Invalid character ' ' for
 *       QUERY_PARAM in "Diabetes mellitus"}. Confirmed by log -- a multi-word query never arrives
 *       in this service, while the single-word control does and is logged. The same terms succeed
 *       against this API directly, including {@code Zustand [Z98]} and the bare word {@code AND};
 *       user text reaches no query parser (the lexical retrievers analyse it into term queries,
 *       ConceptQueryBuilder.buildAnyTermQuery); see the hostile-input cases in
 *       retrieval-benchmark's test_e2e_regressions.py.
 *   <li><b>{@code _count} is capped at 10</b> regardless of what the caller asks for. That is what
 *       turned a ranking problem into "the answer is not there at all": the original apnoe report
 *       could not be worked around by paging, because there was no page 2.
 * </ol>
 *
 * <p>Worth knowing when weighing whether to fix them: nothing in this project consumes TERMzilla
 * at query time. The one operation we still depend on is {@code ValueSet/$expand}, and that runs
 * in lucene-index-builder's snapshot publishing step when a terminology snapshot is minted -- not in
 * any request path. A consumer that only needs semantic search can call {@code /api/v1/search}
 * directly and both defects disappear.
 */
@RestController
@RequestMapping("/api/v1/search")
@Tag(name = "Search", description = "Concept retrieval over the terminology index.")
public class SearchController {

  private final SearchService searchService;

  public SearchController(SearchService searchService) {
    this.searchService = searchService;
  }

  @PostMapping(
      consumes = MediaType.APPLICATION_JSON_VALUE,
      produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "Search many terms through one or more pipelines",
      description =
          "Every entry in 'retrievers' is an independent pipeline and produces its own ranked "
              + "list, so a retriever with and without reranking can be compared in one request. "
              + "Results are positionally aligned with 'queries'.")
  public SearchResults search(@RequestBody SearchRequest request) {
    return searchService.search(request);
  }

  @GetMapping(produces = MediaType.APPLICATION_JSON_VALUE)
  @Operation(
      summary = "Search a single term",
      description =
          "Convenience form of the POST for one query and one pipeline. Returns the identical "
              + "response envelope, with a single entry in 'results'.")
  public SearchResults search(
      @Parameter(description = "The search term.", example = "Meningitis") @RequestParam String q,
      @Parameter(
              description =
                  "Retriever id. See GET /api/v1/retrievers. Omit to use the pipeline this "
                      + "deployment configures in ssb.default-pipeline — the same thing an "
                      + "empty 'retrievers' does on the POST.",
              example = "sapbert")
          @RequestParam(required = false)
          String retrieve,
      @Parameter(description = "Optional reranker id. Omit to skip reranking.")
          @RequestParam(required = false)
          String rerank,
      @Parameter(description = "Optional query-expansion id. Omit to skip expansion.")
          @RequestParam(required = false)
          String expand,
      @Parameter(
              description =
                  "Candidate pool the reranker reorders. Ignored without 'rerank' — on the GET "
                      + "the two are separate flat params, so unlike the body form the invalid "
                      + "pairing is expressible; it is treated as 'no reranking asked for'.")
          @RequestParam(required = false)
          Integer candidates,
      @Parameter(description = "Concepts to return. Defaults to the same value as the POST.")
          @RequestParam(required = false)
          Integer limit,
      @Parameter(
              description =
                  "CodeSystem filter, FHIR canonical form: <url> or <url>|<version>. Repeatable.",
              example = "http://fhir.de/CodeSystem/bfarm/icd-10-gm|2025")
          @RequestParam(required = false)
          List<String> systems,
      @Parameter(
              description =
                  "Designation languages, as on the POST: de (default), en, or both. Repeatable.",
              example = "de")
          @RequestParam(required = false)
          List<String> languages) {

    // A GET that names no stage asked for "whatever this deployment leads with" — which is
    // exactly what an empty 'retrievers' means on the POST. Synthesizing a pipeline here (a
    // Spring defaultValue on 'retrieve' did, with bm25_lucene) is what let the two endpoints
    // disagree: the POST honoured ssb.default-pipeline and the GET could never reach it.
    boolean namesAStage = retrieve != null || rerank != null || expand != null;
    List<PipelineSpec> pipelines =
        namesAStage
            ? List.of(
                new PipelineSpec(
                    expand, retrieve, rerank == null ? null : new RerankSpec(rerank, candidates)))
            : List.of();

    return searchService.search(
        new SearchRequest(List.of(q), pipelines, limit, systems, null, null, languages));
  }
}
