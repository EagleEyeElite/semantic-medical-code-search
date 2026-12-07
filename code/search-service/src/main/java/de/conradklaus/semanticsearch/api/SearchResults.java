package de.conradklaus.semanticsearch.api;

import com.fasterxml.jackson.annotation.JsonInclude;
import io.swagger.v3.oas.annotations.media.Schema;
import java.util.List;
import java.util.Map;

/**
 * Response of both {@code POST /api/v1/search} and {@code GET /api/v1/search} — the GET returns
 * this same envelope with a single entry in {@code results}, so one client parser serves both.
 */
@Schema(description = "Search results, one entry per query, in request order.")
public record SearchResults(
    @Schema(description = "One entry per query, positionally aligned with the request.")
        List<QueryResults> results,
    @Schema(description = "Provenance of the index that served this request.")
        Map<String, Object> index,
    /**
     * Where this request's time went, measured by the process that spent it.
     *
     * <p>A caller sees one number: the wall time of the POST. Inside it are an embed call to a GPU
     * service, one Lucene search per pipeline and possibly a cross-encoder rerank, and no amount of
     * arithmetic on the total tells a cold embedder from a slow ANN graph. So the service reports
     * its own boundaries, in milliseconds, and a benchmark row carries its own breakdown rather
     * than having to be correlated with a profiler by clock.
     */
    @Schema(
            description =
                "Milliseconds spent in each phase of this request, as the service measured it: "
                    + "total, embed, retrieve, rerank. Summed across pipelines and queries.",
            example = "{\"total\": 41.2, \"embed\": 33.8, \"retrieve\": 6.1}")
        Map<String, Double> timings) {

  /** Results for one query: one ranked list per requested pipeline. */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @Schema(description = "Everything returned for a single query.")
  public record QueryResults(
      @Schema(example = "Meningitis") String query,
      @Schema(description = "One ranked list per pipeline, in request order.")
          List<PipelineResults> retrievers,
      @Schema(
              description =
                  "Set when this query failed. The other queries in the batch still return "
                      + "normally — one bad term must not cost a whole batch.")
          String error) {}

  /** One pipeline's ranked list for one query, plus what actually ran. */
  @JsonInclude(JsonInclude.Include.NON_NULL)
  @Schema(description = "One pipeline's results for one query.")
  public record PipelineResults(
      @Schema(
              description = "Canonical id of the pipeline that produced this list.",
              example = "sapbert+qwen3_reranker")
          String id,
      @Schema(description = "How to read the scores: 'bm25' or 'cosine'. Not comparable across.")
          String score,
      @Schema(
              description =
                  "What actually ran — model, variant, vector field, fingerprint. Recorded so a "
                      + "result stays attributable to an index and a model after the fact.")
          Map<String, Object> provenance,
      @Schema(description = "Matches, best first.") List<Match> matches,
      @Schema(description = "Set when this pipeline failed for this query.") String error) {}

  /** One matched concept. */
  @Schema(description = "A matched concept.")
  public record Match(
      @Schema(description = "1-based position in this list.", example = "1") int rank,
      @Schema(
              description = "Raw score from the stage that produced it. See the pipeline's 'score'.",
              example = "0.913")
          float score,
      @Schema(example = "http://fhir.de/CodeSystem/bfarm/icd-10-gm") String system,
      @Schema(example = "2026") String version,
      @Schema(example = "G03.9") String code,
      @Schema(example = "Meningitis, nicht näher bezeichnet") String display,
      @Schema(
              description =
                  "The language of the designation that matched, \"de\" or \"en\": with "
                      + "several languages asked for, the one that scored this concept best.",
              example = "de")
          String lang) {}
}
