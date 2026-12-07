package de.conradklaus.semanticsearch.api;

import io.swagger.v3.oas.annotations.media.Schema;
import java.util.List;

/**
 * Request body of {@code POST /api/v1/search}.
 *
 * <p>Batch is the general case and a single search is a batch of one — there is no separate
 * single-search model. The old API had two, and they drifted: {@code limit} counted documents on
 * the GET and concepts on the batch POST, so the same number meant different things depending on
 * which endpoint you happened to call.
 *
 * @param queries the search terms; results come back in this order
 * @param retrievers one or more pipelines, each producing its own ranked list
 * @param limit how many CONCEPTS each pipeline returns per query. Always concepts: the index holds
 *     one document per designation, and reconciling that is the service's job, not the caller's
 *     (this is what the old {@code designationOverfetch} parameter leaked).
 * @param systems optional CodeSystem filter in FHIR canonical form, {@code url} or
 *     {@code url|version}
 * @param languages the designation languages to search, {@code ["de"]} when omitted
 */
@Schema(description = "A batch of search terms run through one or more retrieval pipelines.")
public record SearchRequest(
    @Schema(
            description = "Search terms. A single search is a list of one.",
            example = "[\"Meningitis\", \"Beinbruch\"]")
        List<String> queries,
    @Schema(
            description =
                "Pipelines to run. Each entry is a retriever id or a {expand,retrieve,rerank,"
                    + "rerank} object, and each produces its own ranked list.",
            example = "[\"bm25_word\", {\"retrieve\": \"sapbert\", \"rerank\": \"qwen3_reranker\"}]")
        List<PipelineSpec> retrievers,
    @Schema(description = "Concepts returned per query and pipeline.", defaultValue = "10")
        Integer limit,
    @Schema(
            description = "CodeSystem filter, FHIR canonical form. Omit to search everything.",
            example = "[\"http://fhir.de/CodeSystem/bfarm/icd-10-gm|2025\", \"http://loinc.org\"]")
        List<String> systems,
    @Schema(
            description =
                "How a vector retriever under a system filter is run when the depth asked for is "
                    + "beyond what the graph's beam covers. `auto` (default): the service scans "
                    + "exhaustively then, so the result is exact. `named`: every retriever runs "
                    + "the way its id says -- an ANN retriever walks the graph whatever the depth, "
                    + "an `_exact` one scans -- which is what a benchmark that wants both numbers "
                    + "side by side asks for.",
            defaultValue = "auto",
            allowableValues = {"auto", "named"})
        @com.fasterxml.jackson.annotation.JsonProperty("vector_mode")
        String vectorMode,
    @Schema(
            description =
                "Leave-one-out, for a benchmark whose queries are designations the index itself "
                    + "holds: one entry per query (same order), the codes that query belongs to. "
                    + "A document whose text IS the query and whose code is one of these is left "
                    + "out before the documents are collapsed to concepts -- the query finding "
                    + "itself says nothing about finding its concept; the concept's other "
                    + "designations still count. Omit it, or give an empty list for a query, to "
                    + "leave nothing out.",
            example = "[[\"237101004\"], []]")
        @com.fasterxml.jackson.annotation.JsonProperty("leave_one_out")
        List<List<String>> leaveOneOut,
    @Schema(
            description =
                "Designation languages to search: [\"de\"] (the default), [\"en\"], or both. "
                    + "Each language is searched in fields of its own, so a German search is "
                    + "unchanged by the English documents in the index -- same BM25 statistics, "
                    + "same graph. With several, each concept appears once, by its best-scoring "
                    + "designation in any of them; a match's 'lang' says which. BM25 scores of "
                    + "the languages are compared as they are: normalised or rank-fused merges "
                    + "measured worse. GET "
                    + "/api/v1/index lists the languages the index holds.",
            example = "[\"de\", \"en\"]")
        List<String> languages) {

  public static final int DEFAULT_LIMIT = 10;

  /** The six-field form every caller before {@code languages} used. */
  public SearchRequest(
      List<String> queries,
      List<PipelineSpec> retrievers,
      Integer limit,
      List<String> systems,
      String vectorMode,
      List<List<String>> leaveOneOut) {
    this(queries, retrievers, limit, systems, vectorMode, leaveOneOut, null);
  }

  /**
   * The languages to search, de-duplicated in request order, lower-cased; {@code ["de"]} when
   * none are given. Validated against what the index holds by the caller.
   */
  public List<String> languagesOrDefault() {
    if (languages == null || languages.isEmpty()) {
      return List.of(de.conradklaus.semanticsearch.repository.model.ConceptField
          .DEFAULT_LANGUAGE);
    }
    java.util.LinkedHashSet<String> out = new java.util.LinkedHashSet<>();
    for (String language : languages) {
      if (language == null || language.isBlank()) {
        throw new ApiException("Invalid languages", "'languages' must not contain empty entries");
      }
      out.add(language.trim().toLowerCase(java.util.Locale.ROOT));
    }
    return List.copyOf(out);
  }

  /** The four-field form every caller before {@code vectorMode} used. */
  public SearchRequest(
      List<String> queries, List<PipelineSpec> retrievers, Integer limit, List<String> systems) {
    this(queries, retrievers, limit, systems, null, null, null);
  }

  /** The five-field form every caller before {@code leaveOneOut} used. */
  public SearchRequest(
      List<String> queries,
      List<PipelineSpec> retrievers,
      Integer limit,
      List<String> systems,
      String vectorMode) {
    this(queries, retrievers, limit, systems, vectorMode, null, null);
  }

  /** The codes whose own designation query {@code position} leaves out; empty for none. */
  public java.util.Set<String> ownCodes(int position) {
    if (leaveOneOut == null || position >= leaveOneOut.size() || leaveOneOut.get(position) == null) {
      return java.util.Set.of();
    }
    return java.util.Set.copyOf(leaveOneOut.get(position));
  }

  public void validateLeaveOneOut() {
    if (leaveOneOut != null && queries != null && leaveOneOut.size() != queries.size()) {
      throw new ApiException(
          "Invalid leave_one_out",
          "'leave_one_out' must have one entry per query ("
              + queries.size()
              + "), got "
              + leaveOneOut.size());
    }
  }

  /** Whether retrievers run as named rather than by the depth rule. */
  public boolean asNamed() {
    return "named".equalsIgnoreCase(vectorMode == null ? "" : vectorMode.trim());
  }

  public void validateVectorMode() {
    if (vectorMode != null
        && !vectorMode.isBlank()
        && !"auto".equalsIgnoreCase(vectorMode.trim())
        && !"named".equalsIgnoreCase(vectorMode.trim())) {
      throw new ApiException(
          "Invalid vector_mode", "'vector_mode' must be 'auto' or 'named', got '" + vectorMode + "'");
    }
  }
  public static final int MAX_LIMIT = 1000;

  public int limitOrDefault() {
    return limit == null ? DEFAULT_LIMIT : limit;
  }
}
