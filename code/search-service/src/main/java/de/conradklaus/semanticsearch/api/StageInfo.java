package de.conradklaus.semanticsearch.api;

import com.fasterxml.jackson.annotation.JsonInclude;
import io.swagger.v3.oas.annotations.media.Schema;
import java.util.Map;

/**
 * One selectable stage implementation, as published by {@code GET /api/v1/retrievers}.
 *
 * <p>Callers pick pipeline stages by {@code id} and never by Lucene field name. That indirection
 * is the point: the field layout of the index is ours to change, and — more importantly — an id
 * binds the index side and the query side of a vector search together, so the two can be checked
 * against each other instead of trusted to match by convention.
 *
 * @param id the value to send in a request; stable, lowercase, underscore-separated
 * @param kind what this stage is ("lexical", "vector", "cross-encoder", "llm")
 * @param available whether it can serve a request right now
 * @param reason why not, when {@code available} is false — always set in that case
 * @param details free-form, stage-specific provenance (model, fingerprint, field, variant, …)
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
@Schema(description = "A selectable pipeline stage implementation.")
public record StageInfo(
    @Schema(example = "sapbert") String id,
    @Schema(example = "vector") String kind,
    boolean available,
    @Schema(
            description = "Why this stage cannot serve requests. Present only when available=false.",
            example = "embed-service serves a different model than this field was embedded with")
        String reason,
    @Schema(description = "Stage-specific provenance: model, fingerprint, vector field, variant.")
        Map<String, Object> details) {

  public static StageInfo available(String id, String kind, Map<String, Object> details) {
    return new StageInfo(id, kind, true, null, details);
  }

  public static StageInfo unavailable(
      String id, String kind, String reason, Map<String, Object> details) {
    return new StageInfo(id, kind, false, reason, details);
  }
}
