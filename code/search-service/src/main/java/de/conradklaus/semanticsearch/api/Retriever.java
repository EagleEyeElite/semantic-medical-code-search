package de.conradklaus.semanticsearch.api;

import de.conradklaus.semanticsearch.model.rest.SearchMode;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A resolved retrieval stage: everything needed to actually run it, plus everything needed to say
 * where its numbers came from.
 *
 * <p>This is the type that replaces the old {@code vectorField} request parameter. That parameter
 * let a caller point the query at any vector field in the index while the query vector always came
 * from whatever single model the embed service happened to serve — so asking a BioLORD field with
 * a SapBERT query vector was a legal request that returned confident nonsense. Here the field and
 * the model are one object, and {@link #available} is computed by comparing the two fingerprints,
 * so the incorrect combination cannot be named.
 *
 * @param id public, stable identifier — what callers put in a request
 * @param mode which engine-level search this runs
 * @param vectorField Lucene field for the vector modes; null for the lexical ones
 * @param model registry model name the field was embedded with; null for the lexical ones
 * @param variant embedding input CSV column the text came from ("templated" / "bare")
 * @param template name of the template that produced that text, as the index records it
 *     ("concept_sentence_de" = the German sentence naming the concept's own code system, "bare" =
 *     the designation unmodified). Recorded by the build, never checked here: it is what makes a
 *     result traceable back to the code that wrote the strings
 * @param templateText that template's text as the index records it (core-lib's, with its slots,
 *     e.g. {@code "{text} | {system}"}); null for the lexical retrievers and an index that does not
 *     record it
 * @param indexFingerprint fingerprint stamped into the index for this field at build time
 * @param available false when this retriever cannot currently be served correctly
 * @param reason why not; always set when {@code available} is false
 * @param scoreType how to read the score ("bm25" or "cosine") — the two are not comparable, and
 *     nothing in the old API said so
 */
public record Retriever(
    String id,
    SearchMode mode,
    String vectorField,
    String model,
    String variant,
    String template,
    String templateText,
    String indexFingerprint,
    boolean available,
    String reason,
    String scoreType,
    String serviceModel) {

  /**
   * The model name to send to the embed service for this retriever, or null to take its default.
   *
   * <p>Null covers two cases that both mean "do not name a model": a lexical retriever, and an
   * embed service old enough not to publish a model list, which serves exactly one.
   */
  public String embedModel() {
    return serviceModel == null || serviceModel.isEmpty() ? null : serviceModel;
  }

  public boolean isVector() {
    return mode == SearchMode.SEMANTIC || mode == SearchMode.SEMANTIC_EXACT;
  }

  public StageInfo toStageInfo() {
    Map<String, Object> details = new LinkedHashMap<>();
    details.put("mode", mode.name());
    details.put("score", scoreType);
    if (isVector()) {
      details.put("ann", mode == SearchMode.SEMANTIC ? "hnsw" : "none");
      details.put("model", model);
      details.put("variant", variant);
      details.put("template", template);
      if (templateText != null) details.put("template_text", templateText);
      details.put("field", vectorField);
      details.put("index_fingerprint", indexFingerprint);
    }
    return available
        ? StageInfo.available(id, isVector() ? "vector" : "lexical", details)
        : StageInfo.unavailable(id, isVector() ? "vector" : "lexical", reason, details);
  }
}
