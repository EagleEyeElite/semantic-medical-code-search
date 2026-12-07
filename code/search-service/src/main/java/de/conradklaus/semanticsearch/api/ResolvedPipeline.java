package de.conradklaus.semanticsearch.api;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A {@link PipelineSpec} after validation: every id resolved to something this deployment can
 * actually run, every default filled in.
 *
 * @param id canonical id echoed back on the result
 * @param retriever the resolved retrieval stage
 * @param rerankerId reranking stage id, or null
 * @param rerankerModel the registry name of the reranker that stage runs, or null. Carried
 *     separately from the id because the id is derived from it for the API's sake and the embed
 *     service wants the name back: a deployment serving two rerankers has two stages, and sending
 *     the wrong name would rerank with the wrong model and say nothing.
 * @param candidates concepts retrieval fetches before reranking; equals the requested limit when
 *     there is no reranker
 * @param queryTemplate the core-lib query template the embed service renders the query with
 *     before it embeds it, or null: as typed
 */
public record ResolvedPipeline(
    String id,
    Retriever retriever,
    String rerankerId,
    String rerankerModel,
    int candidates,
    String queryTemplate) {

  public ResolvedPipeline(
      String id, Retriever retriever, String rerankerId, String rerankerModel, int candidates) {
    this(id, retriever, rerankerId, rerankerModel, candidates, null);
  }

  /**
   * Which query vectors this pipeline reads: one per model and query template. Two pipelines over
   * one model and template share them (an ANN retriever and its exhaustive twin); a template is a
   * different text and so a different vector.
   */
  public String embedKey() {
    return queryTemplate == null ? retriever.model() : retriever.model() + "~" + queryTemplate;
  }

  /** What actually ran, recorded on every result so a number stays attributable afterwards. */
  public Map<String, Object> provenance() {
    Map<String, Object> provenance = new LinkedHashMap<>();
    provenance.put("retrieve", retriever.id());
    provenance.put("mode", retriever.mode().name());
    if (retriever.isVector()) {
      provenance.put("model", retriever.model());
      provenance.put("variant", retriever.variant());
      provenance.put("vector_field", retriever.vectorField());
      // The model this field was built with, as the registry identifies it -- the same
      // string the registry logs and the error messages use.
      provenance.put("model_identity", retriever.indexFingerprint());
      if (queryTemplate != null) {
        provenance.put("query_template", queryTemplate);
      }
    }
    if (rerankerId != null) {
      provenance.put("rerank", rerankerId);
      // Which model that stage is, beside the id it is addressed by. Two results from one
      // request can differ only in this, which is the whole point of serving a set -- and a
      // number kept without it cannot be attributed to a reranker later.
      if (rerankerModel != null) {
        provenance.put("rerank_model", rerankerModel);
      }
      provenance.put("candidates", candidates);
    }
    return provenance;
  }
}
