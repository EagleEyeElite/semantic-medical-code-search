package de.conradklaus.semanticsearch.api;

import com.fasterxml.jackson.annotation.JsonProperty;
import io.swagger.v3.oas.annotations.media.Schema;
import java.util.List;
import java.util.Map;

/**
 * Response of {@code GET /api/v1/retrievers} — the three pipeline stages, each with the
 * implementations this deployment can offer.
 *
 * <p>A search request composes one stage from each list (expand and rerank optional). Splitting
 * them is what lets the embedder and the reranker be chosen independently, and what makes
 * "retrieve with SapBERT, rerank with Qwen3" expressible without a combinatorial list of names.
 */
@Schema(description = "Pipeline stages this deployment can run.")
public record RetrieverCatalog(
    @Schema(description = "Query-rewriting stages. Optional in a pipeline.") List<StageInfo> expanders,
    @Schema(description = "Retrieval stages. Exactly one is required in a pipeline.")
        List<StageInfo> retrievers,
    @Schema(description = "Reranking stages. Optional in a pipeline; omitted means no reranking.")
        List<StageInfo> rerankers,
    @Schema(
            description =
                "The query templates a pipeline can name (retriever~template), name to text: one"
                    + " string, or one per language. Core-lib's, as the GPU job reports them; empty"
                    + " until it has.")
        @JsonProperty("query_templates")
        Map<String, Object> queryTemplates) {}
