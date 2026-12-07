package de.conradklaus.semanticsearch.api;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationContext;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import io.swagger.v3.oas.annotations.media.Schema;
import java.io.IOException;
import java.util.Iterator;

/**
 * One retrieval pipeline: {@code expand? → retrieve → rerank?}.
 *
 * <p>Each entry in a request's {@code retrievers} list is one of these and produces one
 * independent ranked list. That is deliberately more than "pick a retriever and pick a reranker"
 * as two separate fields: with two fields the reranker applies to everything uniformly, and the
 * single most useful comparison — the same retriever with and without reranking — cannot be
 * expressed at all. As a list of pipelines it is one request:
 *
 * <pre>{@code
 * "retrievers": [
 *   "sapbert",
 *   {"retrieve": "sapbert", "rerank": "qwen3_reranker"},
 *   {"retrieve": "sapbert", "rerank": {"id": "qwen3_reranker", "candidates": 200}}
 * ]
 * }</pre>
 *
 * <p>A bare string is shorthand for {@code {"retrieve": "<id>"}}, so the common case stays short.
 *
 * @param expand optional query-rewriting stage id
 * @param retrieve required retrieval stage id
 * @param rerank optional reranking stage; absent means the retrieval order is returned as-is. Its
 *     candidate pool size lives inside it — see {@link RerankSpec}.
 * @param query optional query template, by its name in core-lib's renderer
 *     (semsearch_embedding.render QUERY_TEMPLATES): what the embed service renders the query with
 *     before a vector retriever's vector is computed. Absent, the query is embedded as typed. Written {@code
 *     retrieve~template} in the one-string forms, and so in the id echoed back.
 */
@JsonDeserialize(using = PipelineSpec.Deserializer.class)
@Schema(
    description =
        "A retrieval pipeline. Either a plain retriever id as a string, or an object naming the "
            + "stages explicitly.",
    example = "{\"retrieve\": \"sapbert\", \"rerank\": {\"id\": \"qwen3_reranker\", \"candidates\": 200}}")
public record PipelineSpec(String expand, String retrieve, RerankSpec rerank, String query) {

  public PipelineSpec(String expand, String retrieve, RerankSpec rerank) {
    this(expand, retrieve, rerank, null);
  }

  /**
   * {@code arctic_bare~native} as (retrieve, query template); an id without {@code ~} as itself.
   * Retriever ids never contain {@code ~}, so the split cannot misread one.
   */
  static String[] splitQuery(String retrieve) {
    int tilde = retrieve.indexOf('~');
    if (tilde < 0) {
      return new String[] {retrieve, null};
    }
    String template = retrieve.substring(tilde + 1).trim();
    if (template.isEmpty()) {
      throw new IllegalArgumentException(
          "Not a pipeline: '" + retrieve + "'. A '~' must be followed by a query template name");
    }
    return new String[] {retrieve.substring(0, tilde).trim(), template};
  }

  /**
   * Parses the compact one-string form used by configuration, e.g.
   *
   * <pre>
   *   biolord                          retrieve only
   *   biolord&gt;qwen3_reranker           retrieve then rerank
   *   biolord&gt;qwen3_reranker@200        ... over a 200-candidate pool
   *   ollama_synonyms&gt;biolord           expand then retrieve
   * </pre>
   *
   * <p>A one-string form exists because this value is set as an environment variable and a Helm
   * value, where the JSON shape the API takes would have to be escaped into a single line anyway.
   *
   * @param spec the compact form; blank or null yields null, meaning "no default configured"
   * @return the parsed pipeline, or null
   * @throws IllegalArgumentException if the string is present but not parseable
   */
  public static PipelineSpec parse(String spec) {
    if (spec == null || spec.isBlank()) {
      return null;
    }
    String[] parts = spec.trim().split(">");
    if (parts.length > 3) {
      throw new IllegalArgumentException(
          "Not a pipeline: '" + spec + "'. Expected [expand>]retrieve[>rerank[@candidates]]");
    }
    String expand = null;
    String retrieve;
    String rerankPart = null;
    if (parts.length == 1) {
      retrieve = parts[0];
    } else if (parts.length == 2) {
      // Two stages are retrieve>rerank. An expand-only pipeline is not a thing -- expansion
      // rewrites a query for a retriever, so it cannot be the last stage.
      retrieve = parts[0];
      rerankPart = parts[1];
    } else {
      expand = parts[0];
      retrieve = parts[1];
      rerankPart = parts[2];
    }
    if (retrieve.isBlank()) {
      throw new IllegalArgumentException("Not a pipeline: '" + spec + "'. The retrieve stage is empty.");
    }
    RerankSpec rerank = null;
    if (rerankPart != null && !rerankPart.isBlank()) {
      String[] rr = rerankPart.split("@", 2);
      Integer candidates = null;
      if (rr.length == 2) {
        try {
          candidates = Integer.valueOf(rr[1].trim());
        } catch (NumberFormatException e) {
          throw new IllegalArgumentException(
              "Not a candidate count: '" + rr[1] + "' in '" + spec + "'");
        }
      }
      rerank = new RerankSpec(rr[0].trim(), candidates);
    }
    String[] withQuery = splitQuery(retrieve.trim());
    return new PipelineSpec(
        expand == null || expand.isBlank() ? null : expand.trim(), withQuery[0], rerank,
        withQuery[1]);
  }

  public static PipelineSpec of(String retrieve) {
    if (retrieve != null && retrieve.indexOf('~') >= 0) {
      String[] withQuery = splitQuery(retrieve);
      return new PipelineSpec(null, withQuery[0], null, withQuery[1]);
    }
    return new PipelineSpec(null, retrieve, null);
  }

  /** The canonical id echoed back on the result, so a caller can label a run with one string. */
  public String canonicalId() {
    StringBuilder id = new StringBuilder();
    if (expand != null) {
      id.append(expand).append('>');
    }
    id.append(retrieve);
    if (query != null) {
      id.append('~').append(query);
    }
    if (rerank != null) {
      id.append('+').append(rerank.id());
      if (rerank.candidates() != null) {
        id.append('@').append(rerank.candidates());
      }
    }
    return id.toString();
  }

  /**
   * Accepts both forms. Written by hand rather than left to Jackson's polymorphism because the
   * union is only two shapes and the error messages matter: an unknown key here is far more likely
   * to be a typo in a benchmark config than a deliberate choice, and silently ignoring it would
   * produce a run that does not do what its config says.
   */
  static class Deserializer extends com.fasterxml.jackson.databind.JsonDeserializer<PipelineSpec> {

    @Override
    public PipelineSpec deserialize(JsonParser parser, DeserializationContext context)
        throws IOException {
      JsonNode node = parser.readValueAsTree();

      if (node.isTextual()) {
        return PipelineSpec.of(node.asText());
      }
      if (!node.isObject()) {
        throw new IllegalArgumentException(
            "a pipeline must be a retriever id (string) or an object with a 'retrieve' field, got: "
                + node.getNodeType().name().toLowerCase());
      }

      for (Iterator<String> names = node.fieldNames(); names.hasNext(); ) {
        String name = names.next();
        if (!name.equals("expand") && !name.equals("retrieve") && !name.equals("rerank")
            && !name.equals("query")) {
          throw new IllegalArgumentException(
              "unknown pipeline field '" + name
                  + "'; expected one of: expand, retrieve, rerank, query");
        }
      }

      String retrieve = text(node, "retrieve");
      String query = text(node, "query");
      if (retrieve != null && retrieve.indexOf('~') >= 0) {
        if (query != null) {
          throw new IllegalArgumentException(
              "a pipeline names its query template once: '" + retrieve + "' and 'query': '"
                  + query + "'");
        }
        String[] withQuery = splitQuery(retrieve);
        retrieve = withQuery[0];
        query = withQuery[1];
      }
      return new PipelineSpec(
          text(node, "expand"),
          retrieve,
          node.get("rerank") == null || node.get("rerank").isNull()
              ? null
              : parser.getCodec().treeToValue(node.get("rerank"), RerankSpec.class),
          query == null || query.isBlank() ? null : query.trim());
    }

    private static String text(JsonNode node, String field) {
      JsonNode value = node.get(field);
      return value == null || value.isNull() ? null : value.asText();
    }
  }
}
