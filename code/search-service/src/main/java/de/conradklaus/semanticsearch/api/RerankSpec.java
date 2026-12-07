package de.conradklaus.semanticsearch.api;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationContext;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.annotation.JsonDeserialize;
import io.swagger.v3.oas.annotations.media.Schema;
import java.io.IOException;
import java.util.Iterator;

/**
 * The reranking stage of a pipeline: which reranker, and how wide a pool it reorders.
 *
 * <p>{@code candidates} lives here rather than on the pipeline because it only means anything
 * when there is a reranker. Flat on the pipeline it needed a validation rule rejecting it without
 * {@code rerank} — and a rule saying "this field is invalid unless that other field is present"
 * is the shape of a field in the wrong place. Nested, the invalid combination cannot be written
 * down, so the rule, its error case and its test all disappear.
 *
 * <p>A bare string is shorthand for {@code {"id": "<id>"}}, so the common case stays short:
 *
 * <pre>{@code
 * "rerank": "qwen3_reranker"
 * "rerank": {"id": "qwen3_reranker", "candidates": 200}
 * }</pre>
 *
 * @param id the reranker stage id, from {@code GET /api/v1/retrievers}
 * @param candidates how many concepts retrieval fetches for this reranker to reorder. A
 *     cross-encoder can only permute what retrieval handed it, so a pool the size of {@code limit}
 *     cannot improve the result — retrieve wide, rerank down. Null takes the server default.
 */
@JsonDeserialize(using = RerankSpec.Deserializer.class)
@Schema(
    description =
        "Reranking stage. Either a reranker id as a string, or an object with the id and the "
            + "candidate pool size.",
    example = "{\"id\": \"qwen3_reranker\", \"candidates\": 200}")
public record RerankSpec(String id, Integer candidates) {

  public static RerankSpec of(String id) {
    return new RerankSpec(id, null);
  }

  static class Deserializer extends com.fasterxml.jackson.databind.JsonDeserializer<RerankSpec> {

    @Override
    public RerankSpec deserialize(JsonParser parser, DeserializationContext context)
        throws IOException {
      JsonNode node = parser.readValueAsTree();

      if (node.isTextual()) {
        return RerankSpec.of(node.asText());
      }
      if (!node.isObject()) {
        throw new IllegalArgumentException(
            "'rerank' must be a reranker id (string) or an object with an 'id' field, got: "
                + node.getNodeType().name().toLowerCase());
      }

      for (Iterator<String> names = node.fieldNames(); names.hasNext(); ) {
        String name = names.next();
        if (!name.equals("id") && !name.equals("candidates")) {
          throw new IllegalArgumentException(
              "unknown rerank field '" + name + "'; expected one of: id, candidates");
        }
      }

      JsonNode id = node.get("id");
      if (id == null || id.isNull() || !id.isTextual()) {
        throw new IllegalArgumentException("'rerank' needs an 'id'");
      }
      JsonNode candidates = node.get("candidates");
      if (candidates != null && !candidates.isNull() && !candidates.isInt()) {
        throw new IllegalArgumentException("'candidates' must be an integer");
      }

      return new RerankSpec(
          id.asText(),
          candidates == null || candidates.isNull() ? null : candidates.asInt());
    }
  }
}
