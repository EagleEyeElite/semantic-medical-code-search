package de.conradklaus.semanticsearch.clients.embedclient;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.List;
import org.junit.jupiter.api.Test;

/** The embed service's /embed/batch answer, as this service reads it. */
class EmbedBatchResponseTest {

  @Test
  void aTemplatedAnswerIsReadWithWhatWasEmbedded() throws Exception {
    // rerank-service adds template and rendered when a query template was asked for; an
    // unknown field fails the read, which once turned every templated search into
    // "Embedding failed".
    EmbedBatchResponse r =
        new ObjectMapper()
            .readValue(
                "{\"terms\":[\"x\"],\"template\":\"arctic_query\",\"rendered\":[\"query: x\"],"
                    + "\"embeddings\":[\"e\"]}",
                EmbedBatchResponse.class);
    assertEquals("arctic_query", r.getTemplate());
    assertEquals(List.of("query: x"), r.getRendered());
    assertEquals(List.of("e"), r.getEmbeddings());
  }
}
