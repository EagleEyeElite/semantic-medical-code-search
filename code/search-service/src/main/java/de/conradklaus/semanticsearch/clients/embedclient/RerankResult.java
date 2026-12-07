package de.conradklaus.semanticsearch.clients.embedclient;

import java.util.List;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.Setter;
import lombok.ToString;

@Getter
@Setter
@AllArgsConstructor
@ToString
public class RerankResult {
  private List<SingleResult> rerankedResults;

  /**
   * Which reranker answered, as the registry spec (rerank-service a1d4cf5).
   *
   * <p>Said back because a job serves a SET and a request names one of them: a caller comparing two
   * rerankers has two responses to tell apart, and the default it did not name is exactly where
   * guessing goes wrong. Declared here rather than ignored -- this client's ObjectMapper fails on
   * an unknown property, so a field the service adds and this class does not know turns every
   * rerank into "the rerank service returned no result".
   */
  private String model;

  // Standardkonstruktor für Jackson Deserialisierung
  public RerankResult() {}

}
