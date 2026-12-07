package de.conradklaus.semanticsearch.clients.embedclient;

import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.Setter;
import lombok.ToString;

import java.util.List;

@Getter
@Setter
@AllArgsConstructor
@ToString
public class RerankRequest {
  private String term;
  private List<String> preliminaryResults;

  /**
   * Which reranker, by its registry name; null is the job's first.
   *
   * <p>A job serves a SET since rerank-service a1d4cf5, so which one answers is a property of the
   * request. Naming it is what lets one search put the same candidates through two rerankers and
   * show both -- and a name the job does not serve is a 400 there rather than a quiet fall back to
   * the default, which would look exactly like an answer.
   */
  private String model;

  public RerankRequest(String term, List<String> preliminaryResults) {
    this(term, preliminaryResults, null);
  }

  // Standardkonstruktor für Jackson Deserialisierung
  public RerankRequest() {}


}
