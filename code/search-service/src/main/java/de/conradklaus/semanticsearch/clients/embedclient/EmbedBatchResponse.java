package de.conradklaus.semanticsearch.clients.embedclient;

import java.util.List;

/**
 * Response of the rerank-service's POST /embed/batch: columnar, so
 * embeddings.get(i) belongs to terms.get(i). The embeddings are the same gzip+base64 wire format
 * as the single-embed endpoint.
 *
 * <p>No fingerprint field. It was deserialized into a getter nothing ever called, and provenance
 * belongs where it is checked -- GET /version for what the service embeds with, index metadata for
 * what a stored vector was built with -- rather than echoed onto every response.
 */
public class EmbedBatchResponse {
  private List<String> terms;
  private List<String> embeddings;

  /** The core-lib query template the terms were rendered with, when one was asked for. */
  private String template;

  /** The texts actually embedded (the rendered terms), when a template was asked for. */
  private List<String> rendered;

  public EmbedBatchResponse() {}

  public String getTemplate() {
    return template;
  }

  public void setTemplate(String template) {
    this.template = template;
  }

  public List<String> getRendered() {
    return rendered;
  }

  public void setRendered(List<String> rendered) {
    this.rendered = rendered;
  }

  public List<String> getTerms() {
    return terms;
  }

  public void setTerms(List<String> terms) {
    this.terms = terms;
  }

  public List<String> getEmbeddings() {
    return embeddings;
  }

  public void setEmbeddings(List<String> embeddings) {
    this.embeddings = embeddings;
  }
}
